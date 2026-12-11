// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — the Tier-1 block pool state machine.
//
// Locking discipline in one paragraph: mu_ is held only while slot metadata is
// being read or mutated. Every call that can block — storage submission, slot
// reclamation, condvar waits — happens with mu_ released. The three call-out
// sites (submit_read, reclaim_slot, the test hooks) are the places where a lock
// leak would be fatal, so they are all reached only after an explicit
// unlock_meta(), and the test-only depth counter proves it at runtime.
#include "pfkv/block_pool.hpp"

#include <algorithm>
#include <cassert>
#include <string>
#include <utility>
#include <vector>

#include "pfkv/xxhash64.hpp"

namespace pfkv {

namespace {

#if PFKV_ENABLE_TEST_HOOKS
// Depth of the *user-level* critical sections on this thread. condvar waits are
// excluded by construction: they release the mutex inside std::condition_variable
// without going through unlock_meta(), and no call-out ever happens inside a wait.
thread_local int g_meta_depth = 0;
#endif

void lock_meta(std::unique_lock<std::mutex>& lk) noexcept {
  lk.lock();
#if PFKV_ENABLE_TEST_HOOKS
  ++g_meta_depth;
#endif
}

void unlock_meta(std::unique_lock<std::mutex>& lk) noexcept {
#if PFKV_ENABLE_TEST_HOOKS
  --g_meta_depth;
#endif
  lk.unlock();
}

std::string hex64(std::uint64_t value) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[static_cast<std::size_t>(i)] = kDigits[value & 0xfu];
    value >>= 4;
  }
  return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------
BlockPool::BlockPool(BlockPoolConfig config, IStorageBackend& backend, IBlockReclaimer* reclaimer)
    : config_(config), backend_(backend), reclaimer_(reclaimer) {
 // A constructor cannot report an error, so a configuration failure is latched
 // here and every subsequent operation returns it. Never a silent misconfig.
  if (config_.slot_count == 0) {
    fatal_reason_ = "slot_count must be >= 1";
    closed_ = true;
    return;
  }
  if (config_.block_size_bytes == 0 || config_.block_size_bytes % kPageSizeBytes != 0) {
    fatal_reason_ = "block_size_bytes must be a non-zero multiple of " +
                    std::to_string(kPageSizeBytes);
    closed_ = true;
    return;
  }

  auto storage = AlignedBuffer::allocate(config_.slot_count * config_.block_size_bytes, kPageSizeBytes);
  if (!storage.ok()) {
    fatal_reason_ = "host block pool allocation failed: " + storage.error().detail;
    closed_ = true;
    return;
  }
  storage_ = std::move(storage).value();

  slots_.reserve(config_.slot_count);
  for (std::size_t i = 0; i < config_.slot_count; ++i) {
    auto slot = std::make_unique<Slot>();
    slot->data = storage_.bytes() + i * config_.block_size_bytes;
    slots_.push_back(std::move(slot));
  }
}

BlockPool::~BlockPool() { shutdown(); }

void BlockPool::shutdown() noexcept {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  if (closed_) {
    unlock_meta(lk);
    return;
  }
  shutting_down_ = true;
 // Wake every parked participant so nobody waits out a pool that is going away.
  for (const auto& slot : slots_) slot->cv.notify_all();
  space_cv_.notify_all();
 // Loads and evictions in flight hold a pointer into this object; the pool is
 // only allowed to die once both are drained.
  space_cv_.wait(lk, [this] { return in_flight_loads_ == 0; });
  closed_ = true;
  unlock_meta(lk);
}

bool BlockPool::wait_for_idle(std::chrono::milliseconds timeout) noexcept {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  const bool idle = space_cv_.wait_for(lk, timeout, [this] { return in_flight_loads_ == 0; });
  unlock_meta(lk);
  return idle;
}

// ---------------------------------------------------------------------------
// Public acquisition API
// ---------------------------------------------------------------------------
Result<PinnedBlock> BlockPool::acquire(BlockId id) {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  Result<PinnedBlock> result = acquire_locked(lk, id, std::nullopt);
#if PFKV_ENABLE_TEST_HOOKS
  const bool pinned = result.ok();
  const std::size_t slot = pinned ? result.value().slot() : 0;
#endif
  unlock_meta(lk);
#if PFKV_ENABLE_TEST_HOOKS
  if (pinned && hook_ != nullptr) hook_->on_pin(slot, id);
#endif
  return result;
}

Result<PinnedBlock> BlockPool::acquire_for(BlockId id, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  Result<PinnedBlock> result = acquire_locked(lk, id, deadline);
#if PFKV_ENABLE_TEST_HOOKS
  const bool pinned = result.ok();
  const std::size_t slot = pinned ? result.value().slot() : 0;
#endif
  unlock_meta(lk);
#if PFKV_ENABLE_TEST_HOOKS
  if (pinned && hook_ != nullptr) hook_->on_pin(slot, id);
#endif
  return result;
}

Result<void> BlockPool::prefetch(BlockId id) {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);

  if (closed_) {
    unlock_meta(lk);
    return Error{Errc::closed, fatal_reason_.empty() ? "block pool is closed" : fatal_reason_};
  }
  if (Error readiness = validate_backend_locked(); static_cast<bool>(readiness)) {
    unlock_meta(lk);
    return readiness;
  }

  auto it = index_.find(id);
  if (it != index_.end()) {
    const std::size_t slot = it->second;
    Slot& s = *slots_[slot];
    if (s.state == BlockState::ResidentEvictable || s.state == BlockState::ResidentPinned) {
      touch_locked(slot);
    }
    ++stats_.prefetch_skips; // resident or already being fetched: nothing to do
    unlock_meta(lk);
    return {};
  }

  auto slot_opt = take_free_slot_locked(id);
  if (!slot_opt.has_value()) {
 // Best effort by definition: the lookahead scheduler must never stall on a
 // full pool, it simply loses this hint and re-requests later.
    ++stats_.prefetch_skips;
    unlock_meta(lk);
    return {};
  }

  const std::size_t slot = *slot_opt;
  const std::uint64_t seq = slots_[slot]->load_seq;
  ++stats_.prefetches;
  ++stats_.misses;
  unlock_meta(lk);

#if PFKV_ENABLE_TEST_HOOKS
  if (hook_ != nullptr) hook_->on_load_submit(slot, id);
#endif
  Error submit_error = backend_.submit_read(id, slots_[slot]->data, config_.block_size_bytes,
                                            &slots_[slot]->io, &BlockPool::on_io_complete);
  if (static_cast<bool>(submit_error)) finish_load(slot, seq, submit_error, 0);
  return {};
}

// ---------------------------------------------------------------------------
// The state machine
// ---------------------------------------------------------------------------
Result<PinnedBlock> BlockPool::acquire_locked(std::unique_lock<std::mutex>& lk, BlockId id,
                                              std::optional<std::chrono::steady_clock::time_point> deadline) {
  const auto unregister = [](Slot& slot_ref, WaiterToken& token) {
    auto pos = std::find(slot_ref.waiters.begin(), slot_ref.waiters.end(), &token);
    if (pos != slot_ref.waiters.end()) slot_ref.waiters.erase(pos);
  };
  const auto has_capacity = [this] {
    for (const auto& slot_ptr : slots_) {
      const Slot& s = *slot_ptr;
      if (s.state == BlockState::Free) return true;
      if (s.state == BlockState::ResidentEvictable && s.refcount == 0 && s.waiters.empty()) return true;
    }
    return false;
  };

 // A thread that had to wait for a load to finish is neither a cache hit nor a
 // fresh miss from the statistics' point of view: it is reported through
 // misses (leader) or dedup_waits (follower) so a hit means "no waiting at all".
  bool served_by_load = false;

  for (;;) {
    if (closed_) {
      return Error{Errc::closed, fatal_reason_.empty() ? "block pool is closed" : fatal_reason_};
    }
    if (shutting_down_) return Error{Errc::closed, "block pool is shutting down"};
    if (id == kReservedBlockId) return Error{Errc::invalid_argument, "reserved block id"};
    if (Error readiness = validate_backend_locked(); static_cast<bool>(readiness)) return readiness;

    auto it = index_.find(id);
    if (it != index_.end()) {
      const std::size_t slot = it->second;
      Slot& s = *slots_[slot];
      switch (s.state) {
        case BlockState::ResidentPinned:
        case BlockState::ResidentEvictable:
          pin_locked(slot);
          if (!served_by_load) ++stats_.hits;
          ++stats_.acquisitions;
          return PinnedBlock(this, slot, id, s.data, config_.block_size_bytes);

        case BlockState::Loading: {
 // I2: attach to the single in-flight read instead of issuing our own.
          WaiterToken token;
          token.seq = s.load_seq;
          served_by_load = true;
          ++stats_.dedup_waits;
          s.waiters.push_back(&token);
          const bool woken = wait_for_token(lk, s, token, deadline);
          unregister(s, token);
          if (!woken) {
            ++stats_.timeouts;
            return Error{Errc::timeout, "timed out waiting for the in-flight load"};
          }
          if (shutting_down_) return Error{Errc::closed, "block pool is shutting down"};
          if (static_cast<bool>(token.error.code)) return token.error; // I3: identical error
          continue;
        }

        case BlockState::Evicting: {
 // I1: the tombstone. The slot is being torn down; we must not observe
 // or revive half-retired data, so we park until it reaches FREE and
 // then re-enter the state machine as a fresh miss.
          WaiterToken token;
          ++stats_.tombstone_waits;
          s.waiters.push_back(&token);
          const bool woken = wait_for_token(lk, s, token, deadline);
          unregister(s, token);
          if (!woken) {
            ++stats_.timeouts;
            return Error{Errc::timeout, "timed out waiting for an in-flight eviction"};
          }
          continue;
        }

        case BlockState::Free:
 // Defensive: a FREE slot must not be indexed. Repair and retry.
          index_.erase(it);
          continue;
      }
    }

 // ---- miss path: claim a slot or make room ------------------------------
    if (auto slot_opt = take_free_slot_locked(id); slot_opt.has_value()) {
      const std::size_t slot = *slot_opt;
      const std::uint64_t seq = slots_[slot]->load_seq;
      ++stats_.misses;
      served_by_load = true;

 // Register the token *before* releasing the lock: a backend that completes
 // synchronously on the submitting thread would otherwise wake nobody.
      WaiterToken token;
      token.seq = seq;
      slots_[slot]->waiters.push_back(&token);

      unlock_meta(lk);
#if PFKV_ENABLE_TEST_HOOKS
      if (hook_ != nullptr) hook_->on_load_submit(slot, id);
#endif
      Error submit_error = backend_.submit_read(id, slots_[slot]->data, config_.block_size_bytes,
                                                &slots_[slot]->io, &BlockPool::on_io_complete);
      if (static_cast<bool>(submit_error)) finish_load(slot, seq, submit_error, 0);
      lock_meta(lk);

      const bool woken = wait_for_token(lk, *slots_[slot], token, deadline);
      unregister(*slots_[slot], token);
      if (!woken) {
 // The load itself keeps running; we just stop waiting for it.
        ++stats_.timeouts;
        return Error{Errc::timeout, "timed out waiting for the load we started"};
      }
      if (shutting_down_) return Error{Errc::closed, "block pool is shutting down"};
      if (static_cast<bool>(token.error.code)) return token.error;
      continue; // resident now: re-enter and pin
    }

    if (auto victim = select_victim_locked(); victim.has_value()) {
      const std::size_t slot = *victim;
      Slot& s = *slots_[slot];
      const BlockId victim_id = s.id;

 // I1: flip to EVICTING under the lock, then drop the lock. The index entry
 // stays alive on purpose: a request for victim_id that arrives during the
 // reclamation window must find the tombstone and park on this slot's cv,
 // otherwise it would start a second load of a block that is being retired
 // and could hand out data from a half-recycled slot.
      s.state = BlockState::Evicting;
      s.refcount = 0;
      lru_remove_locked(slot);
      ++stats_.evictions;
      ++in_flight_loads_; // reclamation is an out-of-lock operation too

      unlock_meta(lk);
#if PFKV_ENABLE_TEST_HOOKS
      if (hook_ != nullptr) hook_->on_evicting_enter(slot, victim_id);
#endif
 // I4/I5 in Phase 2: this is where a slot's cudaEvent is synchronised
 // before the memory can be handed to a new owner.
      if (reclaimer_ != nullptr) reclaimer_->reclaim_slot(slot, victim_id);
#if PFKV_ENABLE_TEST_HOOKS
      if (hook_ != nullptr) hook_->on_evicting_leave(slot, victim_id);
#endif
      lock_meta(lk);

      s.state = BlockState::Free;
      s.id = kReservedBlockId;
      index_.erase(victim_id);
      for (WaiterToken* waiter : s.waiters) waiter->done = true;
      if (in_flight_loads_ > 0) --in_flight_loads_;
      s.cv.notify_all();
      space_cv_.notify_all();
      continue;
    }

 // Everything is pinned, in flight, or being reclaimed: wait for progress.
    ++stats_.space_waits;
    auto woke = [this, &has_capacity] { return has_capacity() || shutting_down_ || closed_; };
    if (deadline.has_value()) {
      if (!space_cv_.wait_until(lk, *deadline, woke)) {
        ++stats_.timeouts;
        return Error{Errc::timeout, "timed out waiting for a free slot"};
      }
    } else {
      space_cv_.wait(lk, woke);
    }
  }
}

// ---------------------------------------------------------------------------
// Slot helpers (all called with mu_ held)
// ---------------------------------------------------------------------------
std::optional<std::size_t> BlockPool::take_free_slot_locked(BlockId id) {
  const std::size_t count = slots_.size();
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t slot = (free_hint_ + i) % count;
    Slot& s = *slots_[slot];
    if (s.state != BlockState::Free) continue;
 // s.waiters is normally empty here, but a tombstone waiter that was woken by
 // an eviction may still be on its way back to unregister its token. The token
 // lives on its stack and is keyed by the old load sequence, so it can neither
 // be completed by this new load nor dangle.
    s.state = BlockState::Loading;
    s.id = id;
    s.refcount = 0;
    s.referenced = false;
    s.load_seq = ++load_seq_counter_;
    s.io.pool = this;
    s.io.slot = slot;
    s.io.id = id;
    s.io.seq = s.load_seq;
    free_hint_ = (slot + 1) % count;
    index_[id] = slot;
    ++in_flight_loads_;
    return slot;
  }
  return std::nullopt;
}

std::optional<std::size_t> BlockPool::select_victim_locked() {
  const std::size_t count = slots_.size();
  const auto evictable = [](const Slot& s) {
 // I6: a slot with an parked fan-out is not a victim — otherwise a block
 // whose load just finished could be stolen before its waiters pin it,
 // turning a burst of identical misses into an unbounded reload loop.
    return s.state == BlockState::ResidentEvictable && s.refcount == 0 && s.waiters.empty();
  };

  if (config_.policy == EvictionPolicy::Lru) {
    for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
      if (evictable(*slots_[*it])) return *it;
    }
    return std::nullopt;
  }

 // Clock: two passes at most. The first clears second-chance bits, the second
 // takes the first un-referenced slot it meets.
  for (std::size_t scanned = 0; scanned < 2 * count; ++scanned) {
    const std::size_t slot = clock_hand_;
    clock_hand_ = (clock_hand_ + 1) % count;
    Slot& s = *slots_[slot];
    if (!evictable(s)) continue;
    if (s.referenced) {
      s.referenced = false;
      continue;
    }
    return slot;
  }
  return std::nullopt;
}

void BlockPool::pin_locked(std::size_t slot) {
  Slot& s = *slots_[slot];
  assert(s.state == BlockState::ResidentPinned || s.state == BlockState::ResidentEvictable);
  ++s.refcount;
  s.state = BlockState::ResidentPinned;
  touch_locked(slot);
}

void BlockPool::unpin(std::size_t slot) noexcept {
#if PFKV_ENABLE_TEST_HOOKS
  BlockId id = kReservedBlockId;
  std::uint32_t refs = 0;
#endif
  {
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    lock_meta(lk);
    Slot& s = *slots_[slot];
#if PFKV_ENABLE_TEST_HOOKS
    id = s.id;
#endif
    if (s.refcount > 0) --s.refcount;
#if PFKV_ENABLE_TEST_HOOKS
    refs = s.refcount;
#endif
    if (s.refcount == 0 && s.state == BlockState::ResidentPinned) {
      s.state = BlockState::ResidentEvictable;
      touch_locked(slot); // stays "hot" until the clock hand passes it once more
    }
    space_cv_.notify_all();
    unlock_meta(lk);
  }
#if PFKV_ENABLE_TEST_HOOKS
  if (hook_ != nullptr) hook_->on_unpin(slot, id, refs);
#endif
}

void BlockPool::touch_locked(std::size_t slot) {
  Slot& s = *slots_[slot];
  s.referenced = true;
  if (config_.policy != EvictionPolicy::Lru) return;
  lru_remove_locked(slot);
  lru_.push_front(slot);
  s.lru_pos = lru_.begin();
  s.in_lru = true;
}

void BlockPool::lru_remove_locked(std::size_t slot) noexcept {
  Slot& s = *slots_[slot];
  if (!s.in_lru) return;
  lru_.erase(s.lru_pos);
  s.in_lru = false;
}

bool BlockPool::wait_for_token(std::unique_lock<std::mutex>& lk, Slot& slot, WaiterToken& token,
                               std::optional<std::chrono::steady_clock::time_point> deadline) {
  const auto satisfied = [this, &token] { return token.done || shutting_down_ || closed_; };
  if (!deadline.has_value()) {
    slot.cv.wait(lk, satisfied);
    return true;
  }
  return slot.cv.wait_until(lk, *deadline, satisfied);
}

// ---------------------------------------------------------------------------
// Load completion (runs on a backend I/O thread, with no pool lock held)
// ---------------------------------------------------------------------------
void BlockPool::on_io_complete(void* ctx, const Error& err, std::size_t bytes) noexcept {
  auto* io = static_cast<LoadContext*>(ctx);
  BlockPool* pool = io->pool;

  Error final_error = err;
  if (!static_cast<bool>(final_error.code)) {
    if (bytes != pool->config_.block_size_bytes) {
      final_error = Error{Errc::short_read, "backend completed " + std::to_string(bytes) + " of " +
                                                std::to_string(pool->config_.block_size_bytes) +
                                                " bytes"};
    } else if (pool->config_.verify_checksums) {
      const std::optional<std::uint64_t> expected = pool->backend_.expected_digest(io->id);
      if (expected.has_value()) {
 // Safe without the lock: a LOADING slot is never a victim, so this
 // buffer cannot be recycled until finish_load() runs below.
        const std::uint64_t actual = xxh64(pool->slots_[io->slot]->data, bytes);
        if (actual != *expected) {
          final_error = Error{Errc::checksum_mismatch,
                              "block " + std::to_string(io->id) + " expected " + hex64(*expected) +
                                  " got " + hex64(actual)};
        }
      }
    }
  }

#if PFKV_ENABLE_TEST_HOOKS
  if (pool->hook_ != nullptr) pool->hook_->on_load_complete(io->slot, io->id, final_error);
#endif
  pool->finish_load(io->slot, io->seq, final_error, bytes);
}

void BlockPool::finish_load(std::size_t slot, std::uint64_t seq, const Error& err, std::size_t bytes) {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);

  Slot& s = *slots_[slot];
  if (s.state != BlockState::Loading || s.load_seq != seq) {
 // Only reachable if a backend invokes a completion twice. Count the in-flight
 // slot down so shutdown() cannot hang, and leave the slot untouched.
    if (in_flight_loads_ > 0) --in_flight_loads_;
    space_cv_.notify_all();
    unlock_meta(lk);
    return;
  }

  if (!static_cast<bool>(err.code)) {
    ++stats_.loads_ok;
    stats_.bytes_read += static_cast<std::uint64_t>(bytes);
    s.state = BlockState::ResidentEvictable;
    s.referenced = true;
    touch_locked(slot);
    for (WaiterToken* waiter : s.waiters) {
      if (waiter->seq == seq) waiter->done = true;
    }
  } else {
 // I3: push the slot back to FREE and hand the *same* error to everyone who
 // was waiting on this load. No LOADING slot is ever left behind.
    ++stats_.load_errors;
    if (err.code == make_error_code(Errc::checksum_mismatch)) ++stats_.checksum_errors;
    if (err.code == make_error_code(Errc::short_read)) ++stats_.short_reads;
    auto it = index_.find(s.id);
    if (it != index_.end() && it->second == slot) index_.erase(it);
    s.id = kReservedBlockId;
    s.refcount = 0;
    s.state = BlockState::Free;
    for (WaiterToken* waiter : s.waiters) {
      if (waiter->seq == seq) {
        waiter->done = true;
        waiter->error = err;
      }
    }
  }

  if (in_flight_loads_ > 0) --in_flight_loads_;
  s.cv.notify_all();
  space_cv_.notify_all();
  unlock_meta(lk);
}

Error BlockPool::validate_backend_locked() {
  if (backend_checked_) return {};
  if (!backend_.is_open()) return Error{Errc::not_open, "storage backend is not open"};
  if (backend_.block_size() != config_.block_size_bytes) {
    return Error{Errc::invalid_configuration,
                 "backend serves " + std::to_string(backend_.block_size()) +
                     " byte blocks but the pool was configured for " +
                     std::to_string(config_.block_size_bytes)};
  }
  backend_checked_ = true;
  return {};
}

// ---------------------------------------------------------------------------
// Introspection
// ---------------------------------------------------------------------------
BlockPoolStats BlockPool::stats() const noexcept {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  const BlockPoolStats copy = stats_;
  unlock_meta(lk);
  return copy;
}

std::vector<BlockSlotSnapshot> BlockPool::snapshot() const {
  std::vector<BlockSlotSnapshot> out;
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  out.reserve(slots_.size());
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    const Slot& s = *slots_[i];
    BlockSlotSnapshot snap;
    snap.index = i;
    snap.state = s.state;
    snap.id = s.id;
    snap.refcount = s.refcount;
    snap.waiters = static_cast<std::uint32_t>(s.waiters.size());
    snap.referenced = s.referenced;
    out.push_back(snap);
  }
  unlock_meta(lk);
  return out;
}

std::string BlockPool::describe() const {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  const BlockPoolStats s = stats_;
  const std::size_t slot_count = slots_.size();
  const bool failed = !fatal_reason_.empty();
  const std::string reason = fatal_reason_;
  unlock_meta(lk);

  if (failed) return "BlockPool(FAILED: " + reason + ")";

  std::string out = "BlockPool(slots=" + std::to_string(slot_count) +
                    ", block=" + format_bytes(config_.block_size_bytes) +
                    ", policy=" + to_string(config_.policy) +
                    ", hits=" + std::to_string(s.hits) + ", misses=" + std::to_string(s.misses) +
                    ", dedup=" + std::to_string(s.dedup_waits) +
                    ", evictions=" + std::to_string(s.evictions) +
                    ", errors=" + std::to_string(s.load_errors) + ")";
  return out;
}

#if PFKV_ENABLE_TEST_HOOKS
void BlockPool::set_hook(IBlockPoolHook* hook) noexcept {
  std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
  lock_meta(lk);
  hook_ = hook;
  unlock_meta(lk);
}

bool BlockPool::meta_lock_held_by_current_thread() noexcept { return g_meta_depth > 0; }
#endif

// ---------------------------------------------------------------------------
// PinnedBlock
// ---------------------------------------------------------------------------
PinnedBlock::~PinnedBlock() { reset(); }

PinnedBlock::PinnedBlock(PinnedBlock&& other) noexcept
    : pool_(other.pool_),
      slot_(other.slot_),
      id_(other.id_),
      data_(other.data_),
      size_(other.size_) {
  other.pool_ = nullptr;
  other.slot_ = 0;
  other.id_ = 0;
  other.data_ = nullptr;
  other.size_ = 0;
}

PinnedBlock& PinnedBlock::operator=(PinnedBlock&& other) noexcept {
  if (this != &other) {
    reset();
    pool_ = other.pool_;
    slot_ = other.slot_;
    id_ = other.id_;
    data_ = other.data_;
    size_ = other.size_;
    other.pool_ = nullptr;
    other.slot_ = 0;
    other.id_ = 0;
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

void PinnedBlock::reset() noexcept {
  if (pool_ == nullptr) return;
  BlockPool* pool = pool_;
  const std::size_t slot = slot_;
  pool_ = nullptr;
  data_ = nullptr;
  slot_ = 0;
  id_ = 0;
  size_ = 0;
  pool->unpin(slot);
}

} // namespace pfkv
