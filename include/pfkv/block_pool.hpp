// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — Tier-1 host block pool: the concurrent state machine.
//
// This header is the normative statement of the five
// engineering invariants; src/block_pool.cpp implements them and tests/ races
// them. Invariant -> test mapping:
//
//  I1 EVICTING tombstone interception ....... tests/test_evict_tombstone.cpp
//  I2 LOADING miss de-duplication ........... tests/test_loading_dedup.cpp
//  I3 deterministic error propagation ....... tests/test_error_propagation.cpp
//  I4 no lock held across blocking work ..... tests/test_lock_discipline.cpp
//  I5 O_DIRECT fail-loud + fixture probe .... tests/test_odirect_probe.cpp
//  I6 no victim while a load fan-out waits .. tests/test_evict_tombstone.cpp
//
// The pool owns Tier-1 memory (posix_memalign(4096, ...), one aligned
// allocation for all slots) and never copies payload bytes: the storage backend
// DMAs/O_DIRECTs straight into slot memory.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "pfkv/storage_backend.hpp"
#include "pfkv/types.hpp"

namespace pfkv {

class BlockPool;

// ---------------------------------------------------------------------------
// Eviction fence (I1 / ). Called by the pool with NO pool lock
// held and with the slot already marked EVICTING, immediately before the slot
// returns to FREE. Phase 2 supplies an implementation that synchronises the
// slot's cudaEvent_t so VRAM memory is never recycled while the GPU still reads
// it. Phase 1 uses NullReclaimer (no-op) for the host-only MVP.
// ---------------------------------------------------------------------------
class IBlockReclaimer {
 public:
  virtual ~IBlockReclaimer() = default;
  virtual void reclaim_slot(std::size_t slot_index, BlockId id) noexcept = 0;
};

class NullReclaimer final : public IBlockReclaimer {
 public:
  void reclaim_slot(std::size_t, BlockId) noexcept override {}
};

#if PFKV_ENABLE_TEST_HOOKS
// ---------------------------------------------------------------------------
// Deterministic instrumentation hooks (compiled only when PFKV_ENABLE_TEST_HOOKS
// is ON, i.e. never in a production build). Every callback runs OUTSIDE the
// pool meta-lock, so a hook may block, latch, or assert freely. Asserting
// !BlockPool::meta_lock_held_by_current_thread() inside a hook is the mechanical
// form of invariant I4.
// ---------------------------------------------------------------------------
class IBlockPoolHook {
 public:
  virtual ~IBlockPoolHook() = default;
 // Load lifecycle, invoked from the leader thread with the lock released.
  virtual void on_load_submit(std::size_t, BlockId) {}
 // Invoked from the backend I/O thread, before the slot state changes.
  virtual void on_load_complete(std::size_t, BlockId, const Error&) {}
 // Eviction lifecycle: after the slot was atomically flipped to EVICTING and
 // the lock was dropped, before reclaim_slot() is invoked. The tombstone window
 // for I1 lives exactly here.
  virtual void on_evicting_enter(std::size_t, BlockId) {}
  virtual void on_evicting_leave(std::size_t, BlockId) {}
 // Pin/unpin of a resident slot, invoked with the lock released.
  virtual void on_pin(std::size_t, BlockId) {}
  virtual void on_unpin(std::size_t, BlockId, std::uint32_t) {}
};
#endif

struct BlockPoolConfig {
  std::size_t slot_count = 64; // number of 256 KiB slots
  std::size_t block_size_bytes = kBlockSizeBytes; // must equal backend block_size
  EvictionPolicy policy = EvictionPolicy::Clock;
  bool verify_checksums = true; // XXH64 against the manifest
};

struct BlockPoolStats {
  std::uint64_t acquisitions = 0; // successful acquire() calls
  std::uint64_t hits = 0; // served by an already-resident slot (no wait)
  std::uint64_t misses = 0; // loads started by the calling thread (leader)
  std::uint64_t dedup_waits = 0; // threads that joined an in-flight load (I2)
  std::uint64_t tombstone_waits = 0; // threads blocked by an EVICTING slot (I1)
  std::uint64_t space_waits = 0; // threads blocked waiting for any free slot
  std::uint64_t evictions = 0;
  std::uint64_t loads_ok = 0;
  std::uint64_t load_errors = 0;
  std::uint64_t checksum_errors = 0;
  std::uint64_t short_reads = 0;
  std::uint64_t timeouts = 0;
  std::uint64_t prefetches = 0; // successful prefetch() calls
  std::uint64_t prefetch_skips = 0; // prefetch() found the block already resident/in-flight
  std::uint64_t bytes_read = 0;
};

// Debug/test view of one slot.
struct BlockSlotSnapshot {
  std::size_t index = 0;
  BlockState state = BlockState::Free;
  BlockId id = 0;
  std::uint32_t refcount = 0;
  std::uint32_t waiters = 0;
  bool referenced = false;
};

// ---------------------------------------------------------------------------
// PinnedBlock: RAII pin on a resident slot. Move-only. Destroying it decrements
// the pin count; when the count reaches zero the slot becomes evictable. The
// pointed-to bytes are valid until the pin is dropped. Holding a pin across
// another acquire() that can evict is safe by construction (pinned slots are
// never victims) but may deadlock if every slot is pinned; see 
// ---------------------------------------------------------------------------
class PinnedBlock {
 public:
  PinnedBlock() noexcept = default;
  ~PinnedBlock();

  PinnedBlock(const PinnedBlock&) = delete;
  PinnedBlock& operator=(const PinnedBlock&) = delete;
  PinnedBlock(PinnedBlock&& other) noexcept;
  PinnedBlock& operator=(PinnedBlock&& other) noexcept;

  [[nodiscard]] bool valid() const noexcept { return pool_ != nullptr; }
  [[nodiscard]] BlockId id() const noexcept { return id_; }
  [[nodiscard]] std::size_t slot() const noexcept { return slot_; }
  [[nodiscard]] std::byte* bytes() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

  void reset() noexcept;

 private:
  friend class BlockPool;
  PinnedBlock(BlockPool* pool, std::size_t slot, BlockId id, std::byte* data,
              std::size_t size) noexcept
      : pool_(pool), slot_(slot), id_(id), data_(data), size_(size) {}

  BlockPool* pool_ = nullptr;
  std::size_t slot_ = 0;
  BlockId id_ = 0;
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// BlockPool
// ---------------------------------------------------------------------------
class BlockPool {
 public:
  friend class PinnedBlock; // its destructor is the only way a pin is released

 // The backend must outlive the pool; the reclaimer (if any) must too.
  BlockPool(BlockPoolConfig config, IStorageBackend& backend, IBlockReclaimer* reclaimer = nullptr);
  ~BlockPool();

  BlockPool(const BlockPool&) = delete;
  BlockPool& operator=(const BlockPool&) = delete;

 // Blocking acquire. On a miss the calling thread enqueues exactly one backend
 // read (I2), then waits for it to finish. Concurrent callers of the same
 // BlockId share that single read.
  Result<PinnedBlock> acquire(BlockId id);
 // Deadline-bounded variant; returns Errc::timeout without cancelling the load
 // (the slot may still become resident afterwards).
  Result<PinnedBlock> acquire_for(BlockId id, std::chrono::milliseconds timeout);

 // Best-effort warm-up used by the lookahead scheduler. Never blocks on I/O,
 // never pins. Drops the attempt when no slot is free right now.
  Result<void> prefetch(BlockId id);

 // Stops accepting new work, wakes every waiter with Errc::closed and drains
 // in-flight loads. Idempotent; called by the destructor.
  void shutdown() noexcept;
 // Test/shutdown helper: true when no slot is LOADING or EVICTING.
  [[nodiscard]] bool wait_for_idle(std::chrono::milliseconds timeout) noexcept;

  [[nodiscard]] BlockPoolStats stats() const noexcept;
  [[nodiscard]] std::vector<BlockSlotSnapshot> snapshot() const;
  [[nodiscard]] std::size_t slot_count() const noexcept { return slots_.size(); }
  [[nodiscard]] std::size_t block_size() const noexcept { return config_.block_size_bytes; }
 // Backing host memory of the Tier-1 pool. Exposed so the Phase 2
 // scheduler can cudaHostRegister() it for the zero-CPU-copy path; the pool
 // itself stays CUDA-free. Callers must not free or reallocate it.
 // The pool owns writable memory: the constness of this accessor describes the
 // pool's bookkeeping, not the bytes, which the storage backend fills.
  [[nodiscard]] std::byte* host_bytes() const noexcept {
    return const_cast<std::byte*>(storage_.bytes());
  }
  [[nodiscard]] std::size_t host_bytes_size() const noexcept { return storage_.size(); }
  [[nodiscard]] BlockPoolConfig config() const noexcept { return config_; }
  [[nodiscard]] std::string describe() const;

#if PFKV_ENABLE_TEST_HOOKS
  void set_hook(IBlockPoolHook* hook) noexcept;
 // True when the calling thread currently holds this pool's meta-lock. Used by
 // hooks and by the backend under test to prove invariant I4 mechanically.
  [[nodiscard]] static bool meta_lock_held_by_current_thread() noexcept;
#endif

 private:
 // A waiter registers itself on the slot it is waiting for *before* releasing
 // the meta-lock, so a completion that fires synchronously (or on another
 // thread) can never be lost. The load outcome is delivered through this
 // token rather than being re-derived from the slot afterwards: after a failed
 // load the slot is immediately reusable, and a re-derivation would let a
 // later load on the same slot swallow the error that belongs to this waiter.
  struct WaiterToken {
    std::uint64_t seq = 0; // load sequence being awaited (0 for tombstone waits)
    bool done = false;
    Error error{}; // set only when the awaited load failed
  };

  struct LoadContext {
    BlockPool* pool = nullptr;
    std::size_t slot = 0;
    BlockId id = 0;
    std::uint64_t seq = 0;
  };

  struct Slot {
    BlockState state = BlockState::Free;
    BlockId id = kReservedBlockId;
    std::byte* data = nullptr; // start of this slot inside storage_
    std::uint32_t refcount = 0;
    bool referenced = true; // Clock second-chance bit
    bool in_lru = false; // lru_pos is valid only when true
    std::list<std::size_t>::iterator lru_pos{};
    std::uint64_t load_seq = 0; // sequence of the current/most recent load
    std::vector<WaiterToken*> waiters; // registered under mu_, always non-null
    std::condition_variable cv; // per-slot wait queue
    LoadContext io{}; // stable address handed to the backend
    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
  };

 // ---- internal state machine helpers ----
 // All of these require mu_ to be held EXCEPT finish_load(), which is invoked
 // from a backend I/O thread (completion trampoline) and takes mu_ itself.
  Result<PinnedBlock> acquire_locked(std::unique_lock<std::mutex>& lk, BlockId id,
                                     std::optional<std::chrono::steady_clock::time_point> deadline);
  std::optional<std::size_t> take_free_slot_locked(BlockId id);
  std::optional<std::size_t> select_victim_locked();
  void pin_locked(std::size_t slot);
  void unpin(std::size_t slot) noexcept;
  void touch_locked(std::size_t slot);
  void lru_remove_locked(std::size_t slot) noexcept;
  bool wait_for_token(std::unique_lock<std::mutex>& lk, Slot& slot, WaiterToken& token,
                      std::optional<std::chrono::steady_clock::time_point> deadline);
  void finish_load(std::size_t slot, std::uint64_t seq, const Error& err, std::size_t bytes);
  static void on_io_complete(void* ctx, const Error& err, std::size_t bytes) noexcept;
  Error validate_backend_locked();

  BlockPoolConfig config_;
  IStorageBackend& backend_;
  IBlockReclaimer* reclaimer_;

  mutable std::mutex mu_;
  std::condition_variable space_cv_; // any slot changed availability
  std::vector<std::unique_ptr<Slot>> slots_; // fixed size, never resized
  std::unordered_map<BlockId, std::size_t> index_; // id -> slot, resident/loading/evicting only
  std::list<std::size_t> lru_; // front = most recently used
  std::size_t clock_hand_ = 0;
  std::size_t free_hint_ = 0;
  std::uint64_t load_seq_counter_ = 0;
  std::size_t in_flight_loads_ = 0; // loads + evictions currently outside the lock
  bool backend_checked_ = false;
  bool shutting_down_ = false;
  bool closed_ = false;
  std::string fatal_reason_; // non-empty => every operation fails

  AlignedBuffer storage_; // slot_count * block_size_bytes, 4096-aligned
  BlockPoolStats stats_{};

#if PFKV_ENABLE_TEST_HOOKS
  IBlockPoolHook* hook_ = nullptr;
#endif
};

} // namespace pfkv
