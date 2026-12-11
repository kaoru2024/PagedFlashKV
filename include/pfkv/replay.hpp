// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — Open-loop replay of the Mooncake toolagent trace.
//
// The point of replaying the recorded timestamps instead of closing the loop
// around our own latency is that a slow system must still be offered the
// original request rate. Requests are therefore scheduled against an absolute
// clock derived from the trace, and latency is measured from the scheduled
// instant (coordinated-omission-free), not from the moment the driver got
// around to it.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <filesystem>
#include <string>
#include <vector>

#include "pfkv/types.hpp"

namespace pfkv {

struct TraceRequest {
  std::uint64_t timestamp_us = 0; // as recorded in the trace
  std::vector<BlockId> block_ids; // XXH64 of each hash_id in the request
};

// Parses toolagent_trace.jsonl (one JSON object per line, keys of interest:
// "timestamp" and "hash_ids"). Unknown keys are ignored; a malformed line is a
// hard error (replay_format_error) with the line number in the detail.
// blocks_per_chunk expands every hash_id into that many 256 KiB blocks, so the
// returned request carries hash_ids.size() * blocks_per_chunk block ids.
Result<std::vector<TraceRequest>> load_mooncake_trace(const std::filesystem::path& path,
                                                     std::size_t max_requests,
                                                     std::size_t blocks_per_chunk = 4);

// Maps the hash_ids of one request to block ids. Kept separate so the mapping
// rule is auditable: each hash_id chunk expands to blocks_per_chunk 256 KiB
// blocks, and the block id is XXH64(chunk_hash, block_index_within_chunk).
std::vector<BlockId> derive_block_ids(const std::vector<std::uint64_t>& hash_ids,
                                      std::size_t blocks_per_chunk);

struct ReplayStats {
  std::uint64_t requests_issued = 0;
  std::uint64_t requests_completed = 0;
  std::uint64_t schedule_lag_violations = 0; // issued later than scheduled
  std::chrono::nanoseconds total_scheduled{};
  std::chrono::nanoseconds total_elapsed{};
};

// Drives the open-loop schedule. The issue callback runs on the calling thread
// and must return once the request's I/O has been *issued* (or synchronously
// completed, for the mini-replay test); completion accounting is the caller's.
// speed > 1.0 compresses the trace timeline proportionally.
class OpenLoopDriver {
 public:
 // scheduled_ns is the request's offset from the start of the trace, already
 // divided by speed — not an absolute clock value. Callers that measure latency
 // add their own base instant taken immediately before run().
  using IssueFn = std::function<void(const TraceRequest&, std::uint64_t scheduled_ns)>;

  OpenLoopDriver() = default;
  ReplayStats run(const std::vector<TraceRequest>& trace, const IssueFn& issue, double speed = 1.0);
};

[[nodiscard]] std::uint64_t steady_ns() noexcept;

} // namespace pfkv
