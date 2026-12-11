// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — coordinated-omission-free replay of the Mooncake tool-agent trace.
//
// The trace is replayed on a fixed absolute schedule: a slow system is still
// offered the recorded request rate, and latency is measured from the scheduled
// instant. That is the whole difference between an open-loop benchmark and the
// closed-loop feedback that systematically under-reports tail latency.
#include "pfkv/replay.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "pfkv/xxhash64.hpp"

namespace pfkv {

namespace {

constexpr const char* kTimestampKey = "\"timestamp\"";
constexpr const char* kHashIdsKey = "\"hash_ids\"";

// Skips whitespace starting at pos.
std::size_t skip_ws(const std::string& text, std::size_t pos) {
  while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) ++pos;
  return pos;
}

// Locates "key" : value and returns the position of the value.
std::optional<std::size_t> find_value_pos(const std::string& line, const char* key) {
  const std::size_t key_pos = line.find(key);
  if (key_pos == std::string::npos) return std::nullopt;
  std::size_t pos = line.find(':', key_pos + std::strlen(key));
  if (pos == std::string::npos) return std::nullopt;
  return skip_ws(line, pos + 1);
}

std::optional<std::uint64_t> parse_u64_at(const std::string& line, std::size_t pos) {
  if (pos >= line.size()) return std::nullopt;
  if (std::isdigit(static_cast<unsigned char>(line[pos])) == 0) return std::nullopt;
  std::uint64_t value = 0;
  while (pos < line.size() && std::isdigit(static_cast<unsigned char>(line[pos])) != 0) {
    value = value * 10 + static_cast<std::uint64_t>(line[pos] - '0');
    ++pos;
  }
  return value;
}

// Collects the integers of a flat array, tolerating unknown nesting by tracking
// bracket depth: only numbers at depth 1 are values of this array.
Result<std::vector<std::uint64_t>> parse_u64_array_at(const std::string& line, std::size_t pos) {
  if (pos >= line.size() || line[pos] != '[') {
    return Error{Errc::replay_format_error, "expected '[' for the hash_ids array"};
  }
  std::vector<std::uint64_t> values;
  int depth = 0;
  while (pos < line.size()) {
    const char ch = line[pos];
    if (ch == '[') {
      ++depth;
      ++pos;
      continue;
    }
    if (ch == ']') {
      --depth;
      ++pos;
      if (depth == 0) return values;
      continue;
    }
    if (std::isdigit(static_cast<unsigned char>(ch)) != 0) {
      std::uint64_t value = 0;
      while (pos < line.size() && std::isdigit(static_cast<unsigned char>(line[pos])) != 0) {
        value = value * 10 + static_cast<std::uint64_t>(line[pos] - '0');
        ++pos;
      }
      if (depth == 1) values.push_back(value);
      continue;
    }
    ++pos;
  }
  return Error{Errc::replay_format_error, "unterminated hash_ids array"};
}

} // namespace

std::vector<BlockId> derive_block_ids(const std::vector<std::uint64_t>& hash_ids,
                                     std::size_t blocks_per_chunk) {
  std::vector<BlockId> blocks;
  if (blocks_per_chunk == 0) return blocks;
  blocks.reserve(hash_ids.size() * blocks_per_chunk);
  for (std::uint64_t chunk_hash : hash_ids) {
    for (std::size_t block = 0; block < blocks_per_chunk; ++block) {
 // Seed the hash with the within-chunk index so the N blocks of one chunk
 // are distinct while the mapping stays a pure function of the trace.
      blocks.push_back(xxh64(&chunk_hash, sizeof(chunk_hash), static_cast<std::uint64_t>(block) + 1));
    }
  }
  return blocks;
}

Result<std::vector<TraceRequest>> load_mooncake_trace(const std::filesystem::path& path,
                                                     std::size_t max_requests,
                                                     std::size_t block_ids_per_request) {
  std::FILE* file = std::fopen(path.string().c_str(), "rb");
  if (file == nullptr) {
    return Error{Errc::not_found, "cannot open trace file '" + path.string() + "'"};
  }

  std::vector<TraceRequest> requests;
  char buffer[1 << 16];
  std::size_t line_number = 0;
  while (std::fgets(buffer, sizeof(buffer), file) != nullptr) {
    ++line_number;
    std::string line(buffer);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (line.empty()) continue;

    const std::optional<std::size_t> ts_pos = find_value_pos(line, kTimestampKey);
    if (!ts_pos.has_value()) {
      std::fclose(file);
 // The key may legitimately be named differently in a newer export; say
 // exactly what was missing rather than silently producing an empty trace.
      return Error{Errc::replay_format_error,
                   "line " + std::to_string(line_number) + ": missing " + kTimestampKey};
    }
    const std::optional<std::uint64_t> timestamp = parse_u64_at(line, *ts_pos);
    if (!timestamp.has_value()) {
      std::fclose(file);
      return Error{Errc::replay_format_error,
                   "line " + std::to_string(line_number) + ": timestamp is not an integer"};
    }

    const std::optional<std::size_t> ids_pos = find_value_pos(line, kHashIdsKey);
    if (!ids_pos.has_value()) {
      std::fclose(file);
      return Error{Errc::replay_format_error,
                   "line " + std::to_string(line_number) + ": missing " + kHashIdsKey};
    }
    Result<std::vector<std::uint64_t>> hash_ids = parse_u64_array_at(line, *ids_pos);
    if (!hash_ids.ok()) {
      std::fclose(file);
      return Error{Errc::replay_format_error,
                   "line " + std::to_string(line_number) + ": " + hash_ids.error().detail};
    }

    TraceRequest request;
    request.timestamp_us = *timestamp;
    request.block_ids = derive_block_ids(hash_ids.value(), block_ids_per_request);
    requests.push_back(std::move(request));

    if (max_requests != 0 && requests.size() >= max_requests) break;
  }
  std::fclose(file);
  return requests;
}

ReplayStats OpenLoopDriver::run(const std::vector<TraceRequest>& trace, const IssueFn& issue,
                                double speed) {
  ReplayStats stats;
  if (trace.empty() || !issue) return stats;
  if (!(speed > 0.0)) speed = 1.0;

  const std::uint64_t trace_start_us = trace.front().timestamp_us;
  const auto wall_start = std::chrono::steady_clock::now();

  for (const TraceRequest& request : trace) {
    const std::uint64_t offset_us_raw =
        request.timestamp_us > trace_start_us ? request.timestamp_us - trace_start_us : 0;
    const auto offset_ns =
        std::chrono::nanoseconds{static_cast<std::int64_t>(static_cast<double>(offset_us_raw) * 1000.0 / speed)};
    const auto target = wall_start + offset_ns;

    const auto now = std::chrono::steady_clock::now();
    if (now < target) {
      std::this_thread::sleep_until(target);
    } else if (now - target > std::chrono::milliseconds(1)) {
 // Recorded, never corrected: silently "catching up" would hide the very
 // backlog an open-loop replay is supposed to expose.
      ++stats.schedule_lag_violations;
    }
    issue(request, static_cast<std::uint64_t>(offset_ns.count()));
    ++stats.requests_issued;
  }

  stats.total_elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - wall_start);
  stats.total_scheduled = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::microseconds(trace.back().timestamp_us > trace_start_us
                                    ? trace.back().timestamp_us - trace_start_us
                                    : 0));
  stats.requests_completed = stats.requests_issued;
  return stats;
}

std::uint64_t steady_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
 .count());
}

} // namespace pfkv
