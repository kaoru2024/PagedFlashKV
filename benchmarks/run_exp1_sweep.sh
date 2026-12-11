#!/usr/bin/env bash
# PagedFlashKV — experiment 1b: queue-depth and I/O-thread sweep.
#
# The README claims that 16 std::jthread workers feed ~24k IOPS at 256 KiB and
# that the blocking pread pool is the right tool at this granularity. That claim
# needs a curve, not a single point: this script sweeps QD and the backend thread
# count over the same store and emits one row per configuration.
#
# Usage: PFKV_STORE=/path/to/store PFKV_BLOCKS=512 benchmarks/run_exp1_sweep.sh
#        [PFKV_QDS="1 4 16 32"] [PFKV_THREADS="1 2 4 8 16"] [PFKV_ROUNDS=3]
set -euo pipefail

store=${PFKV_STORE:-/root/pfkv-data/exp1}
blocks=${PFKV_BLOCKS:-512}
rounds=${PFKV_ROUNDS:-3}
qds=${PFKV_QDS:-"1 2 4 8 16 32 64"}
threads_list=${PFKV_THREADS:-"1 2 4 8 16"}
bench=${PFKV_BENCH:-./build/gpu/pfkv_bench_storage}
out_dir=${PFKV_RESULTS:-/root/pfkv-data/results}

if [ ! -d "$store" ]; then
  echo "store directory not found: $store" >&2
  exit 2
fi
if [ ! -x "$bench" ]; then
  echo "benchmark binary not found or not executable: $bench" >&2
  exit 2
fi
mkdir -p "$out_dir"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
sweep_csv="$out_dir/exp1_sweep_${stamp}.csv"

echo "# PagedFlashKV experiment 1b: QD x threads sweep"
echo "# store=$store blocks=$blocks rounds=$rounds"
echo "# kernel=$(uname -sr) mode=O_DIRECT block=262144 B"
echo "# One row per (qd, threads). Throughput and percentiles come from the binary;"
echo "# samples_total = blocks * rounds, so P99.9 needs >= 1e5 (see )."
echo "qd,threads,blocks,rounds,samples,mibps,iops,p50_us,p99_us,p999_us,err" > "$sweep_csv"

for qd in $qds; do
  for threads in $threads_list; do
    line=$("$bench" --dir "$store" --blocks "$blocks" --qd "$qd" --threads "$threads" \
            --rounds "$rounds" --mode direct --out /dev/null 2>/dev/null \
            | grep '^SUMMARY mode=direct' || true)
    if [ -z "$line" ]; then
      echo "qd=$qd threads=$threads: no SUMMARY line (skipped)" >&2
      echo "$qd,$threads,$blocks,$rounds,0,0,0,0,0,0,1" >> "$sweep_csv"
      continue
    fi
    get() { printf '%s\n' "$line" | sed -n "s/.* $1=\([^ ]*\).*/\1/p"; }
    mibps=$(get mibps); iops=$(get iops); p50=$(get p50_us); p99=$(get p99_us); p999=$(get p999_us)
    samples=$((blocks * rounds))
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0\n' "$qd" "$threads" "$blocks" "$rounds" "$samples" \
      "$mibps" "$iops" "$p50" "$p99" "$p999" >> "$sweep_csv"
    printf 'qd=%-3s threads=%-3s %8s MiB/s %9s IOPS p50=%sus\n' "$qd" "$threads" "$mibps" "$iops" "$p50"
  done
done
echo "csv written: $sweep_csv"
