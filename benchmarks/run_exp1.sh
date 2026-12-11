#!/usr/bin/env bash
# PagedFlashKV experiment 1 runner: storage-path microbenchmark.
#
# Configuration (environment):
#   PFKV_STORE    store directory (default: <repo>/data/exp1-store)
#   BLOCKS         blocks read per pass (default: 16384, i.e. 4 GiB at 256 KiB)
#   QD             queue depth submitted per batch (default: 16)
#   ROUNDS         measured passes (default: 3; use ROUNDS=8 for >1e5 samples)
#   WARM           warm-up passes (default: 1, or 0 when COLD=1)
#   MODE           direct | buffered | both (default: both)
#   COLD           1 = drop the page cache before each buffered round (needs root)
#   RESULTS_DIR    CSV directory (default: <repo>/results)
#   PFKV_BENCH    explicit path to pfkv_bench_storage
#
# The store must already exist; this script never creates or modifies it.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
STORE_DIR="${PFKV_STORE:-$ROOT_DIR/data/exp1-store}"
BLOCKS="${BLOCKS:-16384}"
QD="${QD:-16}"
ROUNDS="${ROUNDS:-3}"
COLD="${COLD:-0}"
MODE="${MODE:-both}"
if [[ -z "${WARM:-}" ]]; then
  # COLD requires a genuine cold first pass; the binary rejects --warm > 0 with --cold.
  if [[ "$COLD" == "1" ]]; then
    WARM=0
  else
    WARM=1
  fi
fi
RESULTS_DIR="${RESULTS_DIR:-$ROOT_DIR/results}"
PFKV_BENCH="${PFKV_BENCH:-}"

die() {
  printf 'run_exp1: %s\n' "$*" >&2
  exit 2
}

info() {
  printf '%s\n' "$*"
}

[[ -d "$STORE_DIR" ]] ||
  die "store missing: $STORE_DIR (create it first with: pfkv_ingest --dir '$STORE_DIR' --blocks '$BLOCKS')"

[[ "$BLOCKS" =~ ^[1-9][0-9]*$ ]] || die "BLOCKS must be a positive integer (got '$BLOCKS')"
[[ "$QD" =~ ^[1-9][0-9]*$ ]] || die "QD must be a positive integer (got '$QD')"
[[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || die "ROUNDS must be a positive integer (got '$ROUNDS')"
[[ "$WARM" =~ ^[0-9]+$ ]] || die "WARM must be a non-negative integer (got '$WARM')"
[[ "$COLD" == "0" || "$COLD" == "1" ]] || die "COLD must be 0 or 1 (got '$COLD')"
case "$MODE" in
  direct | buffered | both) ;;
  *) die "MODE must be direct, buffered or both (got '$MODE')" ;;
esac

BENCH="$PFKV_BENCH"
if [[ -z "$BENCH" ]]; then
  for candidate in \
    "$ROOT_DIR/build/release/pfkv_bench_storage" \
    "$ROOT_DIR/build/debug/pfkv_bench_storage" \
    "$ROOT_DIR/build/pfkv_bench_storage"; do
    if [[ -x "$candidate" ]]; then
      BENCH="$candidate"
      break
    fi
  done
fi
if [[ -z "$BENCH" ]] && command -v pfkv_bench_storage >/dev/null 2>&1; then
  BENCH="$(command -v pfkv_bench_storage)"
fi
[[ -n "$BENCH" && -x "$BENCH" ]] ||
  die "benchmark binary not found (build the release preset or set PFKV_BENCH)"

info "== PagedFlashKV experiment 1: storage-path microbenchmark =="
info "utc         : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
info "host        : $(hostname 2>/dev/null || printf 'unknown')"
info "uname       : $(uname -srmo 2>/dev/null || uname -a)"
KERNEL_RELEASE="$(uname -r 2>/dev/null || printf 'unknown')"
case "$KERNEL_RELEASE" in
  *WSL* | *microsoft* | *Microsoft*)
    ENVIRONMENT="WSL2-NON-DEVICE"
    ;;
  *)
    ENVIRONMENT="native-linux (confirm bare metal before publishing per )"
    ;;
esac
info "environment : $ENVIRONMENT"
CPU_MODEL="$(awk -F': ' '/^model name[[:space:]]*:/ {print $2; exit}' /proc/cpuinfo 2>/dev/null || true)"
[[ -n "$CPU_MODEL" ]] || CPU_MODEL="unknown"
info "cpu         : $CPU_MODEL ($(nproc 2>/dev/null || printf '?') logical CPUs)"
info "meminfo     : $(grep -E '^(MemTotal|MemAvailable|Cached):' /proc/meminfo | tr -s ' \t' ' ' | paste -sd ';' -)"
if command -v git >/dev/null 2>&1 && git -C "$ROOT_DIR" rev-parse --short HEAD >/dev/null 2>&1; then
  GIT_REV="$(git -C "$ROOT_DIR" rev-parse --short HEAD)"
  if [[ -n "$(git -C "$ROOT_DIR" status --porcelain 2>/dev/null | head -n 1)" ]]; then
    GIT_REV="${GIT_REV}-dirty"
  fi
else
  GIT_REV="unavailable"
fi
info "git         : $GIT_REV"
info "store       : $STORE_DIR"
if STORE_DF="$(df -h --output=source,fstype,size,avail "$STORE_DIR" 2>/dev/null | tail -n 1)"; then
  info "filesystem  : $STORE_DF"
fi
if command -v findmnt >/dev/null 2>&1; then
  STORE_MOUNT="$(findmnt -no SOURCE,FSTYPE,OPTIONS --target "$STORE_DIR" 2>/dev/null | tail -n 1 || true)"
  if [[ -n "$STORE_MOUNT" ]]; then
    info "mount       : $STORE_MOUNT"
  fi
fi
info "workload    : blocks=$BLOCKS qd=$QD rounds=$ROUNDS warm=$WARM mode=$MODE cold=$COLD"
info "binary      : $BENCH"
PRESET="unknown"
case "$BENCH" in
  */release/*) PRESET="release" ;;
  */debug/*) PRESET="debug" ;;
  */asan/*) PRESET="asan" ;;
  */tsan/*) PRESET="tsan" ;;
esac
PRESET="${PFKV_PRESET:-$PRESET}"
info "preset      : $PRESET"

mkdir -p "$RESULTS_DIR" || die "cannot create results directory: $RESULTS_DIR"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$RESULTS_DIR/exp1_${stamp}.csv"
if [[ -e "$OUT" ]]; then
  OUT="$RESULTS_DIR/exp1_${stamp}_$$.csv"
fi
info "csv         : $OUT"
info ""

EXTRA_ARGS=()
if [[ "$COLD" == "1" ]]; then
  EXTRA_ARGS+=(--cold)
fi

rc=0
"$BENCH" \
  --dir "$STORE_DIR" \
  --blocks "$BLOCKS" \
  --qd "$QD" \
  --rounds "$ROUNDS" \
  --warm "$WARM" \
  --mode "$MODE" \
  --out "$OUT" \
  "${EXTRA_ARGS[@]}" || rc=$?

if ((rc != 0)); then
  printf 'run_exp1: benchmark exited %d (partial CSV: %s)\n' "$rc" "$OUT" >&2
  exit "$rc"
fi

info ""
info "wrote $OUT"
