# Archived measurement output

These CSVs are the raw output of `pfkv_bench_exp2_paths_comparison` and
`pfkv_bench_exp3_lookahead_overlap` on the development machine: WSL2 Ubuntu
22.04, ext4 on a VHDX virtual disk, RTX 3080 Laptop (sm_86), 16 vCPU.

Every row in `exp2_paths.csv` and `exp3_lookahead.csv` is labelled
`WSL2-NON-DEVICE` by the binaries themselves. They are retained as evidence that
the numbers in the README were produced by the code in this repository and not
transcribed, and they are explicitly **not** device truths: absolute throughput
and latency belong on native Linux with a real NVMe device.

The header comment block at the top of each CSV documents the columns.
