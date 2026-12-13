# Figure 6 · Source-port traffic for SDMA reads

One logical NPU–NPU read is split across four streams. The destination initiates the copies and the probe samples seven source-die UB port TX counters. [Section 5.2](https://arxiv.org/pdf/2612.05370v1#page=6)

The retained samples contain 50 trials at 256 B and 30 per size from 512 B through 8 MiB, with a 3 ms sampling window. The paper text states 20 trials per message size. [256 B dataset](data/256B.tsv) · [512 B–8 MiB dataset](data/512B-8MiB.tsv)

The sampler requires CANN, CMake, a C++17 compiler and the driver's DCMI development header and library. Set `ASCEND_CANN_PACKAGE_PATH` to the SDK directory and set the source card and chip IDs to the physical die behind `SRC`. The logical devices must have peer access.

```sh
mkdir -p results
SRC=0 DST=2 SRC_SMI_CARD=0 SRC_SMI_CHIP=0 TRIALS=50 \
  HCCS_PROFILE_MS=3 HCCS_DELAY_US=2000 MESSAGE_SIZES=256 \
  bash sdma-port-imbalance/run_single_message_hccs.sh > results/figure6-256B.tsv
SRC=0 DST=2 SRC_SMI_CARD=0 SRC_SMI_CHIP=0 TRIALS=30 \
  HCCS_PROFILE_MS=3 HCCS_DELAY_US=2000 \
  MESSAGE_SIZES='512 1K 2K 4K 8K 16K 32K 64K 128K 256K 512K 1M 2M 4M 8M' \
  bash sdma-port-imbalance/run_single_message_hccs.sh > results/figure6-512B-8MiB.tsv
```

Group the TSV rows by logical message size. Eligible trials have `payload_captured=1`, `copy_fits_window=1`, and nonnegative TX counts on all seven ports. Select the most frequent seven-port vector when it occurs at least three times and accounts for at least 20% of eligible trials. For its TX counts `x_i`, Jain's fairness index is the square of their sum divided by seven times the sum of their squares. An all-zero vector has fairness 1.
