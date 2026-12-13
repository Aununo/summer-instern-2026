# Figure 7 · Local CPU→NPU transfer latency

The benchmark transfers mapped host DRAM to a single NPU's HBM. SDMA issues one copy for one message, or 36 copies over four streams for 36 messages. AIV issues one load/store launch in either case. Each plotted point uses the AIV block count with the lowest measured median for that size. [Section 5.3](https://arxiv.org/pdf/2612.05370v1#page=6)

Load an Ascend C development environment and export `ASCEND_CANN_PACKAGE_PATH` to the SDK directory. The launchers use CMake, C++17 and the Ascend 910_9382 target by default. Run from the repository root.

```sh
mkdir -p results
DEVICE=0 WARMUP=3 ITERS=10 AIV_BLOCK_DIMS='1 2 4 8 16 24 32 48' \
  bash H2D-transfer-lantency/run_single_message_compare.sh > results/figure7-single.tsv
DEVICE=0 WARMUP=3 ITERS=10 AIV_BLOCK_DIMS='18 24 32 36 40 44 48' \
  bash H2D-transfer-lantency/run_36_message_compare.sh > results/figure7-36.tsv
```

The data tables give latency in microseconds. At 16 KiB, SDMA and AIV measure 20.49 and 22.68 μs for one message, and 242.56 and 154.05 μs for 36 messages. [Single-message data](data/single_message.tsv) · [36-message data](data/36_messages.tsv)
