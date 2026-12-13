# Figure 8 · Mooncake local H2D transfer stack

Each iteration submits 64 layer transfers through Mooncake, each with 64 slices of 16 KiB. The timed interval covers API submission, slice processing, dispatch and device completion for 64 MiB on one NPU. The benchmark checks the copied bytes. [Section 5.4](https://arxiv.org/pdf/2612.05370v1#page=7)

| Metric | SDMA (ms) | AIV load/store (ms) |
| --- | ---: | ---: |
| Mean | 45.600 | 24.725 |
| P50 | 45.303 | 24.837 |
| P95 | 50.590 | 26.935 |

The retained SDMA terminal summary matches the table. The archival material available for AIV is its published summary, so the individual AIV timings and its percentiles cannot be independently reconstructed. [Published values](data/published_values.tsv) · [SDMA terminal summary](data/sdma-summary.txt)

Use the patched Mooncake Python bindings, transport library, and AIV bridge described in the setup. Activate that Python/CANN environment and export `MC_ASCEND_AIV_BRIDGE` before running the benchmark. `KV_DEVICE` selects the logical NPU. [Transport setup](../inference/README.md)

```sh
KV_COPY_BACKEND=sdma bash mooncake-transfer-stack/run.sh
KV_COPY_BACKEND=aiv bash mooncake-transfer-stack/run.sh
```
