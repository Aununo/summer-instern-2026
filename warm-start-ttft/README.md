# Figure 9 and §5.5 · Warm-start TTFT

The workload serves Qwen3-32B with INT8 C8 KV, TP8 and concurrency 1. The seed request populates rank-local CPU slots. The benchmark overwrites HBM KV before each cache-hit request, verifies the generated response, and checks KV bytes in a separate validation request. TTFT is client wall time to the first non-empty streamed text. [Section 5.5](https://arxiv.org/pdf/2612.05370v1#page=7)

| Published comparison | Baseline | AIV | P50, baseline → AIV |
| --- | --- | --- | ---: |
| Figure 9, 3,840-token prompt | Layer-wise forced-async SDMA | Layer-wise AIV | 126.54 → 118.99 ms |
| Figure 9, 6,912-token prompt | Layer-wise forced-async SDMA | Layer-wise AIV | 192.75 → 167.88 ms |
| §5.5, 3,840-token full-block hit | Bulk forced-async SDMA | Layer-wise AIV (no cross-layer fusion) | 113.19 → 118.99 ms |
| §5.5, 3,840-token hit + 128-token suffix | Bulk forced-async SDMA | Layer-wise AIV | 388.87 → 369.09 ms |
| §5.5, 6,912-token full-block hit | Bulk forced-async SDMA | Cross-layer fused AIV | 159.77 → 141.53 ms |

At 3,840 tokens, the 118.99 ms result uses one AIV kernel launch for all 60 K/V slices **within each layer**, for 64 launches per rank. Comparing it with bulk SDMA changes both the loading schedule and the copy backend. Figure 9 keeps the layer-wise schedule fixed when comparing SDMA and AIV.

Only the last row uses cross-layer fusion. In that separate run, each rank launches one AIV kernel for all 64 layers and checks readiness before using each layer. Prepacking happens before timing. All SDMA baselines use `aclrtMemcpyAsync`.

The TSV preserves the measured TTFT, paired round, original position and token counts for the reported comparisons. Each series has 12 samples with detailed trace disabled. Positions preserve the order in the original run. [TTFT samples](data/samples.tsv) · [P50 verification](audit_values.py)

```sh
python3 warm-start-ttft/audit_values.py
```

## Running the benchmark

Follow the implementation setup to start a fresh local service for each workload. The public driver retains the validation and timing protocol for the listed workloads. [Setup and transport requirements](../inference/README.md)

```sh
python3 warm-start-ttft/measure.py full-3840 results/ttft-3840
python3 warm-start-ttft/measure.py long-and-suffix results/ttft-long
python3 warm-start-ttft/measure.py cross-layer results/ttft-cross-layer
```

The results directory must match the one used by the running service. The driver writes checked, warm-up and measured requests to `samples.jsonl`. Use the measured phase when computing P50.
