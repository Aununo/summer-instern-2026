# Layer-first Prefix KV Cache Loading for Low-latency Inference on Huawei CloudMatrix

This repository accompanies the arXiv v1 paper. It includes the layer-wise KV loading code for Mooncake and vLLM-Ascend and the measurement artifacts for Figures 5–9. [Paper](https://arxiv.org/pdf/2612.05370v1)

| Paper | Workload | Artifacts |
| --- | --- | --- |
| §4 | Mapped host memory, AIV H2D and layer-wise prefetch | [Implementation and setup](inference/README.md) |
| Figure 5 | Large SDMA transfers between two NPU dies | [Bandwidth benchmark](benchmark-bandwidth/README.md) |
| Figure 6 | Source-port counters for one NPU–NPU read over four streams | [Port measurements](sdma-port-imbalance/README.md) |
| Figure 7 | Local CPU→NPU latency for one and 36 messages | [H2D latency benchmark](H2D-transfer-lantency/README.md) |
| Figure 8 | Mooncake local H2D copy stack, 64 layers of 64 × 16 KiB | [Transfer-stack benchmark](mooncake-transfer-stack/README.md) |
| Figure 9 and §5.5 | Warm-start TTFT on one TP8 Qwen3-32B instance | [TTFT harness and samples](warm-start-ttft/README.md) |

Run the TTFT audit from the repository root with Python 3.10+ to recalculate the published P50 values.

```sh
python3 warm-start-ttft/audit_values.py
```

The experiment guides describe the Ascend driver and CANN requirements for hardware runs.
