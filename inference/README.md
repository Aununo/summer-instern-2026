# Layer-wise KV loading

Section 4 uses CANN 9.1.0, Mooncake 0.3.8.post1, vLLM 0.19.1 and vLLM-Ascend 0.19.1rc1. The vLLM-Ascend connector loads one layer ahead by default. Rank-local Mooncake Store memory is pinned and device-mapped. AIV consumes the cached INT8 K/V slices and writes directly to the destination HBM pages. [Section 4](https://arxiv.org/pdf/2612.05370v1#page=5)

- [Mooncake patches](../patches/mooncake-v0.3.8.post1/) contain Store host mapping, local-copy tracing and forced-async dispatch changes.
- [vLLM-Ascend patches](../patches/vllm-ascend-0.19.1rc1/) contain connector, prefetch and native C8 changes. [Worker hooks](local_cache_worker.py) enable single-instance INT8 offload and [backend switching](repair_switch.py) on the prepared stack.
- [AIV bridge and transport source](transport/) contain the mapped allocation and copy kernels, the additions to the historical Mooncake fusion path, and the scatter extension used by the TTFT harness. [Cross-layer sources](../warm-start-ttft/cross_layer/) implement the per-layer readiness protocol.

The end-to-end scripts require the prepared Mooncake transport and vLLM-Ascend builds. The local source set starts from the historical `AIV_H2D_BYTE_CAPPED_FUSION_V6` implementation for the transport patcher. Obtaining that base is required to regenerate the historical transport from source. The bridge and cross-layer kernel have their own build targets.

## Build the bridge and cross-layer kernel

Activate the Ascend CANN and ATB environments and a Python environment with the pinned vLLM, vLLM-Ascend, Mooncake and corresponding `torch`/`torch_npu`. Run the commands from the repository root using the CANN SDK path for your installation.

```sh
cmake -S inference/transport -B build/aiv \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH"
cmake --build build/aiv --target mooncake_aiv_bridge -j

cmake -S warm-start-ttft/cross_layer -B build/cross-layer \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH"
cmake --build build/cross-layer -j
```

## Start the TP8 service

Point the launcher at the local model checkpoint and prepared Mooncake installation. For the historical Figure 9 transport, use the build that supports scatter fusion, forced async and the quiet copy-trace switch. The launcher uses eight consecutive logical devices by default. Set `DEVICES` for your allocation.

```sh
export MODEL=/path/to/Qwen3-32B-W8A8C8
export MOONCAKE_PREFIX=/path/to/mooncake-install
export INFERENCE_TRANSPORT_LIB_DIR=/path/to/patched-transport/lib
export MC_ASCEND_AIV_BRIDGE="$PWD/build/aiv/libmooncake_aiv_bridge.so"
mkdir -p results
RESULTS=results/ttft-3840 bash inference/start_servers.sh
```

In a second terminal, wait for `curl -fsS http://127.0.0.1:8200/health` to succeed and run the matching TTFT command. Restart the service with `RESULTS=results/ttft-long` for the long-and-suffix case. For the cross-layer case set both `RESULTS=results/ttft-cross-layer` and `ONE_AIV_BUILD="$PWD/build/cross-layer"` on the launch command. [TTFT commands and sample format](../warm-start-ttft/README.md)
