#!/usr/bin/env bash

set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BACKEND=${KV_COPY_BACKEND:-sdma}
TRACE=${KV_TRACE:-0}
RESULTS=${RESULTS:-$ROOT/results/figure8}
PYTHON=${PYTHON:-python3}
: "${MC_ASCEND_AIV_BRIDGE:?Set MC_ASCEND_AIV_BRIDGE to the built bridge library}"
export MC_ASCEND_AIV_BRIDGE KV_COPY_BACKEND=$BACKEND
unset MC_ASCEND_LOCAL_COPY_FORCE_ASYNC MC_ASCEND_LOCAL_COPY_FORCE_SYNC

if [ "$TRACE" = 1 ]; then
    export MC_ASCEND_LOCAL_COPY_TRACE=1
elif [ "$TRACE" = 0 ]; then
    unset MC_ASCEND_LOCAL_COPY_TRACE
else
    echo "KV_TRACE must be 0 or 1" >&2
    exit 2
fi

case "$BACKEND" in
    sdma)
        export MC_ASCEND_HYBRID_AIV=0
        export MC_ASCEND_LOCAL_COPY_FORCE_ASYNC=1
        ;;
    aiv)
        export MC_ASCEND_HYBRID_AIV=1
        unset MC_ASCEND_LOCAL_COPY_FORCE_ASYNC
        ;;
    *)
        echo "KV_COPY_BACKEND must be sdma or aiv" >&2
        exit 2
        ;;
esac

export MC_ASCEND_AIV_MAX_BYTES_PER_LAUNCH=${KV_AIV_LAUNCH_BYTES:-131072}
export MC_ASCEND_AIV_SUBMESSAGE_BYTES=${KV_BLOCK_BYTES:-16384}

mkdir -p -- "$RESULTS"
LOG="$RESULTS/$BACKEND.log"
"$PYTHON" - <<'PYTHON' 2>&1 | tee "$LOG"
import os
import statistics
import time
import ctypes

import torch
import torch_npu
from mooncake.engine import TransferEngine


backend = os.environ["KV_COPY_BACKEND"]
device = int(os.getenv("KV_DEVICE", "0"))
block_bytes = int(os.getenv("KV_BLOCK_BYTES", "16384"))
blocks_per_layer = int(os.getenv("KV_BLOCKS_PER_LAYER", "64"))
layers = int(os.getenv("KV_LAYERS", "64"))
warmup = int(os.getenv("KV_WARMUP", "3"))
iterations = int(os.getenv("KV_ITERS", "10"))
alignment = 2 * 1024 * 1024
layer_bytes = block_bytes * blocks_per_layer
registration_bytes = ((layer_bytes + alignment - 1) // alignment) * alignment

assert block_bytes == 16384, "Qwen3 C8 KV block must be 16 KiB"
assert blocks_per_layer > 0
assert layers > 0

torch.npu.set_device(device)

bridge = ctypes.CDLL(os.environ["MC_ASCEND_AIV_BRIDGE"])
try:
    alloc_mapped_host = bridge.mooncakeAivAllocMappedHost
    free_mapped_host = bridge.mooncakeAivFreeMappedHost
except AttributeError as error:
    raise RuntimeError(
        "AIV bridge is stale; run phase4_build_mooncake_hybrid_aiv.sh "
        "with AIV_BRIDGE_ONLY=1"
    ) from error
alloc_mapped_host.argtypes = [
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_void_p),
]
alloc_mapped_host.restype = ctypes.c_int
free_mapped_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
free_mapped_host.restype = ctypes.c_int

source_allocation = ctypes.c_void_p()
source_mapped = ctypes.c_void_p()
assert alloc_mapped_host(
    layer_bytes, alignment, ctypes.byref(source_allocation),
    ctypes.byref(source_mapped)
) == 0
source_ptr = source_mapped.value
assert source_ptr is not None and source_ptr % alignment == 0
ctypes.memset(source_ptr, 0xA5, layer_bytes)

# HCCS device registrations require a 2 MiB-aligned base address.
target_backing = torch.empty(
    registration_bytes + alignment - 1, dtype=torch.uint8, device=f"npu:{device}"
)
target_offset = (-target_backing.data_ptr()) % alignment
target = target_backing[target_offset : target_offset + layer_bytes]
assert target.data_ptr() % alignment == 0

engine = TransferEngine()
assert engine.initialize("127.0.0.1", "P2PHANDSHAKE", "rdma", "") == 0
endpoint = f"127.0.0.1:{engine.get_rpc_port()}"
assert engine.register_memory(source_ptr, layer_bytes) == 0
assert engine.register_memory(target.data_ptr(), registration_bytes) == 0

source_blocks = [source_ptr + i * block_bytes for i in range(blocks_per_layer)]
target_blocks = [target.data_ptr() + i * block_bytes for i in range(blocks_per_layer)]
lengths = [block_bytes] * blocks_per_layer


def copy_stack() -> float:
    started = time.perf_counter_ns()
    for _ in range(layers):
        rc = engine.batch_transfer_sync_write(
            endpoint, source_blocks, target_blocks, lengths
        )
        if rc != 0:
            raise RuntimeError(f"batch_transfer_sync_write failed: rc={rc}")
    torch.npu.synchronize()
    return (time.perf_counter_ns() - started) / 1e6


for _ in range(warmup):
    copy_stack()
latencies_ms = [copy_stack() for _ in range(iterations)]

assert bool(torch.all(target.cpu() == 0xA5)), "C8 KV data mismatch"
assert engine.unregister_memory(target.data_ptr()) == 0
assert engine.unregister_memory(source_ptr) == 0
assert free_mapped_host(source_allocation, source_mapped) == 0

ordered = sorted(latencies_ms)
p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
print("QWEN3_C8_MOONCAKE_DATA_OK=1")
print(f"BACKEND={backend.upper()}")
print(f"DEVICE={device}")
print(f"BLOCK_BYTES={block_bytes}")
print(f"BLOCKS_PER_LAYER={blocks_per_layer}")
print(f"LAYERS={layers}")
print(f"BYTES_PER_RANK={layer_bytes * layers}")
print(f"WARMUP={warmup}")
print(f"ITERATIONS={iterations}")
print(f"TRANSFER_STACK_MEAN_MS={statistics.mean(latencies_ms):.3f}")
print(f"TRANSFER_STACK_P50_MS={statistics.median(latencies_ms):.3f}")
print(f"TRANSFER_STACK_P95_MS={p95:.3f}")
print(f"TRANSFER_STACK_MIN_MS={min(latencies_ms):.3f}")
PYTHON
