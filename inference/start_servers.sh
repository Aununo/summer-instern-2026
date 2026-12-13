#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${MODEL:?Set MODEL to a local Qwen3-32B W8A8C8 checkpoint}"
: "${MOONCAKE_PREFIX:?Set MOONCAKE_PREFIX to the patched Mooncake installation}"
: "${INFERENCE_TRANSPORT_LIB_DIR:?Set INFERENCE_TRANSPORT_LIB_DIR to the patched transport library directory}"
: "${MC_ASCEND_AIV_BRIDGE:?Set MC_ASCEND_AIV_BRIDGE to the AIV bridge library}"
: "${RESULTS:?Set RESULTS to a fresh output directory}"
PYTHON=${PYTHON:-python3}
DEVICES=${DEVICES:-0,1,2,3,4,5,6,7}

test -d "$MODEL"
test -x "$MOONCAKE_PREFIX/bin/mooncake_master"
test -r "$INFERENCE_TRANSPORT_LIB_DIR/ascend_transport.so"
test -r "$MC_ASCEND_AIV_BRIDGE"

WORKER=bulk_control.BulkControl
if [[ -n ${ONE_AIV_BUILD:-} ]]; then
    test -r "$ONE_AIV_BUILD/liblayer_bridge.so"
    test -r "$ONE_AIV_BUILD/lib/liblayer_kernel.so"
    WORKER=one_worker.OneWorker
fi

mkdir -- "$RESULTS"
RESULTS=$(realpath -- "$RESULTS")
export MOONCAKE_CONFIG_PATH="$RESULTS/mooncake-store.json"
if [[ -n ${ONE_AIV_BUILD:-} ]]; then
    export ONE_AIV_BUILD
    "$PYTHON" - "$ROOT/inference/mooncake-store.json" >"$MOONCAKE_CONFIG_PATH" <<'PYTHON'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
config["global_segment_size"] = 768 * 1024**2
print(json.dumps(config))
PYTHON
else
    cp -- "$ROOT/inference/mooncake-store.json" "$MOONCAKE_CONFIG_PATH"
fi
export PYTHONPATH="$ROOT/inference${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$INFERENCE_TRANSPORT_LIB_DIR:$MOONCAKE_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

unset MC_ASCEND_LOCAL_COPY_FORCE_SYNC MC_ASCEND_DEVICE_LOCAL_ONLY
unset VLLM_ASCEND_LAYERWISE_TRACE MC_ASCEND_LOCAL_COPY_TRACE MC_ASCEND_LOCAL_COPY_DETAIL_TRACE
unset LOCAL_RANK RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
export INFERENCE_SINGLE_MODEL=1 ENFORCE_EAGER=0
export ASCEND_RT_VISIBLE_DEVICES="$DEVICES" HCCL_NPU_SOCKET_PORT_RANGE=auto
export VLLM_SERVER_DEV_MODE=1 TASK_QUEUE_ENABLE=1 SPT_NOENV=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1 TE_PARALLEL_COMPILER=1 CANN_KNOWLEDGE_BANK_PROCESS_NUM=1
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_BUFFER_POOL=4:8 ASCEND_THREAD_POOL_SIZE=1
export MC_ASCEND_AIV_BRIDGE MC_ASCEND_STORE_ROLE=kv_consumer MC_ASCEND_AIV_HOST_MAPPING=1
export MC_ASCEND_CONSUMER_SEGMENT_FILE="$RESULTS/qwen3-consumer-segment.txt"
export MC_STORE_MEMCPY=0 MC_STORE_REMOVE_AFTER_GET=0
export MC_ASCEND_LOCAL_COPY_FORCE_ASYNC=1 MC_ASCEND_HYBRID_AIV=0 MC_ASCEND_COPY_SLICE_BYTES=0
export MC_ASCEND_AIV_MAX_BYTES_PER_LAUNCH=2097152 MC_ASCEND_AIV_SUBMESSAGE_BYTES=8192 MC_ASCEND_AIV_BLOCK_DIM=48

master=
server=
cleanup() {
    if [[ -n $server ]]; then
        kill -- "-$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    if [[ -n $master ]]; then
        kill "$master" 2>/dev/null || true
        wait "$master" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$MOONCAKE_PREFIX/bin/mooncake_master" --port=50051 >"$RESULTS/qwen3-master.log" 2>&1 &
master=$!
sleep 2
kill -0 "$master"

store='{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"backend":"mooncake","use_layerwise":true,"load_async":false,"consumer_is_to_load":true,"consumer_is_to_put":true,"lookup_rpc_port":8200,"layerwise_prefetch_depth":1}}'
setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name qwen3-32b --host 127.0.0.1 --port 8200 \
    --tensor-parallel-size 8 --distributed-executor-backend mp \
    --worker-cls local_cache_worker.LocalCacheWorker --worker-extension-cls "$WORKER" \
    --dtype bfloat16 --quantization ascend --trust-remote-code \
    --max-model-len 7168 --max-num-batched-tokens 7168 --max-num-seqs 1 \
    --block-size 128 --gpu-memory-utilization 0.25 --kv-cache-memory-bytes 134217728 \
    --no-enable-prefix-caching --enable-prompt-tokens-details --kv-transfer-config "$store" \
    --compilation-config '{"mode":3,"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1]}' \
    >"$RESULTS/qwen3-consumer.log" 2>&1 &
server=$!
wait "$server"
