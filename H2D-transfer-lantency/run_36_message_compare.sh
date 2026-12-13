#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$(mktemp -d /tmp/message36_bench.XXXXXX)"
trap 'rm -rf -- "${build_dir}"' EXIT

cmake \
    -S "${script_dir}" \
    -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}" \
    -DSOC_VERSION="${SOC_VERSION:-Ascend910_9382}" >&2
cmake --build "${build_dir}" --target cpu_memory_bench -j1 >&2

export LD_LIBRARY_PATH="${build_dir}/lib:${LD_LIBRARY_PATH:-}"
bench="${build_dir}/cpu_memory_bench"
kernel_library="${build_dir}/lib/libaiv_direct_cpu_kernel.so"
message_count=36
read -r -a message_sizes <<< \
    "${MESSAGE_SIZES:-64 128 256 512 1K 2K 4K 6K 8K 10K 12K 14K 16K 18K 20K 22K 24K 26K 28K 30K 32K 36K 40K 48K 56K 64K 80K 96K 128K 192K 256K 384K 512K 768K 1M 2M 4M}"
read -r -a aiv_blocks <<< \
    "${AIV_BLOCK_DIMS:-18 24 32 36 40 44 48}"

run_case()
{
    local transport=$1
    local message_size=$2
    local block_dim=$3

    env LD_PRELOAD="${kernel_library}" \
        "${bench}" \
        --transport "${transport}" \
        --device "${DEVICE:-0}" \
        --bytes "${message_size}" \
        --rope-bytes 0 \
        --messages "${message_count}" \
        --aiv-blocks "${block_dim}" \
        --sdma-streams 4 \
        --warmup "${WARMUP:-3}" \
        --iters "${ITERS:-10}" \
        --throughput-iters 1
}

field()
{
    awk -F= -v key="$2" '$1 == key { print $2 }' <<< "$1"
}

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    message_bytes messages total_bytes \
    sdma_streams sdma_submissions sdma_median_us sdma_p95_us sdma_cpu_to_npu_GBps \
    aiv_block_dim aiv_submissions aiv_median_us aiv_p95_us aiv_cpu_to_npu_GBps \
    aiv_speedup

case_index=0
for message_size in "${message_sizes[@]}"; do
    ((case_index += 1))
    printf '[%d/%d] message_size=%s sdma\n' \
        "${case_index}" "${#message_sizes[@]}" "${message_size}" >&2
    sdma_output="$(run_case sdma "${message_size}" 1)"
    sdma_median="$(field "${sdma_output}" median_completion_latency_us)"
    best_output=
    best_median=
    best_block=

    for block_dim in "${aiv_blocks[@]}"; do
        printf '[%d/%d] message_size=%s aiv_block_dim=%s\n' \
            "${case_index}" "${#message_sizes[@]}" \
            "${message_size}" "${block_dim}" >&2
        output="$(run_case aiv "${message_size}" "${block_dim}")"
        median="$(field "${output}" median_completion_latency_us)"
        if [[ -z "${best_median}" ]] || \
            awk -v candidate="${median}" -v best="${best_median}" \
                'BEGIN { exit !(candidate < best) }'; then
            best_output="${output}"
            best_median="${median}"
            best_block="${block_dim}"
        fi
    done

    message_bytes="$(field "${sdma_output}" message_bytes)"
    total_bytes="$(field "${sdma_output}" transferred_bytes_per_batch)"
    sdma_gbps="$(awk -v bytes="${total_bytes}" -v us="${sdma_median}" \
        'BEGIN { printf "%.6f", bytes / us / 1000.0 }')"
    aiv_gbps="$(awk -v bytes="${total_bytes}" -v us="${best_median}" \
        'BEGIN { printf "%.6f", bytes / us / 1000.0 }')"
    speedup="$(awk -v sdma="${sdma_median}" -v aiv="${best_median}" \
        'BEGIN { printf "%.6f", sdma / aiv }')"

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${message_bytes}" "${message_count}" "${total_bytes}" \
        "$(field "${sdma_output}" stream_count)" \
        "$(field "${sdma_output}" submissions_per_batch)" \
        "${sdma_median}" \
        "$(field "${sdma_output}" p95_completion_latency_us)" \
        "${sdma_gbps}" "${best_block}" \
        "$(field "${best_output}" submissions_per_batch)" \
        "${best_median}" \
        "$(field "${best_output}" p95_completion_latency_us)" \
        "${aiv_gbps}" "${speedup}"
done
