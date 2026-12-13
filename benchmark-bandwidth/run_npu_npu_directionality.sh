#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$(mktemp -d /tmp/npu_npu_directionality.XXXXXX)"
trap 'rm -rf -- "${build_dir}"' EXIT

cmake \
    -S "${script_dir}" \
    -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}" \
    -DSOC_VERSION="${SOC_VERSION:-Ascend910_9382}" >&2
cmake --build "${build_dir}" --target dma_probe -j2 >&2

src="${SRC:-0}"
dst="${DST:-2}"
bytes="${BYTES:-64M}"
streams="${STREAMS:-4}"
warmup="${WARMUP:-3}"
iters="${ITERS:-10}"
memory="${MEMORY:-huge1g}"
bidi_submit="${BIDI_SUBMIT:-parallel}"
read -r -a operations <<< "${OPERATIONS:-read write}"
read -r -a directions <<< "${DIRECTIONS:-uni bidi}"

field()
{
    awk -F= -v key="$2" '$1 == key { print $2 }' <<< "$1"
}

printf 'operation\tdirection\tbidi_submission\tsrc\tdst\tstreams_per_direction\tbytes_per_stream\tmemory_policy\taggregate_GBps\n'

for operation in "${operations[@]}"; do
    if [[ "${operation}" == read ]]; then
        initiator=dst
    elif [[ "${operation}" == write ]]; then
        initiator=src
    else
        echo "OPERATIONS must contain only read or write" >&2
        exit 2
    fi
    for direction in "${directions[@]}"; do
        echo "${operation} ${direction}: src=${src} dst=${dst}" >&2
        output="$(
            "${build_dir}/dma_probe" \
                --src "${src}" \
                --dst "${dst}" \
                --bytes "${bytes}" \
                --streams "${streams}" \
                --warmup "${warmup}" \
                --iters 3 \
                --throughput-iters "${iters}" \
                --kind d2d \
                --initiator "${initiator}" \
                --direction "${direction}" \
                --bidi-submit "${bidi_submit}" \
                --memory "${memory}"
        )"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "${operation}" "${direction}" \
            "$([[ "${direction}" == bidi ]] && echo "${bidi_submit}" || echo not_applicable)" \
            "${src}" "${dst}" \
            "${streams}" "${bytes}" "${memory}" \
            "$(field "${output}" aggregate_bandwidth_GBps)"
    done
done
