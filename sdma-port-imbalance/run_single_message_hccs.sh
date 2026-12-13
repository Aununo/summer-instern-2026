#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
src="${SRC:-0}"
dst="${DST:-2}"
src_card="${SRC_SMI_CARD:-0}"
src_chip="${SRC_SMI_CHIP:-0}"
streams="${STREAMS:-4}"
trials="${TRIALS:-20}"
profile_ms="${HCCS_PROFILE_MS:-5}"
delay_us="${HCCS_DELAY_US:-3500}"
memory="${MEMORY:-huge1g}"
read -r -a sizes <<< "${MESSAGE_SIZES:-256}"

size_bytes()
{
    local text="$1" number multiplier=1
    case "${text}" in
        *[Kk]) number="${text%?}"; multiplier=1024 ;;
        *[Mm]) number="${text%?}"; multiplier=$((1024 * 1024)) ;;
        *) number="${text}" ;;
    esac
    [[ "${number}" =~ ^[0-9]+$ && "${number}" != 0 ]] || return 2
    echo $((10#${number} * multiplier))
}

field()
{
    awk -F= -v key="$2" '$1 == key { print $2 }' <<< "$1"
}

if [[ "${SELF_TEST:-0}" == 1 ]]; then
    [[ "$(size_bytes 256K)" == 262144 ]]
    echo "self-test: PASS"
    exit 0
fi

build_dir="$(mktemp -d /tmp/single_message_hccs.XXXXXX)"
trap 'rm -rf -- "${build_dir}"' EXIT
cmake \
    -S "${script_dir}" \
    -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}" \
    -DSOC_VERSION="${SOC_VERSION:-Ascend910_9382}" >&2
cmake --build "${build_dir}" --target dma_probe -j2 >&2

printf 'logical_message_bytes\tbytes_per_stream\tstreams\ttrial\tprofile_ms\tcopy_seconds\tcontrols_clean\tcontrols_match\tpayload_captured\tcopy_fits_window\tclean_candidate\tmatched_candidate\tport1_tx_bytes\tport2_tx_bytes\tport3_tx_bytes\tport4_tx_bytes\tport5_tx_bytes\tport6_tx_bytes\tport7_tx_bytes\n'

for size in "${sizes[@]}"; do
    total="$(size_bytes "${size}")" || {
        echo "invalid logical message size: ${size}" >&2
        exit 2
    }
    ((total % streams == 0)) || {
        echo "logical message size must be divisible by STREAMS: ${size}" >&2
        exit 2
    }
    per_stream=$((total / streams))
    ((per_stream % 64 == 0)) || {
        echo "each stream shard must be a multiple of 64 bytes: ${size}" >&2
        exit 2
    }

    for ((trial = 1; trial <= trials; ++trial)); do
        echo "logical_message=${total} trial=${trial}/${trials}" >&2
        output="$("${build_dir}/dma_probe" \
            --src "${src}" --dst "${dst}" \
            --bytes "${per_stream}" --streams "${streams}" \
            --throughput-iters 1 --kind d2d --initiator dst \
            --direction uni --memory "${memory}" --throughput-only \
            --hccs-profile --hccs-card "${src_card}" \
            --hccs-chip "${src_chip}" --hccs-time-ms "${profile_ms}" \
            --hccs-delay-us "${delay_us}")"

        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
            "${total}" "${per_stream}" "${streams}" "${trial}" \
            "${profile_ms}" "$(field "${output}" throughput_seconds)" \
            "$(field "${output}" hccs_controls_clean)" \
            "$(field "${output}" hccs_controls_match)" \
            "$(field "${output}" hccs_payload_captured)" \
            "$(field "${output}" hccs_copy_fits_window)" \
            "$(field "${output}" hccs_clean_control_candidate)" \
            "$(field "${output}" hccs_matched_control_candidate)"
        for port in {1..7}; do
            printf '\t%s' "$(field "${output}" "hccs_port${port}_message_tx_bytes")"
        done
        printf '\n'
    done
done
