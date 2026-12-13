#include "aclrtlaunch_aiv_direct_cpu_scatter.h"
#include <atomic>

namespace {
struct ScatterMetadata {
    void* allocation = nullptr;
    void* mapped = nullptr;
    aclrtStream pending_stream = nullptr;
    static constexpr size_t capacity_bytes = 2 * 1024 * 1024;

    ~ScatterMetadata() {
        if (pending_stream) (void)aclrtSynchronizeStreamWithTimeout(pending_stream, 10000);
        if (mapped) (void)mooncakeAivFreeMappedHost(allocation, mapped);
    }
};
thread_local ScatterMetadata scatter_metadata;
}

extern "C" aclError mooncakeAivCopyScatter(
    const uint64_t* sources, const uint64_t* destinations,
    uint32_t vectors_per_message, uint32_t vectors_per_tile,
    uint32_t messages, uint32_t messages_per_launch,
    aclrtStream stream, uint32_t* launches)
{
    if (!sources || !destinations || !stream || !launches || !messages ||
        !vectors_per_message || !vectors_per_tile || !messages_per_launch ||
        vectors_per_message % vectors_per_tile ||
        static_cast<uint64_t>(messages) * 16 > ScatterMetadata::capacity_bytes ||
        static_cast<uint64_t>(messages) * (vectors_per_message / vectors_per_tile) > UINT32_MAX) {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto& metadata = scatter_metadata;
    if (metadata.pending_stream) {
        auto ret = aclrtSynchronizeStreamWithTimeout(metadata.pending_stream, 10000);
        if (ret != ACL_ERROR_NONE) return ret;
        metadata.pending_stream = nullptr;
    }
    if (!metadata.mapped) {
        auto ret = mooncakeAivAllocMappedHost(ScatterMetadata::capacity_bytes,
            ScatterMetadata::capacity_bytes, &metadata.allocation, &metadata.mapped);
        if (ret != ACL_ERROR_NONE) return ret;
    }
    const uintptr_t host_view =
        (reinterpret_cast<uintptr_t>(metadata.allocation) + ScatterMetadata::capacity_bytes - 1) &
        ~(ScatterMetadata::capacity_bytes - 1);
    auto* addresses = reinterpret_cast<uint64_t*>(host_view);
    for (uint32_t i = 0; i < messages; ++i) {
        if (!sources[i] || !destinations[i] || sources[i] % 64 || destinations[i] % 64) {
            return ACL_ERROR_INVALID_PARAM;
        }
        addresses[2 * i] = sources[i];
        addresses[2 * i + 1] = destinations[i];
    }
    std::atomic_thread_fence(std::memory_order_release);
    *launches = 0;
    for (uint32_t first = 0; first < messages; first += messages_per_launch) {
        const uint32_t count = std::min(messages_per_launch, messages - first);
        auto ret = ACLRT_LAUNCH_KERNEL(aiv_direct_cpu_scatter)(
            aivBlockDim(static_cast<uint64_t>(count) * vectors_per_message), stream,
            static_cast<uint8_t*>(metadata.mapped) + first * 16,
            vectors_per_message, vectors_per_tile, count);
        if (ret != ACL_ERROR_NONE) return ret;
        metadata.pending_stream = stream;
        ++*launches;
    }
    return ACL_ERROR_NONE;
}
