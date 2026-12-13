#include "aclrtlaunch_load_kv_layers.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

extern "C" int launch_layers(void* src, void* bases, void* ids, void* ready,
                            uint32_t blocks, uint32_t cores, aclrtStream stream)
{
    if (!src || !bases || !ids || !ready || !blocks || !stream || !cores || cores > 48)
        return -1;
    std::atomic_thread_fence(std::memory_order_release);
    return ACLRT_LAUNCH_KERNEL(load_kv_layers)(cores,stream,src,bases,ids,ready,blocks);
}

extern "C" int wait_layers(uint32_t* ready, uint32_t cores, uint32_t target)
{
    if (!ready || !cores || cores > 48 || !target || target > 64) return -1;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    do {
        uint32_t minimum = 64;
        for (uint32_t i = 0; i < cores; ++i) {
            minimum = std::min(minimum,__atomic_load_n(ready + i*16,__ATOMIC_ACQUIRE));
        }
        if (minimum >= target) return static_cast<int>(minimum);
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < end);
    return -1;
}
