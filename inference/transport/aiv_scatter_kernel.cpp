#include "kernel_operator.h"

using namespace AscendC;
typedef half fp16x32_t __attribute__((ext_vector_type(32)));
static_assert(sizeof(fp16x32_t) == 64, "copy width must be 64 bytes");

extern "C" __global__ __aicore__ void aiv_direct_cpu_scatter(
    GM_ADDR descriptors, uint32_t vectorsPerMessage,
    uint32_t vectorsPerTile, uint32_t messageCount)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (!vectorsPerMessage || !vectorsPerTile ||
        vectorsPerMessage % vectorsPerTile || !messageCount) {
        return;
    }
    const uint32_t tilesPerMessage = vectorsPerMessage / vectorsPerTile;
    const uint32_t tileCount = messageCount * tilesPerMessage;
    __gm__ uint64_t* addresses = reinterpret_cast<__gm__ uint64_t*>(descriptors);
    for (uint64_t tile = GetBlockIdx(); tile < tileCount; tile += GetBlockNum()) {
        const uint32_t message = static_cast<uint32_t>(tile / tilesPerMessage);
        const uint32_t offset = static_cast<uint32_t>(tile % tilesPerMessage) * vectorsPerTile;
        __gm__ fp16x32_t* source =
            reinterpret_cast<__gm__ fp16x32_t*>(addresses[2 * message]) + offset;
        __gm__ fp16x32_t* destination =
            reinterpret_cast<__gm__ fp16x32_t*>(addresses[2 * message + 1]) + offset;
        // Address division and descriptor loads occur once per tile, not per cache line.
        for (uint32_t vector = 0; vector < vectorsPerTile; ++vector) {
            destination[vector] = source[vector];
        }
    }
}
