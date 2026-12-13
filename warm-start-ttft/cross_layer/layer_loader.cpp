#include "kernel_operator.h"

using namespace AscendC;
using Line = half __attribute__((ext_vector_type(32)));
static_assert(sizeof(Line) == 64);

extern "C" __global__ __aicore__ void load_kv_layers(GM_ADDR packed, GM_ADDR bases,
                                                     GM_ADDR ids, GM_ADDR progress,
                                                     uint32_t blocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t linesPerPage = 256;
    constexpr uint32_t linesPerTile = 128;
    const uint32_t core = GetBlockIdx();
    auto source = reinterpret_cast<__gm__ Line*>(packed);
    auto tensors = reinterpret_cast<__gm__ uint64_t*>(bases);
    auto pages = reinterpret_cast<__gm__ uint32_t*>(ids);
    GlobalTensor<uint32_t> ready;
    ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(progress) + core * 16);
    for (uint32_t layer = 0; layer < 64; ++layer) {
        for (uint32_t tile = core; tile < blocks * 4; tile += GetBlockNum()) {
            const uint32_t block = tile / 4;
            const uint32_t kv = tile / 2 % 2;
            const uint32_t offset = tile % 2 * linesPerTile;
            auto src = source + ((layer * blocks + block) * 2 + kv) * linesPerPage + offset;
            auto dst = reinterpret_cast<__gm__ Line*>(tensors[layer * 2 + kv])
                + pages[block] * linesPerPage + offset;
            for (uint32_t line = 0; line < linesPerTile; ++line) {
                dst[line] = src[line];
            }
        }
        // Publish only after this core's share of the layer is visible outside its DCache.
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(ready);
        dsb((mem_dsb_t)0);
        ready.SetValue(0, layer + 1);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(ready);
        dsb((mem_dsb_t)0);
    }
}
