#include "kernel_operator.h"

using namespace AscendC;

// One scalar GM load/store moves exactly one 64-byte cache line.
typedef half fp16x32_t __attribute__((ext_vector_type(32)));
static_assert(sizeof(fp16x32_t) == 64, "copy width must be 64 bytes");

extern "C" __global__ __aicore__ void aiv_direct_cpu_read(
    GM_ADDR src,
    GM_ADDR dst,
    uint32_t vectorsPerMessage,
    uint32_t messageCount,
    uint32_t srcStrideVectors,
    uint32_t dstStrideVectors)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (vectorsPerMessage == 0 || messageCount == 0) {
        return;
    }

    __gm__ fp16x32_t *srcVectors =
        reinterpret_cast<__gm__ fp16x32_t *>(src);
    __gm__ fp16x32_t *dstVectors =
        reinterpret_cast<__gm__ fp16x32_t *>(dst);

    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t totalVectors = vectorsPerMessage * messageCount;
    const uint32_t vectorsPerBlock =
        1 + (totalVectors - 1) / blockNum;
    const uint32_t begin = blockIdx * vectorsPerBlock;
    uint32_t end = begin + vectorsPerBlock;
    if (end > totalVectors) {
        end = totalVectors;
    }

    for (uint32_t logical = begin; logical < end; ++logical) {
        const uint32_t message = logical / vectorsPerMessage;
        const uint32_t inMessage = logical % vectorsPerMessage;
        const uint64_t srcPhysical =
            static_cast<uint64_t>(message) * srcStrideVectors + inMessage;
        const uint64_t dstPhysical =
            static_cast<uint64_t>(message) * dstStrideVectors + inMessage;

        fp16x32_t value = srcVectors[srcPhysical];
        dstVectors[dstPhysical] = value;
    }
}
