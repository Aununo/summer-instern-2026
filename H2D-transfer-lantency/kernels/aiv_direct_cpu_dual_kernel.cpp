#include "kernel_operator.h"

using namespace AscendC;

typedef half fp16x32_t __attribute__((ext_vector_type(32)));
static_assert(sizeof(fp16x32_t) == 64, "copy width must be 64 bytes");

// Fuse two regular slice groups into one AIV launch.
extern "C" __global__ __aicore__ void aiv_direct_cpu_read_dual(
    GM_ADDR src0,
    GM_ADDR dst0,
    uint32_t vectorsPerMessage0,
    uint32_t vectorsPerSubmessage0,
    uint32_t messageCount,
    uint32_t srcStrideVectors0,
    uint32_t dstStrideVectors0,
    GM_ADDR src1,
    GM_ADDR dst1,
    uint32_t vectorsPerMessage1,
    uint32_t vectorsPerSubmessage1,
    uint32_t srcStrideVectors1,
    uint32_t dstStrideVectors1)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if (vectorsPerMessage0 == 0 || vectorsPerMessage1 == 0 ||
        vectorsPerSubmessage0 == 0 || vectorsPerSubmessage1 == 0 ||
        vectorsPerMessage0 % vectorsPerSubmessage0 != 0 ||
        vectorsPerMessage1 % vectorsPerSubmessage1 != 0 ||
        messageCount == 0) {
        return;
    }

    __gm__ fp16x32_t *srcVectors0 =
        reinterpret_cast<__gm__ fp16x32_t *>(src0);
    __gm__ fp16x32_t *dstVectors0 =
        reinterpret_cast<__gm__ fp16x32_t *>(dst0);
    __gm__ fp16x32_t *srcVectors1 =
        reinterpret_cast<__gm__ fp16x32_t *>(src1);
    __gm__ fp16x32_t *dstVectors1 =
        reinterpret_cast<__gm__ fp16x32_t *>(dst1);

    const uint32_t firstTotal = vectorsPerMessage0 * messageCount;
    const uint32_t totalVectors =
        firstTotal + vectorsPerMessage1 * messageCount;
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t vectorsPerBlock =
        1 + (totalVectors - 1) / blockNum;
    const uint32_t begin = blockIdx * vectorsPerBlock;
    uint32_t end = begin + vectorsPerBlock;
    if (end > totalVectors) {
        end = totalVectors;
    }

    for (uint32_t logical = begin; logical < end; ++logical) {
        if (logical < firstTotal) {
            const uint32_t submessage = logical / vectorsPerSubmessage0;
            const uint32_t parts =
                vectorsPerMessage0 / vectorsPerSubmessage0;
            const uint32_t message = submessage / parts;
            const uint32_t inMessage =
                (submessage % parts) * vectorsPerSubmessage0 +
                logical % vectorsPerSubmessage0;
            const uint64_t srcPhysical =
                static_cast<uint64_t>(message) * srcStrideVectors0 +
                inMessage;
            const uint64_t dstPhysical =
                static_cast<uint64_t>(message) * dstStrideVectors0 +
                inMessage;
            dstVectors0[dstPhysical] = srcVectors0[srcPhysical];
        } else {
            const uint32_t secondLogical = logical - firstTotal;
            const uint32_t submessage =
                secondLogical / vectorsPerSubmessage1;
            const uint32_t parts =
                vectorsPerMessage1 / vectorsPerSubmessage1;
            const uint32_t message = submessage / parts;
            const uint32_t inMessage =
                (submessage % parts) * vectorsPerSubmessage1 +
                secondLogical % vectorsPerSubmessage1;
            const uint64_t srcPhysical =
                static_cast<uint64_t>(message) * srcStrideVectors1 +
                inMessage;
            const uint64_t dstPhysical =
                static_cast<uint64_t>(message) * dstStrideVectors1 +
                inMessage;
            dstVectors1[dstPhysical] = srcVectors1[srcPhysical];
        }
    }
}
