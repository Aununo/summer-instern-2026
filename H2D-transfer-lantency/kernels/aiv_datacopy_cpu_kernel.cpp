#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void aiv_datacopy_cpu_read(
    GM_ADDR src,
    GM_ADDR dst,
    uint32_t bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    constexpr uint32_t blockBytes = 32;
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t blocks = bytes / blockBytes;
    const uint32_t blocksPerCore = 1 + (blocks - 1) / blockNum;
    const uint32_t beginBlock = blockIdx * blocksPerCore;
    if (beginBlock >= blocks) {
        return;
    }

    const uint32_t remainingBlocks = blocks - beginBlock;
    const uint32_t blockCount =
        blocksPerCore < remainingBlocks ? blocksPerCore : remainingBlocks;
    const uint32_t offset = beginBlock * blockBytes;
    const uint32_t count = blockCount * blockBytes;

    GlobalTensor<uint8_t> srcGlobal;
    GlobalTensor<uint8_t> dstGlobal;
    srcGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(src) + offset);
    dstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dst) + offset);

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> buffer;
    pipe.InitBuffer(buffer, 1, count);
    LocalTensor<uint8_t> local = buffer.AllocTensor<uint8_t>();

    DataCopy(local, srcGlobal, count);
    const event_t eventId = static_cast<event_t>(
        GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    SetFlag<HardEvent::MTE2_MTE3>(eventId);
    WaitFlag<HardEvent::MTE2_MTE3>(eventId);
    DataCopy(dstGlobal, local, count);
    buffer.FreeTensor(local);
}
