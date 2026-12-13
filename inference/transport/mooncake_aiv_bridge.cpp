#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_aiv_direct_cpu_read.h"
#include "aclrtlaunch_aiv_direct_cpu_read_dual.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {

uint32_t aivBlockDim(uint64_t totalVectors)
{
    const uint32_t cap = [] {
        const char *value = std::getenv("MC_ASCEND_AIV_BLOCK_DIM");
        if (value == nullptr || *value == '\0') {
            return 48U;
        }
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        return end != value && *end == '\0' && parsed >= 1 && parsed <= 48
            ? static_cast<uint32_t>(parsed)
            : 48U;
    }();
    return static_cast<uint32_t>(std::min<uint64_t>(totalVectors, cap));
}

}  // namespace

extern "C" const char *mooncakeAivBridgeVersion()
{
    return "AIV_SCATTER_LIST_V13";
}

extern "C" aclError mooncakeAivAllocMappedHost(
    size_t bytes,
    size_t alignment,
    void **allocation,
    void **mapped)
{
    if (bytes == 0 || alignment == 0 ||
        (alignment & (alignment - 1)) != 0 || allocation == nullptr ||
        mapped == nullptr || bytes > SIZE_MAX - alignment + 1) {
        return ACL_ERROR_INVALID_PARAM;
    }

    aclrtMallocAttribute vaAttribute{};
    vaAttribute.attr = ACL_RT_MEM_ATTR_VA_FLAG;
    vaAttribute.value.vaFlag = 1;
    aclrtMallocConfig hostConfig{};
    hostConfig.attrs = &vaAttribute;
    hostConfig.numAttrs = 1;

    *allocation = nullptr;
    *mapped = nullptr;
    aclError ret = aclrtMallocHostWithCfg(
        allocation, bytes + alignment - 1, &hostConfig);
    if (ret != ACL_ERROR_NONE) {
        return ret;
    }

    const uintptr_t alignedAddress =
        (reinterpret_cast<uintptr_t>(*allocation) + alignment - 1) &
        ~(static_cast<uintptr_t>(alignment - 1));
    void *host = reinterpret_cast<void *>(alignedAddress);
    ret = aclrtHostRegister(host, bytes, ACL_HOST_REGISTER_MAPPED, mapped);
    if (ret != ACL_ERROR_NONE || *mapped != host) {
        if (ret == ACL_ERROR_NONE) {
            (void)aclrtHostUnregister(host);
            ret = ACL_ERROR_INVALID_PARAM;
        }
        (void)aclrtFreeHost(*allocation);
        *allocation = nullptr;
        *mapped = nullptr;
        return ret;
    }
    return ACL_ERROR_NONE;
}

extern "C" aclError mooncakeAivFreeMappedHost(
    void *allocation,
    void *mapped)
{
    if (allocation == nullptr || mapped == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const aclError unregisterRet = aclrtHostUnregister(mapped);
    const aclError freeRet = aclrtFreeHost(allocation);
    return unregisterRet != ACL_ERROR_NONE ? unregisterRet : freeRet;
}

extern "C" aclError mooncakeAivCopyRegular(
    void *src,
    void *dst,
    uint32_t vectorsPerMessage,
    uint32_t messageCount,
    uint32_t srcStrideVectors,
    uint32_t dstStrideVectors,
    aclrtStream stream)
{
    if (src == nullptr || dst == nullptr || vectorsPerMessage == 0 ||
        messageCount == 0 || srcStrideVectors < vectorsPerMessage ||
        dstStrideVectors < vectorsPerMessage || stream == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    const uint64_t totalVectors =
        static_cast<uint64_t>(vectorsPerMessage) * messageCount;
    const uint32_t blockDim = aivBlockDim(totalVectors);
    return ACLRT_LAUNCH_KERNEL(aiv_direct_cpu_read)(
        blockDim,
        stream,
        src,
        dst,
        vectorsPerMessage,
        messageCount,
        srcStrideVectors,
        dstStrideVectors);
}

extern "C" aclError mooncakeAivCopyDualRegular(
    void *src0,
    void *dst0,
    uint32_t vectorsPerMessage0,
    uint32_t vectorsPerSubmessage0,
    uint32_t messageCount,
    uint32_t srcStrideVectors0,
    uint32_t dstStrideVectors0,
    void *src1,
    void *dst1,
    uint32_t vectorsPerMessage1,
    uint32_t vectorsPerSubmessage1,
    uint32_t srcStrideVectors1,
    uint32_t dstStrideVectors1,
    aclrtStream stream)
{
    if (src0 == nullptr || dst0 == nullptr || src1 == nullptr ||
        dst1 == nullptr || vectorsPerMessage0 == 0 ||
        vectorsPerMessage1 == 0 || vectorsPerSubmessage0 == 0 ||
        vectorsPerSubmessage1 == 0 ||
        vectorsPerMessage0 % vectorsPerSubmessage0 != 0 ||
        vectorsPerMessage1 % vectorsPerSubmessage1 != 0 ||
        messageCount == 0 ||
        srcStrideVectors0 < vectorsPerMessage0 ||
        dstStrideVectors0 < vectorsPerMessage0 ||
        srcStrideVectors1 < vectorsPerMessage1 ||
        dstStrideVectors1 < vectorsPerMessage1 || stream == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    const uint64_t totalVectors =
        static_cast<uint64_t>(vectorsPerMessage0 + vectorsPerMessage1) *
        messageCount;
    if (totalVectors > UINT32_MAX) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const uint32_t blockDim = aivBlockDim(totalVectors);
    return ACLRT_LAUNCH_KERNEL(aiv_direct_cpu_read_dual)(
        blockDim,
        stream,
        src0,
        dst0,
        vectorsPerMessage0,
        vectorsPerSubmessage0,
        messageCount,
        srcStrideVectors0,
        dstStrideVectors0,
        src1,
        dst1,
        vectorsPerMessage1,
        vectorsPerSubmessage1,
        srcStrideVectors1,
        dstStrideVectors1);
}

extern "C" uint32_t mooncakeAivGetBlockDim(uint64_t vectors)
{
    return aivBlockDim(vectors);
}

#include "scatter_bridge.h"
