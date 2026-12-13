#include <acl/acl.h>
#include <acl/acl_rt.h>
#include "aclrtlaunch_aiv_datacopy_cpu_read.h"
#include "aclrtlaunch_aiv_direct_cpu_read.h"
#include "aclrtlaunch_aiv_direct_cpu_read_dual.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t kCopyWidth = 64;
constexpr size_t kHostAlignment = 4096;
constexpr uint32_t kAvailableAivCores = 48;

enum class Transport {
    Aiv,
    DataCopy,
    Sdma,
};

struct Options {
    Transport transport = Transport::Aiv;
    int32_t device = 0;
    size_t bytes = 4096;
    size_t ropeBytes = 0;
    size_t stride = 0;
    uint32_t messages = 1;
    uint32_t aivBlocks = 0;
    uint32_t sdmaStreams = 4;
    uint32_t warmup = 20;
    uint32_t iterations = 100;
    uint32_t throughputIterations = 200;
};

void CheckAcl(
    aclError ret,
    const char *expression,
    const char *file,
    int line)
{
    if (ret == ACL_SUCCESS) {
        return;
    }

    std::string message =
        std::string("ACL failed: ") + expression +
        ", ret=" + std::to_string(ret) +
        ", at " + file + ":" + std::to_string(line);
    const char *recent = aclGetRecentErrMsg();
    if (recent != nullptr) {
        message += std::string("\nrecent_error=") + recent;
    }
    throw std::runtime_error(message);
}

#define ACL_CHECK(expr) CheckAcl((expr), #expr, __FILE__, __LINE__)

uint64_t ParseUnsigned(const std::string &text)
{
    if (text.empty()) {
        throw std::runtime_error("empty integer");
    }

    size_t parsed = 0;
    const unsigned long long value = std::stoull(text, &parsed);
    if (parsed != text.size()) {
        throw std::runtime_error("invalid integer: " + text);
    }
    return static_cast<uint64_t>(value);
}

size_t ParseBytes(const std::string &text)
{
    if (text.empty()) {
        throw std::runtime_error("empty byte size");
    }

    size_t parsed = 0;
    const uint64_t value = std::stoull(text, &parsed);
    std::string suffix = text.substr(parsed);
    for (char &ch : suffix) {
        if (ch >= 'a' && ch <= 'z') {
            ch = static_cast<char>(ch - 'a' + 'A');
        }
    }

    uint64_t multiplier = 1;
    if (suffix.empty() || suffix == "B") {
        multiplier = 1;
    } else if (suffix == "K" || suffix == "KB" || suffix == "KIB") {
        multiplier = 1024;
    } else if (suffix == "M" || suffix == "MB" || suffix == "MIB") {
        multiplier = 1024 * 1024;
    } else {
        throw std::runtime_error("unsupported size suffix: " + suffix);
    }

    if (value > std::numeric_limits<size_t>::max() / multiplier) {
        throw std::runtime_error("byte size is too large");
    }
    return static_cast<size_t>(value * multiplier);
}

uint32_t ParseU32(const std::string &text, const char *name)
{
    const uint64_t value = ParseUnsigned(text);
    if (value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string(name) + " is too large");
    }
    return static_cast<uint32_t>(value);
}

void PrintUsage(const char *program)
{
    std::cout
        << "Usage: " << program << " [options]\n"
        << "  --transport aiv|datacopy|sdma  default aiv\n"
        << "  --device N              destination NPU, default 0\n"
        << "  --bytes SIZE            bytes per message, default 4K\n"
        << "  --rope-bytes SIZE       RoPE bytes per message, default 0\n"
        << "  --messages N            messages per batch, default 1\n"
        << "  --stride SIZE           gap between messages, default --bytes\n"
        << "  --aiv-blocks N          AIV blockDim, default auto (up to 48)\n"
        << "  --sdma-streams N        concurrent SDMA streams, default 4\n"
        << "  --warmup N              warmup batches, default 20\n"
        << "  --iters N               completion-latency batches, default 100\n"
        << "  --throughput-iters N    queued batches, default 200\n"
        << "  --help\n\n"
        << "All paths copy the same pinned CPU DRAM bytes into local NPU HBM.\n"
        << "SDMA round-robins payload slices over concurrent streams; "
        << "AIV fuses latent KV and RoPE into one kernel.\n";
}

Options ParseOptions(int argc, char **argv)
{
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto RequireValue = [&](const char *name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(
                    std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (argument == "--transport") {
            const std::string value = RequireValue("--transport");
            if (value == "aiv") {
                options.transport = Transport::Aiv;
            } else if (value == "datacopy") {
                options.transport = Transport::DataCopy;
            } else if (value == "sdma") {
                options.transport = Transport::Sdma;
            } else {
                throw std::runtime_error(
                    "--transport must be aiv, datacopy, or sdma");
            }
        } else if (argument == "--device") {
            const uint64_t value = ParseUnsigned(RequireValue("--device"));
            if (value > static_cast<uint64_t>(
                            std::numeric_limits<int32_t>::max())) {
                throw std::runtime_error("--device is too large");
            }
            options.device = static_cast<int32_t>(value);
        } else if (argument == "--bytes") {
            options.bytes = ParseBytes(RequireValue("--bytes"));
        } else if (argument == "--rope-bytes") {
            options.ropeBytes = ParseBytes(RequireValue("--rope-bytes"));
        } else if (argument == "--messages") {
            options.messages =
                ParseU32(RequireValue("--messages"), "--messages");
        } else if (argument == "--stride") {
            options.stride = ParseBytes(RequireValue("--stride"));
        } else if (argument == "--aiv-blocks") {
            options.aivBlocks =
                ParseU32(RequireValue("--aiv-blocks"), "--aiv-blocks");
        } else if (argument == "--sdma-streams") {
            options.sdmaStreams =
                ParseU32(RequireValue("--sdma-streams"), "--sdma-streams");
        } else if (argument == "--warmup") {
            options.warmup =
                ParseU32(RequireValue("--warmup"), "--warmup");
        } else if (argument == "--iters") {
            options.iterations =
                ParseU32(RequireValue("--iters"), "--iters");
        } else if (argument == "--throughput-iters") {
            options.throughputIterations = ParseU32(
                RequireValue("--throughput-iters"),
                "--throughput-iters");
        } else if (argument == "--help" || argument == "-h") {
            PrintUsage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::runtime_error("unknown argument: " + argument);
        }
    }

    if (options.stride == 0) {
        options.stride = options.bytes;
    }
    if (options.bytes == 0 || options.bytes % kCopyWidth != 0) {
        throw std::runtime_error(
            "--bytes must be a positive multiple of 64");
    }
    if (options.ropeBytes % kCopyWidth != 0) {
        throw std::runtime_error(
            "--rope-bytes must be a multiple of 64");
    }
    if (options.stride < options.bytes ||
        options.stride % kCopyWidth != 0) {
        throw std::runtime_error(
            "--stride must be a multiple of 64 and >= --bytes");
    }
    if (options.messages == 0 || options.sdmaStreams == 0 ||
        options.iterations == 0 ||
        options.throughputIterations == 0) {
        throw std::runtime_error(
            "messages, sdma-streams, iters, and throughput-iters "
            "must be positive");
    }

    const uint64_t vectorsPerMessage = options.bytes / kCopyWidth;
    const uint64_t ropeVectorsPerMessage =
        options.ropeBytes / kCopyWidth;
    const uint64_t strideVectors = options.stride / kCopyWidth;
    if (vectorsPerMessage > std::numeric_limits<uint32_t>::max() ||
        strideVectors > std::numeric_limits<uint32_t>::max() ||
        (vectorsPerMessage + ropeVectorsPerMessage) * options.messages >
            std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("kernel vector count exceeds uint32 range");
    }
    if (options.messages > 1 &&
        options.stride >
            (std::numeric_limits<size_t>::max() - options.bytes) /
                (options.messages - 1)) {
        throw std::runtime_error("allocation span is too large");
    }

    if (options.aivBlocks == 0) {
        const uint64_t totalVectors =
            (vectorsPerMessage + ropeVectorsPerMessage) * options.messages;
        options.aivBlocks = static_cast<uint32_t>(
            std::min<uint64_t>(totalVectors, kAvailableAivCores));
    }
    if (options.aivBlocks > kAvailableAivCores) {
        throw std::runtime_error("--aiv-blocks must not exceed 48");
    }
    if (options.transport == Transport::DataCopy &&
        (options.messages != 1 || options.ropeBytes != 0 ||
         options.bytes > std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(
            "datacopy currently requires one message, no RoPE, and <= 4GiB");
    }
    return options;
}

void FillPattern(uint8_t *data, size_t bytes)
{
    for (size_t i = 0; i < bytes; ++i) {
        data[i] = static_cast<uint8_t>((i * 17 + 31) % 251);
    }
}

double Percentile(const std::vector<double> &sorted, double quantile)
{
    const double position =
        quantile * static_cast<double>(sorted.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = static_cast<size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return sorted[lower] * (1.0 - fraction) +
        sorted[upper] * fraction;
}

const char *TransportName(Transport transport)
{
    if (transport == Transport::Aiv) {
        return "aiv_load_store";
    }
    return transport == Transport::DataCopy ? "aiv_datacopy" : "sdma";
}

}  // namespace

int main(int argc, char **argv)
{
    Options options;
    try {
        options = ParseOptions(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << "Argument error: " << error.what() << "\n\n";
        PrintUsage(argv[0]);
        return EXIT_FAILURE;
    }

    const size_t latentAllocationBytes =
        options.stride * static_cast<size_t>(options.messages - 1) +
        options.bytes;
    const size_t ropeStride = options.ropeBytes;
    const size_t ropeAllocationBytes =
        options.ropeBytes == 0
            ? 0
            : ropeStride * static_cast<size_t>(options.messages - 1) +
                options.ropeBytes;
    const size_t ropeOffset = latentAllocationBytes;
    const size_t allocationBytes =
        latentAllocationBytes + ropeAllocationBytes;
    const size_t transferredBytes =
        (options.bytes + options.ropeBytes) *
        static_cast<size_t>(options.messages);
    const uint32_t vectorsPerMessage =
        static_cast<uint32_t>(options.bytes / kCopyWidth);
    const uint32_t ropeVectorsPerMessage =
        static_cast<uint32_t>(options.ropeBytes / kCopyWidth);
    const uint32_t strideVectors =
        static_cast<uint32_t>(options.stride / kCopyWidth);
    const uint32_t ropeStrideVectors =
        static_cast<uint32_t>(ropeStride / kCopyWidth);
    const uint32_t payloadCount = options.ropeBytes == 0 ? 1 : 2;
    const uint32_t sdmaSubmissions = options.messages * payloadCount;
    const uint32_t streamCount =
        options.transport == Transport::Sdma
            ? std::min(options.sdmaStreams, sdmaSubmissions)
            : 1;

    void *hostAllocation = nullptr;
    void *hostSource = nullptr;
    void *deviceVisibleHostSource = nullptr;
    void *deviceDestination = nullptr;
    std::vector<aclrtStream> streams(streamCount, nullptr);
    std::vector<aclrtEvent> startEvents(streamCount, nullptr);
    std::vector<aclrtEvent> endEvents(streamCount, nullptr);
    bool initialized = false;
    bool deviceActive = false;
    bool hostRegistered = false;

    try {
        ACL_CHECK(aclInit(nullptr));
        initialized = true;

        aclrtRunMode runMode = ACL_DEVICE;
        ACL_CHECK(aclrtGetRunMode(&runMode));
        if (runMode != ACL_HOST) {
            throw std::runtime_error(
                "ACL run mode is not ACL_HOST; source is not CPU DRAM");
        }

        uint32_t deviceCount = 0;
        ACL_CHECK(aclrtGetDeviceCount(&deviceCount));
        if (options.device < 0 ||
            static_cast<uint32_t>(options.device) >= deviceCount) {
            throw std::runtime_error("device is outside the visible range");
        }
        ACL_CHECK(aclrtSetDevice(options.device));
        deviceActive = true;

        aclrtMallocAttribute vaAttribute{};
        vaAttribute.attr = ACL_RT_MEM_ATTR_VA_FLAG;
        vaAttribute.value.vaFlag = 1;
        aclrtMallocConfig hostConfig{};
        hostConfig.attrs = &vaAttribute;
        hostConfig.numAttrs = 1;

        const size_t hostAllocationBytes =
            allocationBytes + kHostAlignment - 1;
        ACL_CHECK(aclrtMallocHostWithCfg(
            &hostAllocation,
            hostAllocationBytes,
            &hostConfig));
        const uintptr_t alignedAddress =
            (reinterpret_cast<uintptr_t>(hostAllocation) +
             kHostAlignment - 1) &
            ~(static_cast<uintptr_t>(kHostAlignment - 1));
        hostSource = reinterpret_cast<void *>(alignedAddress);

        ACL_CHECK(aclrtHostRegister(
            hostSource,
            allocationBytes,
            ACL_HOST_REGISTER_MAPPED,
            &deviceVisibleHostSource));
        hostRegistered = true;
        if (deviceVisibleHostSource != hostSource) {
            throw std::runtime_error(
                "mapped CPU pointer does not preserve the requested VA");
        }

        ACL_CHECK(aclrtMalloc(
            &deviceDestination,
            allocationBytes,
            ACL_MEM_MALLOC_HUGE_FIRST));
        for (aclrtStream &stream : streams) {
            ACL_CHECK(aclrtCreateStream(&stream));
        }

        auto *sourceBytes = static_cast<uint8_t *>(hostSource);
        auto *destinationBytes =
            static_cast<uint8_t *>(deviceDestination);
        FillPattern(sourceBytes, allocationBytes);

        auto SubmitBatch = [&]() {
            if (options.transport == Transport::DataCopy) {
                ACL_CHECK(ACLRT_LAUNCH_KERNEL(aiv_datacopy_cpu_read)(
                    options.aivBlocks,
                    streams[0],
                    deviceVisibleHostSource,
                    deviceDestination,
                    static_cast<uint32_t>(options.bytes)));
                return;
            }
            if (options.transport == Transport::Aiv) {
                if (options.ropeBytes != 0) {
                    ACL_CHECK(ACLRT_LAUNCH_KERNEL(
                        aiv_direct_cpu_read_dual)(
                        options.aivBlocks,
                        streams[0],
                        deviceVisibleHostSource,
                        deviceDestination,
                        vectorsPerMessage,
                        vectorsPerMessage,
                        options.messages,
                        strideVectors,
                        strideVectors,
                        static_cast<uint8_t *>(deviceVisibleHostSource) +
                            ropeOffset,
                        destinationBytes + ropeOffset,
                        ropeVectorsPerMessage,
                        ropeVectorsPerMessage,
                        ropeStrideVectors,
                        ropeStrideVectors));
                    return;
                }
                ACL_CHECK(ACLRT_LAUNCH_KERNEL(aiv_direct_cpu_read)(
                    options.aivBlocks,
                    streams[0],
                    deviceVisibleHostSource,
                    deviceDestination,
                    vectorsPerMessage,
                    options.messages,
                    strideVectors,
                    strideVectors));
                return;
            }

            uint32_t submission = 0;
            for (uint32_t message = 0;
                 message < options.messages;
                 ++message) {
                const size_t latentOffset =
                    static_cast<size_t>(message) * options.stride;
                ACL_CHECK(aclrtMemcpyAsync(
                    destinationBytes + latentOffset,
                    options.bytes,
                    sourceBytes + latentOffset,
                    options.bytes,
                    ACL_MEMCPY_HOST_TO_DEVICE,
                    streams[submission++ % streamCount]));
                if (options.ropeBytes != 0) {
                    const size_t currentRopeOffset =
                        ropeOffset +
                        static_cast<size_t>(message) * ropeStride;
                    ACL_CHECK(aclrtMemcpyAsync(
                        destinationBytes + currentRopeOffset,
                        options.ropeBytes,
                        sourceBytes + currentRopeOffset,
                        options.ropeBytes,
                        ACL_MEMCPY_HOST_TO_DEVICE,
                        streams[submission++ % streamCount]));
                }
            }
        };

        auto SynchronizeBatch = [&]() {
            for (aclrtStream stream : streams) {
                ACL_CHECK(aclrtSynchronizeStream(stream));
            }
        };

        ACL_CHECK(aclrtMemset(
            deviceDestination,
            allocationBytes,
            0,
            allocationBytes));
        SubmitBatch();
        SynchronizeBatch();

        std::vector<uint8_t> actual(allocationBytes, 0);
        ACL_CHECK(aclrtMemcpy(
            actual.data(),
            actual.size(),
            deviceDestination,
            allocationBytes,
            ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < allocationBytes; ++i) {
            const bool inLatent = i < ropeOffset;
            const size_t payloadOffset =
                inLatent ? i : i - ropeOffset;
            const size_t payloadStride =
                inLatent ? options.stride : ropeStride;
            const size_t payloadBytes =
                inLatent ? options.bytes : options.ropeBytes;
            const bool copied =
                payloadStride != 0 &&
                payloadOffset % payloadStride < payloadBytes;
            const uint8_t expected = copied ? sourceBytes[i] : 0;
            if (actual[i] != expected) {
                throw std::runtime_error(
                    "verification failed at byte " + std::to_string(i) +
                    ", expected=" + std::to_string(expected) +
                    ", actual=" + std::to_string(actual[i]));
            }
        }

        for (uint32_t i = 0; i < options.warmup; ++i) {
            SubmitBatch();
            SynchronizeBatch();
        }

        std::vector<double> latencySamples;
        latencySamples.reserve(options.iterations);
        for (uint32_t i = 0; i < options.iterations; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            SubmitBatch();
            SynchronizeBatch();
            const auto end = std::chrono::steady_clock::now();
            latencySamples.push_back(
                std::chrono::duration<double, std::micro>(
                    end - begin).count());
        }

        for (uint32_t i = 0; i < streamCount; ++i) {
            ACL_CHECK(aclrtCreateEvent(&startEvents[i]));
            ACL_CHECK(aclrtCreateEvent(&endEvents[i]));
            ACL_CHECK(aclrtRecordEvent(startEvents[i], streams[i]));
        }
        const auto throughputBegin = std::chrono::steady_clock::now();
        for (uint32_t i = 0;
             i < options.throughputIterations;
             ++i) {
            SubmitBatch();
        }
        for (uint32_t i = 0; i < streamCount; ++i) {
            ACL_CHECK(aclrtRecordEvent(endEvents[i], streams[i]));
        }
        SynchronizeBatch();
        const auto throughputEnd = std::chrono::steady_clock::now();

        uint64_t startTimestampUs = std::numeric_limits<uint64_t>::max();
        uint64_t endTimestampUs = 0;
        for (uint32_t i = 0; i < streamCount; ++i) {
            uint64_t streamStartUs = 0;
            uint64_t streamEndUs = 0;
            ACL_CHECK(aclrtEventGetTimestamp(
                startEvents[i],
                &streamStartUs));
            ACL_CHECK(aclrtEventGetTimestamp(
                endEvents[i],
                &streamEndUs));
            startTimestampUs = std::min(startTimestampUs, streamStartUs);
            endTimestampUs = std::max(endTimestampUs, streamEndUs);
        }
        if (endTimestampUs < startTimestampUs) {
            throw std::runtime_error("device timestamp moved backwards");
        }

        std::sort(latencySamples.begin(), latencySamples.end());
        const double averageLatencyUs =
            std::accumulate(
                latencySamples.begin(),
                latencySamples.end(),
                0.0) /
            static_cast<double>(latencySamples.size());
        const double averageDeviceBatchUs =
            static_cast<double>(endTimestampUs - startTimestampUs) /
            options.throughputIterations;
        const double wallThroughputUs =
            std::chrono::duration<double, std::micro>(
                throughputEnd - throughputBegin).count();
        const double deviceBandwidthGBps =
            averageDeviceBatchUs > 0.0
                ? transferredBytes /
                    (averageDeviceBatchUs * 1.0e-6) / 1.0e9
                : 0.0;
        const double completionBandwidthGBps =
            wallThroughputUs > 0.0
                ? static_cast<double>(transferredBytes) *
                    options.throughputIterations /
                    (wallThroughputUs * 1.0e-6) / 1.0e9
                : 0.0;

        std::cout
            << std::fixed << std::setprecision(6)
            << "verification=PASS\n"
            << "transport=" << TransportName(options.transport) << "\n"
            << "direction=cpu_dram_to_local_npu_hbm\n"
            << "source_memory=aclrtMallocHostWithCfg+aclrtHostRegister\n"
            << "host_device_va_equal=true\n"
            << "aiv_copy_width_bytes="
            << (options.transport == Transport::DataCopy ? 32 : 64)
            << "\n"
            << "device=" << options.device << "\n"
            << "latent_bytes_per_message=" << options.bytes << "\n"
            << "rope_bytes_per_message=" << options.ropeBytes << "\n"
            << "message_bytes="
            << options.bytes + options.ropeBytes << "\n"
            << "message_count=" << options.messages << "\n"
            << "message_stride_bytes=" << options.stride << "\n"
            << "rope_stride_bytes=" << ropeStride << "\n"
            << "transferred_bytes_per_batch=" << transferredBytes << "\n"
            << "submissions_per_batch="
            << (options.transport != Transport::Sdma
                    ? 1
                    : sdmaSubmissions)
            << "\n"
            << "stream_count=" << streamCount << "\n"
            << "configured_sdma_streams=" << options.sdmaStreams << "\n"
            << "sdma_stream_policy="
            << (options.transport == Transport::Sdma
                    ? "round_robin_payload_slices"
                    : "not_applicable")
            << "\n"
            << "aiv_blocks="
            << (options.transport != Transport::Sdma
                    ? options.aivBlocks
                    : 0)
            << "\n"
            << "warmup=" << options.warmup << "\n"
            << "latency_iterations=" << options.iterations << "\n"
            << "throughput_iterations="
            << options.throughputIterations << "\n"
            << "average_completion_latency_us="
            << averageLatencyUs << "\n"
            << "median_completion_latency_us="
            << Percentile(latencySamples, 0.50) << "\n"
            << "p90_completion_latency_us="
            << Percentile(latencySamples, 0.90) << "\n"
            << "p95_completion_latency_us="
            << Percentile(latencySamples, 0.95) << "\n"
            << "p99_completion_latency_us="
            << Percentile(latencySamples, 0.99) << "\n"
            << "average_device_batch_us="
            << averageDeviceBatchUs << "\n"
            << "device_time_scope=multi_stream_envelope\n"
            << "device_bandwidth_GBps="
            << deviceBandwidthGBps << "\n"
            << "completion_bandwidth_GBps="
            << completionBandwidthGBps << "\n";

        for (uint32_t i = 0; i < streamCount; ++i) {
            ACL_CHECK(aclrtDestroyEvent(endEvents[i]));
            endEvents[i] = nullptr;
            ACL_CHECK(aclrtDestroyEvent(startEvents[i]));
            startEvents[i] = nullptr;
            ACL_CHECK(aclrtDestroyStream(streams[i]));
            streams[i] = nullptr;
        }
        ACL_CHECK(aclrtFree(deviceDestination));
        deviceDestination = nullptr;
        ACL_CHECK(aclrtHostUnregister(hostSource));
        hostRegistered = false;
        ACL_CHECK(aclrtFreeHost(hostAllocation));
        hostAllocation = nullptr;
        ACL_CHECK(aclrtResetDevice(options.device));
        deviceActive = false;
        ACL_CHECK(aclFinalize());
        initialized = false;
        return EXIT_SUCCESS;
    } catch (const std::exception &error) {
        std::cerr << "verification=FAIL\n"
                  << "transport=" << TransportName(options.transport) << "\n"
                  << "ERROR: " << error.what() << "\n";

        for (uint32_t i = 0; i < streamCount; ++i) {
            if (streams[i] != nullptr) {
                aclrtSynchronizeStream(streams[i]);
            }
            if (endEvents[i] != nullptr) {
                aclrtDestroyEvent(endEvents[i]);
            }
            if (startEvents[i] != nullptr) {
                aclrtDestroyEvent(startEvents[i]);
            }
            if (streams[i] != nullptr) {
                aclrtDestroyStream(streams[i]);
            }
        }
        if (deviceDestination != nullptr) {
            aclrtFree(deviceDestination);
        }
        if (hostRegistered) {
            aclrtHostUnregister(hostSource);
        }
        if (hostAllocation != nullptr) {
            aclrtFreeHost(hostAllocation);
        }
        if (deviceActive) {
            aclrtResetDevice(options.device);
        }
        if (initialized) {
            aclFinalize();
        }
        return EXIT_FAILURE;
    }
}
