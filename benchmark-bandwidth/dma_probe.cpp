#include <acl/acl.h>
#include <acl/acl_rt.h>
#ifdef HAVE_DCMI
#include <dcmi_interface_api.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Options {
    int src_device = 0;
    int dst_device = 1;
    size_t bytes = 4096;
    int streams = 1;
    int warmup = 100;
    int iterations = 50;
    int throughput_iterations = 500;
    bool bidirectional = false;
    bool throughput_only = false;
    bool counter_handshake = false;
    bool parallel_bidirectional = true;
    bool hccs_profile = false;
    int hccs_card = 0;
    int hccs_chip = 0;
    int hccs_profile_ms = 20;
    int hccs_arm_delay_us = 5000;

    // 官方跨 Device 示例通常仍使用 DEVICE_TO_DEVICE。
    // 若运行时要求显式类型，可传 --kind inter。
    aclrtMemcpyKind copy_kind = ACL_MEMCPY_DEVICE_TO_DEVICE;
    std::string copy_kind_name = "device_to_device";

    // Stream 属于哪个 Device，就由哪个 Device 的执行队列发起复制。
    // CANN 官方跨 Device 示例把目标 Device 设为当前 Device。
    bool source_initiates = false;

    aclrtMemMallocPolicy memory_policy =
        ACL_MEM_MALLOC_HUGE_FIRST_P2P;
    std::string memory_policy_name = "p2p_huge_first";
};

[[noreturn]] void Fail(const std::string &message)
{
    throw std::runtime_error(message);
}

void CheckAcl(aclError ret, const char *expr, const char *file, int line)
{
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            std::string("ACL call failed: ") + expr +
            ", ret=" + std::to_string(ret) +
            ", at " + file + ":" + std::to_string(line));
    }
}

#define ACL_CHECK(expr) CheckAcl((expr), #expr, __FILE__, __LINE__)

size_t ParseSize(const std::string &text)
{
    if (text.empty()) {
        Fail("empty size");
    }

    size_t multiplier = 1;
    std::string number = text;

    const char suffix = text.back();
    if (suffix == 'K' || suffix == 'k') {
        multiplier = 1024ULL;
        number.pop_back();
    } else if (suffix == 'M' || suffix == 'm') {
        multiplier = 1024ULL * 1024ULL;
        number.pop_back();
    } else if (suffix == 'G' || suffix == 'g') {
        multiplier = 1024ULL * 1024ULL * 1024ULL;
        number.pop_back();
    }

    const unsigned long long value = std::stoull(number);
    if (value == 0 || value > SIZE_MAX / multiplier) {
        Fail("invalid size: " + text);
    }

    return static_cast<size_t>(value * multiplier);
}

int ParsePositiveInt(const std::string &text, const char *name)
{
    const int value = std::stoi(text);
    if (value <= 0) {
        Fail(std::string(name) + " must be positive");
    }
    return value;
}

void PrintUsage(const char *program)
{
    std::cout
        << "Usage: " << program << " [options]\n"
        << "  --src ID           source Device ID, default 0\n"
        << "  --dst ID           destination Device ID, default 1\n"
        << "  --bytes SIZE       bytes per stream, default 4096\n"
        << "  --streams N        concurrent streams, default 1\n"
        << "  --warmup N         warmup copies, default 100\n"
        << "  --iters N          latency batches, default 50\n"
        << "  --throughput-iters N  throughput batches, default 500\n"
        << "  --kind d2d|inter   memcpy kind, default d2d\n"
        << "  --initiator src|dst  Device owning the streams, default dst\n"
        << "  --direction uni|bidi  one-way or simultaneous two-way copies, default uni\n"
        << "  --bidi-submit serial|parallel  bidirectional host submission, default parallel\n"
        << "  --throughput-only   skip Host verification, warmup, and latency phases\n"
        << "  --counter-handshake  wait for GO before copies and EXIT after completion\n"
        << "  --hccs-profile     directly profile one batch with DCMI HCCS counters\n"
        << "  --hccs-card ID     source SMI card ID, default 0\n"
        << "  --hccs-chip ID     source SMI chip ID, default 0\n"
        << "  --hccs-time-ms N   HCCS profiling window, default 20 ms\n"
        << "  --hccs-delay-us N  delay copy after arming HCCS window, default 5000 us\n"
        << "  --memory huge-first|huge-only|huge1g, default huge-first\n"
        << "  --help\n";
}

Options ParseArgs(int argc, char **argv)
{
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto RequireValue = [&](const char *name) -> std::string {
            if (i + 1 >= argc) {
                Fail(std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--src") {
            options.src_device = std::stoi(RequireValue("--src"));
        } else if (arg == "--dst") {
            options.dst_device = std::stoi(RequireValue("--dst"));
        } else if (arg == "--bytes") {
            options.bytes = ParseSize(RequireValue("--bytes"));
        } else if (arg == "--streams") {
            options.streams =
                ParsePositiveInt(RequireValue("--streams"), "streams");
        } else if (arg == "--warmup") {
            options.warmup =
                ParsePositiveInt(RequireValue("--warmup"), "warmup");
        } else if (arg == "--iters") {
            options.iterations =
                ParsePositiveInt(RequireValue("--iters"), "iters");
        } else if (arg == "--throughput-iters") {
            options.throughput_iterations =
                ParsePositiveInt(
                    RequireValue("--throughput-iters"),
                    "throughput-iters");
        } else if (arg == "--kind") {
            const std::string kind = RequireValue("--kind");
            if (kind == "d2d") {
                options.copy_kind = ACL_MEMCPY_DEVICE_TO_DEVICE;
                options.copy_kind_name = "device_to_device";
            } else if (kind == "inter") {
                options.copy_kind = ACL_MEMCPY_INTER_DEVICE_TO_DEVICE;
                options.copy_kind_name = "inter_device_to_device";
            } else {
                Fail("--kind must be d2d or inter");
            }
        } else if (arg == "--initiator") {
            const std::string initiator = RequireValue("--initiator");
            if (initiator == "src") {
                options.source_initiates = true;
            } else if (initiator == "dst") {
                options.source_initiates = false;
            } else {
                Fail("--initiator must be src or dst");
            }
        } else if (arg == "--direction") {
            const std::string direction = RequireValue("--direction");
            if (direction == "uni") {
                options.bidirectional = false;
            } else if (direction == "bidi") {
                options.bidirectional = true;
            } else {
                Fail("--direction must be uni or bidi");
            }
        } else if (arg == "--bidi-submit") {
            const std::string mode = RequireValue("--bidi-submit");
            if (mode == "serial") {
                options.parallel_bidirectional = false;
            } else if (mode == "parallel") {
                options.parallel_bidirectional = true;
            } else {
                Fail("--bidi-submit must be serial or parallel");
            }
        } else if (arg == "--throughput-only") {
            options.throughput_only = true;
        } else if (arg == "--counter-handshake") {
            options.counter_handshake = true;
        } else if (arg == "--hccs-profile") {
            options.hccs_profile = true;
        } else if (arg == "--hccs-card") {
            options.hccs_card = std::stoi(RequireValue("--hccs-card"));
        } else if (arg == "--hccs-chip") {
            options.hccs_chip = std::stoi(RequireValue("--hccs-chip"));
        } else if (arg == "--hccs-time-ms") {
            options.hccs_profile_ms = ParsePositiveInt(
                RequireValue("--hccs-time-ms"), "hccs-time-ms");
        } else if (arg == "--hccs-delay-us") {
            options.hccs_arm_delay_us = ParsePositiveInt(
                RequireValue("--hccs-delay-us"), "hccs-delay-us");
        } else if (arg == "--memory") {
            const std::string memory = RequireValue("--memory");
            if (memory == "huge-first") {
                options.memory_policy =
                    ACL_MEM_MALLOC_HUGE_FIRST_P2P;
                options.memory_policy_name = "p2p_huge_first";
            } else if (memory == "huge-only") {
                options.memory_policy =
                    ACL_MEM_MALLOC_HUGE_ONLY_P2P;
                options.memory_policy_name = "p2p_huge_only";
            } else if (memory == "huge1g") {
                options.memory_policy =
                    ACL_MEM_MALLOC_HUGE1G_ONLY_P2P;
                options.memory_policy_name = "p2p_huge1g_only";
            } else {
                Fail(
                    "--memory must be huge-first, huge-only, or huge1g");
            }
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            Fail("unknown argument: " + arg);
        }
    }

    if (options.src_device < 0 || options.dst_device < 0) {
        Fail("Device IDs must be non-negative");
    }

    if (options.src_device == options.dst_device) {
        Fail("source and destination Devices must be different");
    }

    // aclrtMemcpyAsync 要求地址对齐。aclrtMalloc 返回的地址满足对齐，
    // 这里再把传输长度限制为 64 字节的整数倍，便于稳定测试。
    if (options.bytes % 64 != 0) {
        Fail("--bytes must be a multiple of 64");
    }

    if (options.bytes >
        SIZE_MAX / static_cast<size_t>(options.streams)) {
        Fail("--bytes * --streams is too large");
    }

    if (options.bidirectional &&
        options.bytes * static_cast<size_t>(options.streams) > SIZE_MAX / 2) {
        Fail("bidirectional allocation is too large");
    }

    if (options.hccs_profile &&
        (options.throughput_iterations != 1 || options.bidirectional ||
         !options.throughput_only || options.counter_handshake)) {
        Fail("--hccs-profile requires --throughput-only, "
             "--throughput-iters 1, unidirectional mode, and no counter handshake");
    }
    if (options.hccs_profile_ms > 1000 ||
        options.hccs_arm_delay_us >= options.hccs_profile_ms * 1000) {
        Fail("HCCS delay must be inside the 1..1000 ms profiling window");
    }
    if (options.hccs_card < 0 || options.hccs_chip < 0) {
        Fail("HCCS card and chip IDs must be non-negative");
    }

    return options;
}

#ifdef HAVE_DCMI
long long HccsBytes(double bandwidth_gbps, int profiling_ms)
{
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    return std::llround(
        bandwidth_gbps * static_cast<double>(profiling_ms) * kGiB / 1000.0);
}

dcmi_hccs_bandwidth_info SampleHccs(const Options &options)
{
    dcmi_hccs_bandwidth_info info{};
    info.profiling_time = options.hccs_profile_ms;
    const int ret = dcmi_get_hccs_link_bandwidth_info(
        options.hccs_card, options.hccs_chip, &info);
    if (ret != 0) {
        Fail("dcmi_get_hccs_link_bandwidth_info failed, ret=" +
             std::to_string(ret));
    }
    return info;
}
#endif

void FillPattern(std::vector<uint8_t> &data)
{
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>((i * 17 + 31) % 251);
    }
}

void VerifyPattern(const std::vector<uint8_t> &actual,
                   const std::vector<uint8_t> &expected)
{
    if (actual.size() != expected.size()) {
        Fail("verification size mismatch");
    }

    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            Fail(
                "verification failed at byte " + std::to_string(i) +
                ": expected=" + std::to_string(expected[i]) +
                ", actual=" + std::to_string(actual[i]));
        }
    }
}

class RuntimeGuard {
public:
    RuntimeGuard()
    {
        ACL_CHECK(aclInit(nullptr));
        initialized_ = true;
    }

    RuntimeGuard(const RuntimeGuard &) = delete;
    RuntimeGuard &operator=(const RuntimeGuard &) = delete;

    ~RuntimeGuard()
    {
        if (initialized_) {
            aclFinalize();
        }
    }

private:
    bool initialized_ = false;
};

}  // namespace

int main(int argc, char **argv)
{
    try {
        const Options options = ParseArgs(argc, argv);
        RuntimeGuard runtime;

        uint32_t device_count = 0;
        ACL_CHECK(aclrtGetDeviceCount(&device_count));

        if (options.src_device >= static_cast<int>(device_count) ||
            options.dst_device >= static_cast<int>(device_count)) {
            Fail(
                "requested Device IDs are outside visible range; "
                "visible Device count=" + std::to_string(device_count));
        }

        int32_t src_can_access_dst = 0;
        int32_t dst_can_access_src = 0;

        ACL_CHECK(aclrtDeviceCanAccessPeer(
            &src_can_access_dst,
            options.src_device,
            options.dst_device));

        ACL_CHECK(aclrtDeviceCanAccessPeer(
            &dst_can_access_src,
            options.dst_device,
            options.src_device));

        std::cout
            << "visible_devices=" << device_count << "\n"
            << "src_device=" << options.src_device << "\n"
            << "dst_device=" << options.dst_device << "\n"
            << "src_can_access_dst=" << src_can_access_dst << "\n"
            << "dst_can_access_src=" << dst_can_access_src << "\n";

        if (src_can_access_dst == 0 || dst_can_access_src == 0) {
            Fail("Peer Access is not supported in both directions");
        }

        const size_t allocation_bytes =
            options.bytes * static_cast<size_t>(options.streams);
        const size_t device_allocation_bytes =
            allocation_bytes * (options.bidirectional ? 2 : 1);
        const int forward_initiator_device =
            options.source_initiates
                ? options.src_device
                : options.dst_device;
        const int reverse_initiator_device =
            options.source_initiates
                ? options.dst_device
                : options.src_device;

        void *src_ptr = nullptr;
        void *dst_ptr = nullptr;
        std::vector<aclrtStream> streams(
            static_cast<size_t>(options.streams),
            nullptr);
        std::vector<aclrtStream> reverse_streams(
            options.bidirectional
                ? static_cast<size_t>(options.streams)
                : 0,
            nullptr);

        bool src_peer_enabled = false;
        bool dst_peer_enabled = false;
        bool src_device_active = false;
        bool dst_device_active = false;

        try {
            /*
             * 开启 src -> dst。
             * 当前 Device 是 src，参数是 peer Device。
             */
            ACL_CHECK(aclrtSetDevice(options.src_device));
            src_device_active = true;

            ACL_CHECK(
                aclrtDeviceEnablePeerAccess(options.dst_device, 0));
            src_peer_enabled = true;

            ACL_CHECK(aclrtMalloc(
                &src_ptr,
                device_allocation_bytes,
                options.memory_policy));

            /*
             * 开启 dst -> src，并分配目标缓冲区。
             */
            ACL_CHECK(aclrtSetDevice(options.dst_device));
            dst_device_active = true;

            ACL_CHECK(
                aclrtDeviceEnablePeerAccess(options.src_device, 0));
            dst_peer_enabled = true;

            ACL_CHECK(aclrtMalloc(
                &dst_ptr,
                device_allocation_bytes,
                options.memory_policy));

            std::vector<uint8_t> expected;
            std::vector<uint8_t> actual;
            std::vector<uint8_t> reverse_expected;
            if (options.throughput_only) {
                ACL_CHECK(aclrtSetDevice(options.src_device));
                ACL_CHECK(aclrtMemset(
                    src_ptr, device_allocation_bytes, 0xA5,
                    device_allocation_bytes));
                ACL_CHECK(aclrtSetDevice(options.dst_device));
                ACL_CHECK(aclrtMemset(
                    dst_ptr, device_allocation_bytes, 0x5A,
                    device_allocation_bytes));
            } else {
                expected.resize(allocation_bytes);
                actual.resize(allocation_bytes);
                FillPattern(expected);
                if (options.bidirectional) {
                    reverse_expected.resize(allocation_bytes);
                    FillPattern(reverse_expected);
                    for (uint8_t &value : reverse_expected) {
                        value ^= 0xA5;
                    }
                }

                ACL_CHECK(aclrtSetDevice(options.src_device));
                ACL_CHECK(aclrtMemcpy(
                    src_ptr,
                    allocation_bytes,
                    expected.data(),
                    allocation_bytes,
                    ACL_MEMCPY_HOST_TO_DEVICE));
                if (options.bidirectional) {
                    ACL_CHECK(aclrtMemset(
                        static_cast<uint8_t *>(src_ptr) + allocation_bytes,
                        allocation_bytes,
                        0,
                        allocation_bytes));
                }

                ACL_CHECK(aclrtSetDevice(options.dst_device));
                ACL_CHECK(aclrtMemset(
                    dst_ptr,
                    allocation_bytes,
                    0,
                    allocation_bytes));
                if (options.bidirectional) {
                    ACL_CHECK(aclrtMemcpy(
                        static_cast<uint8_t *>(dst_ptr) + allocation_bytes,
                        allocation_bytes,
                        reverse_expected.data(),
                        allocation_bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE));
                }
            }

            /*
             * Stream 创建在哪个 Device 上，复制任务就由哪个 Device 发起。
             * dst 是 CANN 官方示例的行为；src 用来比较另一侧 SDMA 发起路径。
             */
            ACL_CHECK(aclrtSetDevice(forward_initiator_device));

            for (aclrtStream &stream : streams) {
                ACL_CHECK(aclrtCreateStream(&stream));
            }
            if (options.bidirectional) {
                ACL_CHECK(aclrtSetDevice(reverse_initiator_device));
                for (aclrtStream &stream : reverse_streams) {
                    ACL_CHECK(aclrtCreateStream(&stream));
                }
            }

            auto SubmitOneCopyPerStream = [&]() {
                auto *src_bytes =
                    static_cast<uint8_t *>(src_ptr);
                auto *dst_bytes =
                    static_cast<uint8_t *>(dst_ptr);

                ACL_CHECK(aclrtSetDevice(forward_initiator_device));
                for (size_t i = 0; i < streams.size(); ++i) {
                    const size_t offset = i * options.bytes;

                    ACL_CHECK(aclrtMemcpyAsync(
                        dst_bytes + offset,
                        options.bytes,
                        src_bytes + offset,
                        options.bytes,
                        options.copy_kind,
                        streams[i]));
                }
                if (options.bidirectional) {
                    ACL_CHECK(aclrtSetDevice(reverse_initiator_device));
                    for (size_t i = 0; i < reverse_streams.size(); ++i) {
                        const size_t offset =
                            allocation_bytes + i * options.bytes;
                        ACL_CHECK(aclrtMemcpyAsync(
                            src_bytes + offset,
                            options.bytes,
                            dst_bytes + offset,
                            options.bytes,
                            options.copy_kind,
                            reverse_streams[i]));
                    }
                }
            };

            auto SynchronizeStreams = [&]() {
                ACL_CHECK(aclrtSetDevice(forward_initiator_device));
                for (aclrtStream stream : streams) {
                    ACL_CHECK(aclrtSynchronizeStream(stream));
                }
                if (options.bidirectional) {
                    ACL_CHECK(aclrtSetDevice(reverse_initiator_device));
                    for (aclrtStream stream : reverse_streams) {
                        ACL_CHECK(aclrtSynchronizeStream(stream));
                    }
                }
            };

            if (!options.throughput_only) {
                SubmitOneCopyPerStream();
                SynchronizeStreams();

                ACL_CHECK(aclrtSetDevice(options.dst_device));
                ACL_CHECK(aclrtMemcpy(
                    actual.data(),
                    actual.size(),
                    dst_ptr,
                    allocation_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST));

                VerifyPattern(actual, expected);
                if (options.bidirectional) {
                    ACL_CHECK(aclrtSetDevice(options.src_device));
                    ACL_CHECK(aclrtMemcpy(
                        actual.data(),
                        actual.size(),
                        static_cast<uint8_t *>(src_ptr) + allocation_bytes,
                        allocation_bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST));
                    VerifyPattern(actual, reverse_expected);
                }
            }
            std::cout << "verification="
                      << (options.throughput_only ? "SKIPPED" : "PASS")
                      << "\n";

            ACL_CHECK(aclrtSetDevice(forward_initiator_device));

            double average_latency_us = 0.0;
            if (!options.throughput_only) {
                for (int i = 0; i < options.warmup; ++i) {
                    SubmitOneCopyPerStream();
                }
                SynchronizeStreams();

                const auto latency_begin =
                    std::chrono::steady_clock::now();
                for (int i = 0; i < options.iterations; ++i) {
                    SubmitOneCopyPerStream();
                    SynchronizeStreams();
                }
                const auto latency_end =
                    std::chrono::steady_clock::now();
                const double latency_seconds =
                    std::chrono::duration<double>(
                        latency_end - latency_begin).count();
                average_latency_us = latency_seconds * 1.0e6 /
                    static_cast<double>(options.iterations);
            }

            /*
             * 批量吞吐：
             * 每批最多提交 10000 轮再同步，避免小消息累计测试撑爆队列。
             */
            const int throughput_iterations =
                options.throughput_iterations > 0
                    ? options.throughput_iterations
                    : std::min(options.iterations, 10000);
            constexpr int kSubmissionChunk = 10000;

            if (options.counter_handshake) {
                std::cout << "counter_ready=1" << std::endl;
                std::string command;
                if (!std::getline(std::cin, command) || command != "GO") {
                    Fail("counter handshake expected GO");
                }
            }

            auto RunThroughput = [&]() {
                if (options.bidirectional && options.parallel_bidirectional) {
                auto RunDirection = [&](int device,
                                        const std::vector<aclrtStream> &queues,
                                        uint8_t *destination,
                                        uint8_t *source) {
                    ACL_CHECK(aclrtSetDevice(device));
                    int remaining = throughput_iterations;
                    while (remaining > 0) {
                        const int chunk =
                            std::min(remaining, kSubmissionChunk);
                        for (int iteration = 0; iteration < chunk;
                             ++iteration) {
                            for (size_t i = 0; i < queues.size(); ++i) {
                                const size_t offset = i * options.bytes;
                                ACL_CHECK(aclrtMemcpyAsync(
                                    destination + offset,
                                    options.bytes,
                                    source + offset,
                                    options.bytes,
                                    options.copy_kind,
                                    queues[i]));
                            }
                        }
                        for (aclrtStream stream : queues) {
                            ACL_CHECK(aclrtSynchronizeStream(stream));
                        }
                        remaining -= chunk;
                    }
                };

                auto *src_bytes = static_cast<uint8_t *>(src_ptr);
                auto *dst_bytes = static_cast<uint8_t *>(dst_ptr);
                auto forward = std::async(
                    std::launch::async,
                    RunDirection,
                    forward_initiator_device,
                    std::cref(streams),
                    dst_bytes,
                    src_bytes);
                auto reverse = std::async(
                    std::launch::async,
                    RunDirection,
                    reverse_initiator_device,
                    std::cref(reverse_streams),
                    src_bytes + allocation_bytes,
                    dst_bytes + allocation_bytes);
                forward.get();
                reverse.get();
                } else {
                    int remaining = throughput_iterations;
                    while (remaining > 0) {
                        const int chunk =
                            std::min(remaining, kSubmissionChunk);
                        for (int i = 0; i < chunk; ++i) {
                            SubmitOneCopyPerStream();
                        }
                        SynchronizeStreams();
                        remaining -= chunk;
                    }
                }
            };

            double throughput_seconds = 0.0;
#ifdef HAVE_DCMI
            dcmi_hccs_bandwidth_info hccs_before{};
            dcmi_hccs_bandwidth_info hccs_active{};
            dcmi_hccs_bandwidth_info hccs_after{};
#endif
            if (options.hccs_profile) {
#ifdef HAVE_DCMI
                const int dcmi_ret = dcmi_init();
                if (dcmi_ret != 0) {
                    Fail("dcmi_init failed, ret=" +
                         std::to_string(dcmi_ret));
                }
                hccs_before = SampleHccs(options);
                auto copy = std::async(std::launch::async, [&]() {
                    std::this_thread::sleep_for(std::chrono::microseconds(
                        options.hccs_arm_delay_us));
                    const auto begin = std::chrono::steady_clock::now();
                    RunThroughput();
                    const auto end = std::chrono::steady_clock::now();
                    throughput_seconds = std::chrono::duration<double>(
                        end - begin).count();
                });
                hccs_active = SampleHccs(options);
                copy.get();
                hccs_after = SampleHccs(options);
#else
                Fail("dma_probe was built without DCMI support");
#endif
            } else {
                const auto throughput_begin =
                    std::chrono::steady_clock::now();
                RunThroughput();
                const auto throughput_end =
                    std::chrono::steady_clock::now();
                throughput_seconds = std::chrono::duration<double>(
                    throughput_end - throughput_begin).count();
            }

            if (options.counter_handshake) {
                std::cout << "counter_done=1" << std::endl;
                std::string command;
                if (!std::getline(std::cin, command) || command != "EXIT") {
                    Fail("counter handshake expected EXIT");
                }
            }

            const double total_bytes =
                static_cast<double>(allocation_bytes) *
                (options.bidirectional ? 2.0 : 1.0) *
                static_cast<double>(throughput_iterations);

            const double bandwidth_gbps =
                total_bytes / throughput_seconds / 1.0e9;

            std::cout << std::fixed << std::setprecision(3)
                      << "mode=dma_candidate\n"
                      << "direction="
                      << (options.bidirectional
                              ? "bidirectional"
                              : "unidirectional")
                      << "\n"
                      << "bidirectional_submission="
                      << (!options.bidirectional
                              ? "not_applicable"
                              : options.parallel_bidirectional
                                    ? "parallel_host_threads"
                                    : "serial_device_switch")
                      << "\n"
                      << "copy_kind=" << options.copy_kind_name << "\n"
                      << "initiator="
                      << (options.source_initiates
                              ? "source"
                              : "destination")
                      << "\n"
                      << "memory_policy="
                      << options.memory_policy_name << "\n"
                      << "stream_count_per_direction="
                      << options.streams << "\n"
                      << "message_bytes=" << options.bytes << "\n"
                      << "bytes_per_stream=" << options.bytes << "\n"
                      << "bytes_per_iteration="
                      << allocation_bytes *
                             (options.bidirectional ? 2 : 1)
                      << "\n"
                      << "warmup="
                      << (options.throughput_only ? 0 : options.warmup)
                      << "\n"
                      << "latency_iterations="
                      << (options.throughput_only ? 0 : options.iterations)
                      << "\n"
                      << "latency_scope="
                      << (options.throughput_only
                              ? "not_measured"
                              : "one_copy_per_stream")
                      << "\n"
                      << "average_completion_latency_us="
                      << average_latency_us << "\n"
                      << "throughput_iterations="
                      << throughput_iterations << "\n"
                      << "throughput_total_bytes="
                      << std::setprecision(0)
                      << total_bytes << "\n"
                      << "throughput_seconds="
                      << std::setprecision(6)
                      << throughput_seconds << "\n"
                      << "aggregate_bandwidth_GBps="
                      << std::setprecision(3)
                      << bandwidth_gbps << "\n";

#ifdef HAVE_DCMI
            if (options.hccs_profile) {
                bool clean = true;
                bool controls_match = true;
                bool nonnegative = true;
                long long active_tx_total = 0;
                long long message_tx_total = 0;
                // DCMI index 0 is not one of the seven user-visible HCCS ports.
                for (int port = 1; port <= 7; ++port) {
                    const long long before_tx = HccsBytes(
                        hccs_before.tx_bandwidth[port],
                        options.hccs_profile_ms);
                    const long long before_rx = HccsBytes(
                        hccs_before.rx_bandwidth[port],
                        options.hccs_profile_ms);
                    const long long active_tx = HccsBytes(
                        hccs_active.tx_bandwidth[port],
                        options.hccs_profile_ms);
                    const long long active_rx = HccsBytes(
                        hccs_active.rx_bandwidth[port],
                        options.hccs_profile_ms);
                    const long long after_tx = HccsBytes(
                        hccs_after.tx_bandwidth[port],
                        options.hccs_profile_ms);
                    const long long after_rx = HccsBytes(
                        hccs_after.rx_bandwidth[port],
                        options.hccs_profile_ms);
                    clean = clean && before_tx == 0 && before_rx == 0 &&
                        after_tx == 0 && after_rx == 0;
                    controls_match = controls_match &&
                        before_tx == after_tx && before_rx == after_rx;
                    const long long message_tx = active_tx - before_tx;
                    const long long message_rx = active_rx - before_rx;
                    nonnegative = nonnegative &&
                        message_tx >= 0 && message_rx >= 0;
                    active_tx_total += active_tx;
                    message_tx_total += std::max(message_tx, 0LL);
                    std::cout
                        << "hccs_port" << port
                        << "_active_tx_bytes=" << active_tx << "\n"
                        << "hccs_port" << port
                        << "_active_rx_bytes=" << active_rx << "\n"
                        << "hccs_port" << port
                        << "_message_tx_bytes=" << message_tx << "\n"
                        << "hccs_port" << port
                        << "_message_rx_bytes=" << message_rx << "\n"
                        << "hccs_port" << port
                        << "_control_before_tx_bytes=" << before_tx << "\n"
                        << "hccs_port" << port
                        << "_control_before_rx_bytes=" << before_rx << "\n"
                        << "hccs_port" << port
                        << "_control_after_tx_bytes=" << after_tx << "\n"
                        << "hccs_port" << port
                        << "_control_after_rx_bytes=" << after_rx << "\n";
                }
                const bool captured = message_tx_total * 100 >=
                    static_cast<long long>(total_bytes) * 80;
                const bool fits_window =
                    options.hccs_arm_delay_us +
                    throughput_seconds * 1.0e6 <
                    options.hccs_profile_ms * 1000;
                const bool matched_candidate = controls_match && nonnegative &&
                    captured && fits_window;
                const bool clean_candidate = clean && captured && fits_window;
                std::cout
                    << "hccs_profile_time_ms="
                    << options.hccs_profile_ms << "\n"
                    << "hccs_active_tx_total_bytes="
                    << active_tx_total << "\n"
                    << "hccs_message_tx_total_bytes="
                    << message_tx_total << "\n"
                    << "hccs_controls_clean=" << (clean ? 1 : 0) << "\n"
                    << "hccs_controls_match="
                    << (controls_match ? 1 : 0) << "\n"
                    << "hccs_payload_captured=" << (captured ? 1 : 0) << "\n"
                    << "hccs_copy_fits_window="
                    << (fits_window ? 1 : 0) << "\n"
                    << "hccs_matched_control_candidate="
                    << (matched_candidate ? 1 : 0) << "\n"
                    << "hccs_clean_control_candidate="
                    << (clean_candidate ? 1 : 0) << "\n";
            }
#endif

            /*
             * Stream 必须在其所属 Device 上销毁。
             */
            ACL_CHECK(aclrtSetDevice(forward_initiator_device));

            for (aclrtStream &stream : streams) {
                ACL_CHECK(aclrtDestroyStream(stream));
                stream = nullptr;
            }
            if (options.bidirectional) {
                ACL_CHECK(aclrtSetDevice(reverse_initiator_device));
                for (aclrtStream &stream : reverse_streams) {
                    ACL_CHECK(aclrtDestroyStream(stream));
                    stream = nullptr;
                }
            }

            /*
             * 再清理目标 Device 上的内存和 Peer Access。
             */
            ACL_CHECK(aclrtSetDevice(options.dst_device));

            ACL_CHECK(aclrtFree(dst_ptr));
            dst_ptr = nullptr;

            if (dst_peer_enabled) {
                ACL_CHECK(
                    aclrtDeviceDisablePeerAccess(options.src_device));
                dst_peer_enabled = false;
            }

            /*
             * 再清理源 Device。
             */
            ACL_CHECK(aclrtSetDevice(options.src_device));

            ACL_CHECK(aclrtFree(src_ptr));
            src_ptr = nullptr;

            if (src_peer_enabled) {
                ACL_CHECK(
                    aclrtDeviceDisablePeerAccess(options.dst_device));
                src_peer_enabled = false;
            }

            ACL_CHECK(aclrtResetDevice(options.dst_device));
            dst_device_active = false;

            ACL_CHECK(aclrtResetDevice(options.src_device));
            src_device_active = false;

        } catch (...) {
            // 尽力清理，保留原始异常。
            aclrtSetDevice(forward_initiator_device);
            for (aclrtStream stream : streams) {
                if (stream != nullptr) {
                    aclrtDestroyStream(stream);
                }
            }
            if (options.bidirectional) {
                aclrtSetDevice(reverse_initiator_device);
                for (aclrtStream stream : reverse_streams) {
                    if (stream != nullptr) {
                        aclrtDestroyStream(stream);
                    }
                }
            }

            if (dst_ptr != nullptr) {
                aclrtSetDevice(options.dst_device);
                aclrtFree(dst_ptr);
            }

            if (src_ptr != nullptr) {
                aclrtSetDevice(options.src_device);
                aclrtFree(src_ptr);
            }

            if (dst_peer_enabled) {
                aclrtSetDevice(options.dst_device);
                aclrtDeviceDisablePeerAccess(options.src_device);
            }

            if (src_peer_enabled) {
                aclrtSetDevice(options.src_device);
                aclrtDeviceDisablePeerAccess(options.dst_device);
            }

            if (dst_device_active) {
                aclrtResetDevice(options.dst_device);
            }

            if (src_device_active) {
                aclrtResetDevice(options.src_device);
            }

            throw;
        }

        return EXIT_SUCCESS;

    } catch (const std::exception &error) {
        std::cerr << "ERROR: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
