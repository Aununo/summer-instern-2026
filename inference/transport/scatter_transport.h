    // Inserted after endpoint normalization in copyWithHybridAiv().
    using ScatterCopy = aclError (*)(const uint64_t*, const uint64_t*, uint32_t,
                                     uint32_t, uint32_t, uint32_t, aclrtStream, uint32_t*);
    static ScatterCopy scatter_copy = []() -> ScatterCopy {
        const char* path = std::getenv("MC_ASCEND_AIV_BRIDGE");
        if (!path || !*path) return nullptr;
        void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) return nullptr;
        return reinterpret_cast<ScatterCopy>(dlsym(handle, "mooncakeAivCopyScatter"));
    }();
    const size_t scatter_length = slice_list.empty() ? 0 : slice_list.front()->length;
    bool scatter_eligible = scatter_copy && scatter_length && scatter_length % kCopyWidth == 0 &&
        scatter_length / kCopyWidth <= UINT32_MAX && slice_list.size() <= 131072;
    for (auto* slice : slice_list) {
        auto [source, destination] = endpoints(slice);
        scatter_eligible &= slice->length == scatter_length && source % kCopyWidth == 0 &&
            destination % kCopyWidth == 0;
    }
    if (scatter_eligible) {
        std::vector<uint64_t> sources;
        std::vector<uint64_t> destinations;
        sources.reserve(slice_list.size());
        destinations.reserve(slice_list.size());
        for (auto* slice : slice_list) {
            auto [source, destination] = endpoints(slice);
            sources.push_back(source);
            destinations.push_back(destination);
        }
        const uint32_t message_vectors = static_cast<uint32_t>(scatter_length / kCopyWidth);
        const size_t tile_bytes = submessage_bytes && submessage_bytes < scatter_length &&
            scatter_length % submessage_bytes == 0 ? submessage_bytes : scatter_length;
        const uint32_t tile_vectors = static_cast<uint32_t>(tile_bytes / kCopyWidth);
        const uint32_t per_launch = static_cast<uint32_t>(std::min<size_t>(UINT32_MAX,
            std::max<size_t>(1, max_bytes_per_launch / scatter_length)));
        uint32_t launches = 0;
        aclError ret = scatter_copy(sources.data(), destinations.data(), message_vectors,
            tile_vectors, static_cast<uint32_t>(slice_list.size()), per_launch, stream_, &launches);
        if (ret == ACL_ERROR_NONE) ret = aclrtSynchronizeStreamWithTimeout(stream_, transfer_timeout_);
        if (ret != ACL_ERROR_NONE) {
            LOG(ERROR) << "AIV scatter-list copy failed, ret:" << ret;
            (void)aclrtStreamAbort(stream_);
            for (auto* slice : slice_list) finish(slice, false);
            return true;
        }
        for (auto* slice : slice_list) finish(slice, true);
        if (localCopyTraceEnabled()) {
            LOG(INFO) << "MOONCAKE_HYBRID_COPY backend=aiv_h2d_load_store"
                << " implementation=AIV_H2D_BYTE_CAPPED_FUSION_V6"
                << " feature=AIV_H2D_INTERNAL_SUBMESSAGES_V7"
                << " layout=AIV_H2D_NESTED_SUBMESSAGES_V8 kind=H2D"
                << " optimization=AIV_PARENT_VIEW_FUSION_V11"
                << " scatter=AIV_SCATTER_LIST_V13"
                << " aiv_execution_views=" << slice_list.size()
                << " aiv_slices=" << input_count(slice_list)
                << " aiv_messages=" << slice_list.size() * (message_vectors / tile_vectors)
                << " aiv_submessage_bytes=" << submessage_bytes
                << " aiv_copy_tile_bytes=" << tile_bytes
                << " aiv_bytes=" << slice_list.size() * scatter_length
                << " aiv_launches=" << launches
                << " aiv_launch_cap_bytes=" << max_bytes_per_launch
                << " metadata_path=MAPPED_HOST_LDST metadata_bytes=" << slice_list.size() * 16
                << " sdma_slices=0 sdma_bytes=0";
        }
        return true;
    }
