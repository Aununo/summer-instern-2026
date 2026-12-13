#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mooncake {
struct CopyPart {
    size_t parent;
    size_t offset;
    size_t length;
};

struct CopySpan {
    size_t parent;
    uintptr_t source;
    uintptr_t destination;
    size_t length;
};

inline std::vector<std::vector<size_t>> coalesceCopySpans(const std::vector<CopySpan>& spans) {
    std::unordered_map<size_t, size_t> parents;
    std::vector<std::vector<size_t>> groups;
    for (size_t i = 0; i < spans.size(); ++i) {
        auto found = parents.emplace(spans[i].parent, groups.size());
        if (found.second) groups.emplace_back();
        groups[found.first->second].push_back(i);
    }
    std::vector<std::vector<size_t>> result;
    for (const auto& group : groups) {
        const auto& first = spans[group.front()];
        size_t offset = 0;
        bool contiguous = true;
        for (auto index : group) {
            const auto& span = spans[index];
            contiguous &= span.source == first.source + offset && span.destination == first.destination + offset;
            offset += span.length;
        }
        if (contiguous) result.push_back(group);
        else for (auto index : group) result.push_back({index});
    }
    return result;
}

inline std::vector<CopyPart> planCopyParts(const std::vector<size_t>& lengths,
                                          size_t fragment_bytes) {
    if (fragment_bytes && fragment_bytes % 64) {
        throw std::invalid_argument("Copy fragments must be 64-byte aligned");
    }
    std::vector<CopyPart> parts;
    if (!fragment_bytes) {
        for (size_t i = 0; i < lengths.size(); ++i) parts.push_back({i, 0, lengths[i]});
        return parts;
    }
    const size_t largest = lengths.empty() ? 0 : *std::max_element(lengths.begin(), lengths.end());
    // Head-major order preserves regular strides across the original KV blocks.
    for (size_t offset = 0; offset < largest || offset == 0; offset += fragment_bytes) {
        for (size_t i = 0; i < lengths.size(); ++i) {
            if (offset < lengths[i] || (offset == 0 && lengths[i] == 0)) {
                parts.push_back({i, offset, std::min(fragment_bytes, lengths[i] - offset)});
            }
        }
        if (largest == 0 || largest - offset <= fragment_bytes) break;
    }
    return parts;
}
}
