#!/usr/bin/env python3

from pathlib import Path
import sys


PATCH_VERSION = "AIV_H2D_BYTE_CAPPED_FUSION_V6"
SUBMESSAGE_VERSION = "AIV_H2D_INTERNAL_SUBMESSAGES_V7"
NESTED_VERSION = "AIV_H2D_NESTED_SUBMESSAGES_V8"
SYNC_VERSION = "SDMA_FORCE_SYNC_V9"


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise SystemExit(f"expected one V6 patch anchor, got {source.count(old)}")
    return source.replace(old, new)


def add_nested_submessages(source: str) -> str:
    source = replace_once(
        source,
        "using AivDualCopyFn = aclError (*)(\n"
        "    void *, void *, uint32_t, uint32_t, uint32_t, uint32_t,\n"
        "    void *, void *, uint32_t, uint32_t, uint32_t, aclrtStream);",
        "using AivDualCopyFn = aclError (*)(\n"
        "    void *, void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,\n"
        "    void *, void *, uint32_t, uint32_t, uint32_t, uint32_t, aclrtStream);",
    )
    source = replace_once(
        source,
        "        uint32_t vectors = 0;\n"
        "        uint32_t count = 0;",
        "        uint32_t vectors = 0;\n"
        "        uint32_t sub_vectors = 0;\n"
        "        uint32_t count = 0;",
    )
    source = replace_once(
        source,
        "        size_t message_bytes = first->length;\n"
        "        size_t message_count = count;\n"
        "        if (submessage_bytes != 0 && submessage_bytes < first->length &&\n"
        "            first->length % submessage_bytes == 0 &&\n"
        "            (count == 1 ||\n"
        "             (source_stride_bytes == first->length &&\n"
        "              destination_stride_bytes == first->length))) {\n"
        "            const size_t parts = first->length / submessage_bytes;\n"
        "            if (count > UINT32_MAX / parts) return false;\n"
        "            message_bytes = submessage_bytes;\n"
        "            message_count = count * parts;\n"
        "            source_stride_bytes = message_bytes;\n"
        "            destination_stride_bytes = message_bytes;\n"
        "        }\n\n"
        "        group.source = first_source;\n"
        "        group.destination = first_destination;\n"
        "        group.vectors =\n"
        "            static_cast<uint32_t>(message_bytes / kCopyWidth);\n"
        "        group.count = static_cast<uint32_t>(message_count);\n"
        "        group.source_stride =\n"
        "            static_cast<uint32_t>(source_stride_bytes / kCopyWidth);\n"
        "        group.destination_stride =\n"
        "            static_cast<uint32_t>(destination_stride_bytes / kCopyWidth);\n",
        "        group.source = first_source;\n"
        "        group.destination = first_destination;\n"
        "        group.vectors = static_cast<uint32_t>(vectors);\n"
        "        group.sub_vectors = static_cast<uint32_t>(\n"
        "            submessage_bytes != 0 && submessage_bytes < first->length &&\n"
        "                    first->length % submessage_bytes == 0\n"
        "                ? submessage_bytes / kCopyWidth\n"
        "                : vectors);\n"
        "        group.count = static_cast<uint32_t>(count);\n"
        "        group.source_stride =\n"
        "            static_cast<uint32_t>(source_stride_bytes / kCopyWidth);\n"
        "        group.destination_stride =\n"
        "            static_cast<uint32_t>(destination_stride_bytes / kCopyWidth);\n",
    )
    source = replace_once(
        source,
        "                reinterpret_cast<void *>(first.destination), first.vectors,\n"
        "                first.count, first.source_stride, first.destination_stride,\n"
        "                reinterpret_cast<void *>(second.source),\n"
        "                reinterpret_cast<void *>(second.destination), second.vectors,\n"
        "                second.source_stride, second.destination_stride, stream_);",
        "                reinterpret_cast<void *>(first.destination), first.vectors,\n"
        "                first.sub_vectors, first.count, first.source_stride,\n"
        "                first.destination_stride,\n"
        "                reinterpret_cast<void *>(second.source),\n"
        "                reinterpret_cast<void *>(second.destination), second.vectors,\n"
        "                second.sub_vectors, second.source_stride,\n"
        "                second.destination_stride, stream_);",
    )
    source = replace_once(
        source,
        "                aiv_messages +=\n"
        "                    static_cast<size_t>(first.count) + second.count;",
        "                aiv_messages +=\n"
        "                    static_cast<size_t>(first.count) *\n"
        "                        (first.vectors / first.sub_vectors) +\n"
        "                    static_cast<size_t>(second.count) *\n"
        "                        (second.vectors / second.sub_vectors);",
    )
    return replace_once(
        source,
        "                  << \" feature=AIV_H2D_INTERNAL_SUBMESSAGES_V7\"\n"
        "                  << \" kind=\" << memcpyKindName(kind)",
        "                  << \" feature=AIV_H2D_INTERNAL_SUBMESSAGES_V7\"\n"
        "                  << \" layout=AIV_H2D_NESTED_SUBMESSAGES_V8\"\n"
        "                  << \" kind=\" << memcpyKindName(kind)",
    )


def add_force_sync(source: str) -> str:
    return replace_once(
        source,
        "    if (std::getenv(\"MC_ASCEND_LOCAL_COPY_FORCE_ASYNC\") != nullptr) {",
        "    const char *force_sync =\n"
        "        std::getenv(\"MC_ASCEND_LOCAL_COPY_FORCE_SYNC\");\n"
        "    if (force_sync != nullptr && force_sync[0] == '1' &&\n"
        "        force_sync[1] == '\\0') {\n"
        "        if (localCopyTraceEnabled()) {\n"
        "            LOG(INFO) << \"MOONCAKE_FLOW_TRACE stage=force_sync \"\n"
        "                         \"implementation=SDMA_FORCE_SYNC_V9\";\n"
        "        }\n"
        "        return copyWithSync(opcode, slice_list, kind);\n"
        "    }\n"
        "    if (std::getenv(\"MC_ASCEND_LOCAL_COPY_FORCE_ASYNC\") != nullptr) {",
    )


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: patch_mooncake_hybrid_aiv.py SOURCE HEADER")
    source_path = Path(sys.argv[1])
    source = source_path.read_text()
    if SYNC_VERSION in source:
        print("MOONCAKE_HYBRID_AIV_PATCH_ALREADY_OK")
        return
    if NESTED_VERSION in source:
        source_path.write_text(add_force_sync(source))
        print("MOONCAKE_HYBRID_AIV_PATCH_OK")
        return
    if SUBMESSAGE_VERSION in source:
        source_path.write_text(add_force_sync(add_nested_submessages(source)))
        print("MOONCAKE_HYBRID_AIV_PATCH_OK")
        return
    if PATCH_VERSION not in source:
        raise SystemExit(
            "expected the preserved V6 Mooncake source; refusing to replace it "
            "with an unverified fusion variant"
        )

    source = replace_once(
        source,
        "    size_t aiv_launches = 0;\n",
        "    size_t aiv_launches = 0;\n"
        "    size_t aiv_messages = 0;\n",
    )
    source = replace_once(
        source,
        "    }();\n\n    auto endpoints = [opcode](Slice *slice) {",
        "    }();\n"
        "    static const size_t submessage_bytes = [] {\n"
        "        const char *text = std::getenv(\"MC_ASCEND_AIV_SUBMESSAGE_BYTES\");\n"
        "        if (text == nullptr || text[0] == '\\0') return size_t{0};\n"
        "        char *end = nullptr;\n"
        "        const unsigned long long value = std::strtoull(text, &end, 10);\n"
        "        if (end == text || *end != '\\0' || value == 0 ||\n"
        "            value > SIZE_MAX || value % kCopyWidth != 0) {\n"
        "            LOG(WARNING) << \"Invalid MC_ASCEND_AIV_SUBMESSAGE_BYTES=\"\n"
        "                         << text << \", disabling internal splitting\";\n"
        "            return size_t{0};\n"
        "        }\n"
        "        return static_cast<size_t>(value);\n"
        "    }();\n\n"
        "    auto endpoints = [opcode](Slice *slice) {",
    )
    source = replace_once(
        source,
        "        group.source = first_source;\n"
        "        group.destination = first_destination;\n"
        "        group.vectors = static_cast<uint32_t>(vectors);\n"
        "        group.count = static_cast<uint32_t>(count);\n"
        "        group.source_stride =\n"
        "            static_cast<uint32_t>(source_stride_bytes / kCopyWidth);\n"
        "        group.destination_stride =\n"
        "            static_cast<uint32_t>(destination_stride_bytes / kCopyWidth);\n",
        "        size_t message_bytes = first->length;\n"
        "        size_t message_count = count;\n"
        "        if (submessage_bytes != 0 && submessage_bytes < first->length &&\n"
        "            first->length % submessage_bytes == 0 &&\n"
        "            (count == 1 ||\n"
        "             (source_stride_bytes == first->length &&\n"
        "              destination_stride_bytes == first->length))) {\n"
        "            const size_t parts = first->length / submessage_bytes;\n"
        "            if (count > UINT32_MAX / parts) return false;\n"
        "            message_bytes = submessage_bytes;\n"
        "            message_count = count * parts;\n"
        "            source_stride_bytes = message_bytes;\n"
        "            destination_stride_bytes = message_bytes;\n"
        "        }\n\n"
        "        group.source = first_source;\n"
        "        group.destination = first_destination;\n"
        "        group.vectors =\n"
        "            static_cast<uint32_t>(message_bytes / kCopyWidth);\n"
        "        group.count = static_cast<uint32_t>(message_count);\n"
        "        group.source_stride =\n"
        "            static_cast<uint32_t>(source_stride_bytes / kCopyWidth);\n"
        "        group.destination_stride =\n"
        "            static_cast<uint32_t>(destination_stride_bytes / kCopyWidth);\n",
    )
    source = replace_once(
        source,
        "                ++aiv_launches;\n"
        "            } else {\n"
        "                LOG(ERROR) << \"Mooncake dual-batch AIV launch failed, ret:\"",
        "                ++aiv_launches;\n"
        "                aiv_messages +=\n"
        "                    static_cast<size_t>(first.count) + second.count;\n"
        "            } else {\n"
        "                LOG(ERROR) << \"Mooncake dual-batch AIV launch failed, ret:\"",
    )
    source = replace_once(
        source,
        "        const aclError ret = copy(\n"
        "            reinterpret_cast<void *>(source),\n"
        "            reinterpret_cast<void *>(destination),\n"
        "            static_cast<uint32_t>(vectors), 1,\n"
        "            static_cast<uint32_t>(vectors),\n"
        "            static_cast<uint32_t>(vectors), stream_);",
        "        const size_t message_bytes =\n"
        "            submessage_bytes != 0 && submessage_bytes < slice->length &&\n"
        "                    slice->length % submessage_bytes == 0\n"
        "                ? submessage_bytes\n"
        "                : slice->length;\n"
        "        const uint32_t message_vectors =\n"
        "            static_cast<uint32_t>(message_bytes / kCopyWidth);\n"
        "        const uint32_t message_count =\n"
        "            static_cast<uint32_t>(slice->length / message_bytes);\n"
        "        const aclError ret = copy(\n"
        "            reinterpret_cast<void *>(source),\n"
        "            reinterpret_cast<void *>(destination), message_vectors,\n"
        "            message_count, message_vectors, message_vectors, stream_);",
    )
    source = replace_once(
        source,
        "            ++aiv_launches;\n"
        "        } else {\n"
        "            LOG(ERROR) << \"Mooncake AIV launch failed, ret:\"",
        "            ++aiv_launches;\n"
        "            aiv_messages += message_count;\n"
        "        } else {\n"
        "            LOG(ERROR) << \"Mooncake AIV launch failed, ret:\"",
    )
    source = replace_once(
        source,
        "                  << \" implementation=AIV_H2D_BYTE_CAPPED_FUSION_V6\"\n"
        "                  << \" kind=\" << memcpyKindName(kind)\n"
        "                  << \" aiv_slices=\" << aiv_slices.size()",
        "                  << \" implementation=AIV_H2D_BYTE_CAPPED_FUSION_V6\"\n"
        "                  << \" feature=AIV_H2D_INTERNAL_SUBMESSAGES_V7\"\n"
        "                  << \" kind=\" << memcpyKindName(kind)\n"
        "                  << \" aiv_slices=\" << aiv_slices.size()\n"
        "                  << \" aiv_messages=\" << aiv_messages\n"
        "                  << \" aiv_submessage_bytes=\" << submessage_bytes",
    )

    source_path.write_text(add_force_sync(add_nested_submessages(source)))
    print("MOONCAKE_HYBRID_AIV_PATCH_OK")


if __name__ == "__main__":
    main()
