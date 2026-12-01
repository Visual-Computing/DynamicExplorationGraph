#pragma once

#include "deglib/config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#include <string>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace deglib::cpu {

namespace detail {

#if defined(DEGLIB_X86)
// Query CPUID leaf/subleaf into a 4-element int array.
// Uses __cpuidex on MSVC and __cpuid_count on GCC/Clang.
inline void cpuid(int leaf, int subleaf, int cpu_info[4]) {
    #if defined(_MSC_VER)
    __cpuidex(cpu_info, leaf, subleaf);
    #else
    __cpuid_count(leaf, subleaf, cpu_info[0], cpu_info[1], cpu_info[2], cpu_info[3]);
    #endif
}
#endif

// Cached hardware feature flags, populated on first call via a function-local static.
struct CpuFeatures {
    bool avx2{false};
    bool avx_vnni{false};
    bool avx512f{false};
    bool avx512_vbmi{false};
    bool avx512_vnni{false};
    bool avx512_vpopcntdq{false};
    bool avx512_fp16{false};
    bool fp16{false};

    CpuFeatures() {
#if defined(DEGLIB_X86)
        int cpu_info[4] = {0};

        // Leaf 1, subleaf 0: feature flags in ECX and EDX
        // Bit 29 of ECX is F16C (half-precision conversion instructions)
        cpuid(1, 0, cpu_info);
        fp16 = (cpu_info[2] & (1 << 29)) != 0;

        // Leaf 7, subleaf 0: extended feature flags in EBX, ECX, EDX
        cpuid(7, 0, cpu_info);
        avx2 = (cpu_info[1] & (1 << 5)) != 0;
        avx512f = (cpu_info[1] & (1 << 16)) != 0;
        avx512_vbmi = (cpu_info[1] & (1 << 14)) != 0;
        avx512_vnni = (cpu_info[2] & (1 << 11)) != 0;
        avx512_vpopcntdq = (cpu_info[2] & (1 << 14)) != 0;
        avx512_fp16 = (cpu_info[3] & (1 << 23)) != 0;

        // Leaf 7, subleaf 1: extended feature flags in EAX (AVX_VNNI is Bit 4)
        cpuid(7, 1, cpu_info);
        avx_vnni = (cpu_info[0] & (1 << 4)) != 0;
#endif
    }
};

inline const CpuFeatures& features() {
    static CpuFeatures cached;
    return cached;
}

}  // namespace detail

enum class InstructionSet : uint8_t { Auto = 0, Scalar = 1, AVX2 = 2, AVX2_VNNI = 3, AVX512 = 4, AVX512_VNNI = 5 };

inline const char* instruction_set_to_string(InstructionSet inst) {
    switch (inst) {
        case InstructionSet::Auto:
            return "Auto";
        case InstructionSet::Scalar:
            return "Scalar";
        case InstructionSet::AVX2:
            return "AVX2";
        case InstructionSet::AVX2_VNNI:
            return "AVX2_VNNI";
        case InstructionSet::AVX512:
            return "AVX512";
        case InstructionSet::AVX512_VNNI:
            return "AVX512_VNNI";
    }
    return "Unknown";
}

// Runtime CPU feature detection — safe to call from any translation unit.
// These checks are performed once (cached) and have zero cost per call thereafter.

inline bool has_avx2() { return detail::features().avx2; }
inline bool has_avx2_vnni() { return detail::features().avx_vnni; }
inline bool has_avx512() { return detail::features().avx512f; }
inline bool has_avx512_vbmi() { return detail::features().avx512_vbmi; }
inline bool has_avx512_vnni() { return detail::features().avx512_vnni; }
inline bool has_avx512_vpopcntdq() { return detail::features().avx512_vpopcntdq; }
inline bool has_avx512_fp16() { return detail::features().avx512_fp16; }
inline bool has_fp16() { return detail::features().fp16; }

// Per-core / per-CCX CPU cache sizes in bytes (detected once and cached).
struct CacheInfo {
    size_t l1d_bytes = 32u * 1024u;
    size_t l2_bytes = 512u * 1024u;
    size_t l3_bytes = 16u * 1024u * 1024u;
};

namespace detail {

inline CacheInfo detect_cache_info() {
    CacheInfo info;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(RelationCache, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
            size_t max_l1 = 0, max_l2 = 0, max_l3 = 0;
            DWORD offset = 0;
            while (offset < len) {
                const auto* rec = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + offset);
                if (rec->Relationship == RelationCache) {
                    const auto& c = rec->Cache;
                    if (c.Level == 1 && (c.Type == CacheData || c.Type == CacheUnified)) {
                        max_l1 = std::max<size_t>(max_l1, c.CacheSize);
                    } else if (c.Level == 2) {
                        max_l2 = std::max<size_t>(max_l2, c.CacheSize);
                    } else if (c.Level == 3) {
                        max_l3 = std::max<size_t>(max_l3, c.CacheSize);
                    }
                }
                offset += rec->Size;
            }
            if (max_l1 > 0) info.l1d_bytes = max_l1;
            if (max_l2 > 0) info.l2_bytes = max_l2;
            if (max_l3 > 0) info.l3_bytes = max_l3;
        }
    }
#elif defined(__linux__)
    auto parse_size = [](const std::string& s) -> size_t {
        if (s.empty()) return 0;
        size_t mul = 1;
        std::string num = s;
        if (num.back() == 'K' || num.back() == 'k') {
            mul = 1024u;
            num.pop_back();
        } else if (num.back() == 'M' || num.back() == 'm') {
            mul = 1024u * 1024u;
            num.pop_back();
        }
        try {
            return static_cast<size_t>(std::stoull(num)) * mul;
        } catch (...) {
            return 0;
        }
    };
    size_t max_l1 = 0, max_l2 = 0, max_l3 = 0;
    for (int idx = 0; idx < 8; ++idx) {
        const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
        std::ifstream f_lvl(base + "/level");
        std::ifstream f_type(base + "/type");
        std::ifstream f_sz(base + "/size");
        int level = 0;
        std::string type, sz_str;
        if (!(f_lvl >> level) || !(f_type >> type) || !(f_sz >> sz_str)) continue;
        const size_t bytes = parse_size(sz_str);
        if (level == 1 && (type == "Data" || type == "Unified")) {
            max_l1 = std::max(max_l1, bytes);
        } else if (level == 2) {
            max_l2 = std::max(max_l2, bytes);
        } else if (level == 3) {
            max_l3 = std::max(max_l3, bytes);
        }
    }
    if (max_l1 > 0) info.l1d_bytes = max_l1;
    if (max_l2 > 0) info.l2_bytes = max_l2;
    if (max_l3 > 0) info.l3_bytes = max_l3;
#elif defined(__APPLE__)
    auto query_sysctl = [](const char* name) -> size_t {
        uint64_t val = 0;
        size_t sz = sizeof(val);
        return (sysctlbyname(name, &val, &sz, nullptr, 0) == 0) ? static_cast<size_t>(val) : 0;
    };
    if (const size_t l1 = query_sysctl("hw.l1dcachesize"); l1 > 0) info.l1d_bytes = l1;
    if (const size_t l2 = query_sysctl("hw.l2cachesize"); l2 > 0) info.l2_bytes = l2;
    if (const size_t l3 = query_sysctl("hw.l3cachesize"); l3 > 0) info.l3_bytes = l3;
#endif
    return info;
}

}  // namespace detail

inline const CacheInfo& cache_info() {
    static const CacheInfo cached = detail::detect_cache_info();
    return cached;
}

// Validates the requested InstructionSet against CPU capabilities
// and resolves Auto to the highest available InstructionSet (AVX512_VNNI, AVX512, AVX2_VNNI, AVX2, or Scalar).
inline InstructionSet resolve_instruction_set(InstructionSet instruction) {
    if (instruction == InstructionSet::Scalar) {
        return InstructionSet::Scalar;
    }

#if defined(DEGLIB_X86)
    if (instruction == InstructionSet::AVX512_VNNI) {
        if (!has_avx512_vnni()) {
            throw std::runtime_error("AVX512-VNNI instruction set requested, but not supported by CPU");
        }
        return InstructionSet::AVX512_VNNI;
    }
    if (instruction == InstructionSet::AVX512) {
        if (!has_avx512()) {
            throw std::runtime_error("AVX512 instruction set requested, but not supported by CPU");
        }
        return InstructionSet::AVX512;
    }
    if (instruction == InstructionSet::AVX2_VNNI) {
        if (!has_avx2_vnni()) {
            throw std::runtime_error("AVX2-VNNI instruction set requested, but not supported by CPU");
        }
        return InstructionSet::AVX2_VNNI;
    }
    if (instruction == InstructionSet::AVX2) {
        if (!has_avx2()) {
            throw std::runtime_error("AVX2 instruction set requested, but not supported by CPU");
        }
        return InstructionSet::AVX2;
    }

    if (instruction == InstructionSet::Auto) {
        if (has_avx512_vnni()) {
            return InstructionSet::AVX512_VNNI;
        }
        if (has_avx512()) {
            return InstructionSet::AVX512;
        }
        if (has_avx2_vnni()) {
            return InstructionSet::AVX2_VNNI;
        }
        if (has_avx2()) {
            return InstructionSet::AVX2;
        }
    }
#else
    if (instruction != InstructionSet::Auto && instruction != InstructionSet::Scalar) {
        throw std::runtime_error("Requested SIMD instruction set is not supported on this platform");
    }
#endif

    return InstructionSet::Scalar;
}

}  // namespace deglib::cpu
