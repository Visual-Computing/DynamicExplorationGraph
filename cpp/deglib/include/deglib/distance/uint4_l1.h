#pragma once

#include "deglib/distance/residual_mode.h"
#include "deglib/distance/tail_mask.h"
#include "deglib/distance/uint4.h"

#include <cstdint>
#include <cstdlib>
#include <variant>

namespace deglib::distances::uint4_l1 {

/**
 * Scalar L1 distance over packed 4-bit unsigned vectors (2 elements per byte).
 * Odd dimensions store 0 in the high nibble of the final byte.
 */
class L1Uint4 {
  public:
    static constexpr const char* get_instruction() { return "Scalar"; }

    inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        int64_t result = 0;
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t dim = *static_cast<const size_t*>(qty_ptr);
        const size_t num_bytes = (dim + 1) / 2;

        for (size_t i = 0; i < num_bytes; ++i) {
            const uint8_t byte_a = a[i];
            const uint8_t byte_b = b[i];
            const int32_t d0 = static_cast<int32_t>(byte_a & 0x0F) - static_cast<int32_t>(byte_b & 0x0F);
            const int32_t d1 = static_cast<int32_t>((byte_a >> 4) & 0x0F) - static_cast<int32_t>((byte_b >> 4) & 0x0F);
            result += (d0 < 0 ? -d0 : d0) + (d1 < 0 ? -d1 : d1);
        }

        return static_cast<float>(result);
    }
};

#if defined(DEGLIB_X86)

DEGLIB_TARGET_AVX2 inline static int64_t uint4_l1_hsum256(__m256i s) {
    const __m128i sum128 = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    return _mm_cvtsi128_si64(sum128) + _mm_extract_epi64(sum128, 1);
}

DEGLIB_TARGET_AVX512 inline static int64_t uint4_l1_hsum512(__m512i s) {
    return static_cast<int64_t>(_mm512_reduce_add_epi64(s));
}

template <ResidualMode Mode = ResidualMode::Full>
class L1Uint4_AVX512 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

    DEGLIB_TARGET_AVX512 inline static void acc_64(__m512i& sum, const __m512i xx, const __m512i yy, const __m512i mask) noexcept {
        const __m512i xx_lo = _mm512_and_si512(xx, mask);
        const __m512i xx_hi = _mm512_and_si512(_mm512_srli_epi16(xx, 4), mask);
        const __m512i yy_lo = _mm512_and_si512(yy, mask);
        const __m512i yy_hi = _mm512_and_si512(_mm512_srli_epi16(yy, 4), mask);
        sum = _mm512_add_epi64(sum, _mm512_sad_epu8(xx_lo, yy_lo));
        sum = _mm512_add_epi64(sum, _mm512_sad_epu8(xx_hi, yy_hi));
    }

  public:
    static constexpr const char* get_instruction() { return "AVX512"; }

    DEGLIB_TARGET_AVX512 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *static_cast<const size_t*>(qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t num_bytes = (dim + 1) / 2;
        const uint8_t* last_full_byte = a + num_bytes;

        __m512i sum512_1 = _mm512_setzero_si512();
        __m512i sum512_2 = _mm512_setzero_si512();
        const __m512i mask = _mm512_set1_epi8(0x0F);

        if constexpr (HasDualSimd) {
            while (a + 127 < last_full_byte) {
                acc_64(sum512_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                       _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b)), mask);
                acc_64(sum512_2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a + 64)),
                       _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b + 64)), mask);
                a += 128;
                b += 128;
            }
        }

        if constexpr (HasSimd) {
            while (a + 63 < last_full_byte) {
                acc_64(sum512_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                       _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b)), mask);
                a += 64;
                b += 64;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last_full_byte - a;
            if (rem > 0) {
                const __mmask64 tail_mask = tail_mask::mask64(static_cast<size_t>(rem));
                acc_64(sum512_1, _mm512_maskz_loadu_epi8(tail_mask, a), _mm512_maskz_loadu_epi8(tail_mask, b), mask);
            }
        }

        return static_cast<float>(uint4_l1_hsum512(_mm512_add_epi64(sum512_1, sum512_2)));
    }
};

template <ResidualMode Mode = ResidualMode::Full>
class L1Uint4_AVX2 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

    DEGLIB_TARGET_AVX2 inline static void acc_32(__m256i& sum, const __m256i xx, const __m256i yy, const __m256i mask) noexcept {
        const __m256i xx_lo = _mm256_and_si256(xx, mask);
        const __m256i xx_hi = _mm256_and_si256(_mm256_srli_epi16(xx, 4), mask);
        const __m256i yy_lo = _mm256_and_si256(yy, mask);
        const __m256i yy_hi = _mm256_and_si256(_mm256_srli_epi16(yy, 4), mask);
        sum = _mm256_add_epi64(sum, _mm256_sad_epu8(xx_lo, yy_lo));
        sum = _mm256_add_epi64(sum, _mm256_sad_epu8(xx_hi, yy_hi));
    }

  public:
    static constexpr const char* get_instruction() { return "AVX2"; }

    DEGLIB_TARGET_AVX2 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *static_cast<const size_t*>(qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t num_bytes = (dim + 1) / 2;
        const uint8_t* last_full_byte = a + num_bytes;

        __m256i sum256_1 = _mm256_setzero_si256();
        __m256i sum256_2 = _mm256_setzero_si256();
        const __m256i mask = _mm256_set1_epi8(0x0F);

        if constexpr (HasDualSimd) {
            while (a + 63 < last_full_byte) {
                acc_32(sum256_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)), mask);
                acc_32(sum256_2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32)), mask);
                a += 64;
                b += 64;
            }
        }

        if constexpr (HasSimd) {
            while (a + 31 < last_full_byte) {
                acc_32(sum256_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)), mask);
                a += 32;
                b += 32;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last_full_byte - a;
            if (rem > 0) {
                acc_32(sum256_1, tail_mask::load_tail_bytes_32(a, static_cast<size_t>(rem), num_bytes),
                       tail_mask::load_tail_bytes_32(b, static_cast<size_t>(rem), num_bytes), mask);
            }
        }

        return static_cast<float>(uint4_l1_hsum256(_mm256_add_epi64(sum256_1, sum256_2)));
    }
};

#endif

using DistanceVariant = std::variant<
    L1Uint4
#if defined(DEGLIB_X86)
    ,
    L1Uint4_AVX512<ResidualMode::Full>,
    L1Uint4_AVX512<ResidualMode::DualPlusSimd>,
    L1Uint4_AVX512<ResidualMode::DualTail>,
    L1Uint4_AVX512<ResidualMode::DualOnly>,
    L1Uint4_AVX512<ResidualMode::SimdTail>,
    L1Uint4_AVX512<ResidualMode::SimdOnly>,
    L1Uint4_AVX512<ResidualMode::TailOnly>,
    L1Uint4_AVX2<ResidualMode::Full>,
    L1Uint4_AVX2<ResidualMode::DualPlusSimd>,
    L1Uint4_AVX2<ResidualMode::DualTail>,
    L1Uint4_AVX2<ResidualMode::DualOnly>,
    L1Uint4_AVX2<ResidualMode::SimdTail>,
    L1Uint4_AVX2<ResidualMode::SimdOnly>,
    L1Uint4_AVX2<ResidualMode::TailOnly>
#endif
    >;

inline DistanceVariant select_dist(const size_t dim, const deglib::cpu::InstructionSet instruction = deglib::cpu::InstructionSet::Auto) {
    const auto target = deglib::cpu::resolve_instruction_set(instruction);

#if defined(DEGLIB_X86)
    const size_t num_bytes = (dim + 1) / 2;
    if (target == deglib::cpu::InstructionSet::AVX512 || target == deglib::cpu::InstructionSet::AVX512_VNNI) {
        if (num_bytes < 64) {
            return L1Uint4_AVX512<ResidualMode::TailOnly>{};
        } else if (num_bytes < 128) {
            return (num_bytes == 64) ? DistanceVariant{L1Uint4_AVX512<ResidualMode::SimdOnly>{}}
                                     : DistanceVariant{L1Uint4_AVX512<ResidualMode::SimdTail>{}};
        } else {
            const size_t rem = num_bytes % 128;
            if (rem == 0) return L1Uint4_AVX512<ResidualMode::DualOnly>{};
            if (rem == 64) return L1Uint4_AVX512<ResidualMode::DualPlusSimd>{};
            if (rem < 64) return L1Uint4_AVX512<ResidualMode::DualTail>{};
            return L1Uint4_AVX512<ResidualMode::Full>{};
        }
    } else if (target == deglib::cpu::InstructionSet::AVX2 || target == deglib::cpu::InstructionSet::AVX2_VNNI) {
        if (num_bytes < 32) {
            return L1Uint4_AVX2<ResidualMode::TailOnly>{};
        } else if (num_bytes < 64) {
            return (num_bytes == 32) ? DistanceVariant{L1Uint4_AVX2<ResidualMode::SimdOnly>{}}
                                     : DistanceVariant{L1Uint4_AVX2<ResidualMode::SimdTail>{}};
        } else {
            const size_t rem = num_bytes % 64;
            if (rem == 0) return L1Uint4_AVX2<ResidualMode::DualOnly>{};
            if (rem == 32) return L1Uint4_AVX2<ResidualMode::DualPlusSimd>{};
            if (rem < 32) return L1Uint4_AVX2<ResidualMode::DualTail>{};
            return L1Uint4_AVX2<ResidualMode::Full>{};
        }
    }
#endif

    return L1Uint4{};
}

}  // namespace deglib::distances::uint4_l1
