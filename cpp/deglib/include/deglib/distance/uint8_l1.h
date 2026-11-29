#pragma once

#include "deglib/distance/residual_mode.h"
#include "deglib/distance/tail_mask.h"
#include "deglib/distance/uint8.h"

#include <cstdlib>
#include <cstring>
#include <variant>

namespace deglib::distances::uint8_l1 {

/**
 * Scalar unsigned 8-bit L1 (Manhattan) distance.
 */
class L1Uint8 {
  public:
    static constexpr const char* get_instruction() { return "Scalar"; }

    inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *static_cast<const size_t*>(qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        int64_t result = 0;
        for (size_t i = 0; i < dim; ++i) {
            result += std::abs(static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]));
        }
        return static_cast<float>(result);
    }
};

#if defined(DEGLIB_X86)

DEGLIB_TARGET_AVX2 inline static int64_t uint8_l1_hsum256(__m256i s) {
    const __m128i sum128 = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    return _mm_cvtsi128_si64(sum128) + _mm_extract_epi64(sum128, 1);
}

DEGLIB_TARGET_AVX512 inline static int64_t uint8_l1_hsum512(__m512i s) {
    return static_cast<int64_t>(_mm512_reduce_add_epi64(s));
}

template <ResidualMode Mode = ResidualMode::Full>
class L1Uint8_AVX512 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

  public:
    static constexpr const char* get_instruction() { return "AVX512"; }

    DEGLIB_TARGET_AVX512 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *static_cast<const size_t*>(qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);
        const uint8_t* last = a + dim;

        __m512i sum512_1 = _mm512_setzero_si512();
        __m512i sum512_2 = _mm512_setzero_si512();

        if constexpr (HasDualSimd) {
            while (a + 127 < last) {
                sum512_1 = _mm512_add_epi64(
                    sum512_1, _mm512_sad_epu8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b))));
                sum512_2 = _mm512_add_epi64(
                    sum512_2, _mm512_sad_epu8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(a + 64)),
                                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b + 64))));
                a += 128;
                b += 128;
            }
        }

        if constexpr (HasSimd) {
            while (a + 63 < last) {
                sum512_1 = _mm512_add_epi64(
                    sum512_1, _mm512_sad_epu8(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                                              _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b))));
                a += 64;
                b += 64;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last - a;
            if (rem > 0) {
                const __mmask64 tail_mask = tail_mask::mask64(static_cast<size_t>(rem));
                sum512_1 = _mm512_add_epi64(
                    sum512_1, _mm512_sad_epu8(_mm512_maskz_loadu_epi8(tail_mask, a),
                                              _mm512_maskz_loadu_epi8(tail_mask, b)));
            }
        }

        return static_cast<float>(uint8_l1_hsum512(_mm512_add_epi64(sum512_1, sum512_2)));
    }
};

template <ResidualMode Mode = ResidualMode::Full>
class L1Uint8_AVX2 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

  public:
    static constexpr const char* get_instruction() { return "AVX2"; }

    DEGLIB_TARGET_AVX2 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *static_cast<const size_t*>(qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);
        const uint8_t* last = a + dim;

        __m256i sum256_1 = _mm256_setzero_si256();
        __m256i sum256_2 = _mm256_setzero_si256();

        if constexpr (HasDualSimd) {
            while (a + 63 < last) {
                sum256_1 = _mm256_add_epi64(
                    sum256_1, _mm256_sad_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b))));
                sum256_2 = _mm256_add_epi64(
                    sum256_2, _mm256_sad_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32)),
                                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32))));
                a += 64;
                b += 64;
            }
        }

        if constexpr (HasSimd) {
            while (a + 31 < last) {
                sum256_1 = _mm256_add_epi64(
                    sum256_1, _mm256_sad_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b))));
                a += 32;
                b += 32;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last - a;
            if (rem > 0) {
                sum256_1 = _mm256_add_epi64(
                    sum256_1, _mm256_sad_epu8(tail_mask::load_tail_bytes_32(a, static_cast<size_t>(rem), dim),
                                              tail_mask::load_tail_bytes_32(b, static_cast<size_t>(rem), dim)));
            }
        }

        return static_cast<float>(uint8_l1_hsum256(_mm256_add_epi64(sum256_1, sum256_2)));
    }
};

#endif

using DistanceVariant = std::variant<
    L1Uint8
#if defined(DEGLIB_X86)
    ,
    L1Uint8_AVX512<ResidualMode::Full>,
    L1Uint8_AVX512<ResidualMode::DualPlusSimd>,
    L1Uint8_AVX512<ResidualMode::DualTail>,
    L1Uint8_AVX512<ResidualMode::DualOnly>,
    L1Uint8_AVX512<ResidualMode::SimdTail>,
    L1Uint8_AVX512<ResidualMode::SimdOnly>,
    L1Uint8_AVX512<ResidualMode::TailOnly>,
    L1Uint8_AVX2<ResidualMode::Full>,
    L1Uint8_AVX2<ResidualMode::DualPlusSimd>,
    L1Uint8_AVX2<ResidualMode::DualTail>,
    L1Uint8_AVX2<ResidualMode::DualOnly>,
    L1Uint8_AVX2<ResidualMode::SimdTail>,
    L1Uint8_AVX2<ResidualMode::SimdOnly>,
    L1Uint8_AVX2<ResidualMode::TailOnly>
#endif
    >;

inline DistanceVariant select_dist(const size_t dim, const deglib::cpu::InstructionSet instruction = deglib::cpu::InstructionSet::Auto) {
    const auto target = deglib::cpu::resolve_instruction_set(instruction);

#if defined(DEGLIB_X86)
    if (target == deglib::cpu::InstructionSet::AVX512 || target == deglib::cpu::InstructionSet::AVX512_VNNI) {
        if (dim < 64) {
            return L1Uint8_AVX512<ResidualMode::TailOnly>{};
        } else if (dim < 128) {
            return (dim == 64) ? DistanceVariant{L1Uint8_AVX512<ResidualMode::SimdOnly>{}}
                               : DistanceVariant{L1Uint8_AVX512<ResidualMode::SimdTail>{}};
        } else {
            const size_t rem = dim % 128;
            if (rem == 0) return L1Uint8_AVX512<ResidualMode::DualOnly>{};
            if (rem == 64) return L1Uint8_AVX512<ResidualMode::DualPlusSimd>{};
            if (rem < 64) return L1Uint8_AVX512<ResidualMode::DualTail>{};
            return L1Uint8_AVX512<ResidualMode::Full>{};
        }
    } else if (target == deglib::cpu::InstructionSet::AVX2 || target == deglib::cpu::InstructionSet::AVX2_VNNI) {
        if (dim < 32) {
            return L1Uint8_AVX2<ResidualMode::TailOnly>{};
        } else if (dim < 64) {
            return (dim == 32) ? DistanceVariant{L1Uint8_AVX2<ResidualMode::SimdOnly>{}}
                               : DistanceVariant{L1Uint8_AVX2<ResidualMode::SimdTail>{}};
        } else {
            const size_t rem = dim % 64;
            if (rem == 0) return L1Uint8_AVX2<ResidualMode::DualOnly>{};
            if (rem == 32) return L1Uint8_AVX2<ResidualMode::DualPlusSimd>{};
            if (rem < 32) return L1Uint8_AVX2<ResidualMode::DualTail>{};
            return L1Uint8_AVX2<ResidualMode::Full>{};
        }
    }
#endif

    return L1Uint8{};
}

}  // namespace deglib::distances::uint8_l1
