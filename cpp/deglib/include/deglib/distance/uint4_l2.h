#pragma once

#include "deglib/distance/residual_mode.h"
#include "deglib/distance/tail_mask.h"
#include "deglib/distance/uint4.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <variant>

namespace deglib::distances::uint4_l2 {

// ---------------------------------------------------------------------------------------------------------------------
// ----------------------------------------------- Uint4 L2 Dists ------------------------------------------------------
// ---------------------------------------------------------------------------------------------------------------------

// Scalar fallback — no SIMD required.
// Packed uint4 contract: for odd dimensions, the last byte stores the final element
// in its low nibble and 0x0 in its high nibble, so summing all num_bytes = (dim + 1) / 2
// bytes is exact without an odd-dimension tail branch.
class L2Uint4 {
  public:
    static constexpr const char* get_instruction() { return "Scalar"; }

    inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        int64_t result = 0;
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t dim = *((size_t*)qty_ptr);
        const size_t num_bytes = (dim + 1) / 2;

        for (size_t i = 0; i < num_bytes; ++i) {
            uint8_t byte_a = a[i];
            uint8_t byte_b = b[i];

            int32_t diff0 = int32_t(byte_a & 0x0F) - int32_t(byte_b & 0x0F);
            int32_t diff1 = int32_t((byte_a >> 4) & 0x0F) - int32_t((byte_b >> 4) & 0x0F);

            result += diff0 * diff0 + diff1 * diff1;
        }

        return static_cast<float>(result);
    }
};

#if defined(DEGLIB_X86)

DEGLIB_TARGET_AVX2 inline static int64_t uint4_l2_hsum256(__m256i s) {
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<int64_t>(_mm_cvtsi128_si32(sum128));
}

DEGLIB_TARGET_AVX512 inline static int64_t uint4_l2_hsum512(__m512i s) {
    return static_cast<int64_t>(_mm512_reduce_add_epi32(s));
}

template <ResidualMode Mode = ResidualMode::Full>
class L2Uint4_AVX512 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

    DEGLIB_TARGET_AVX512 inline static void acc_64_sq16(__m512i& sum16, const __m512i xx, const __m512i yy, const __m512i mask) noexcept {
        const __m512i xx_lo = _mm512_and_si512(xx, mask);
        const __m512i xx_hi = _mm512_and_si512(_mm512_srli_epi16(xx, 4), mask);
        const __m512i yy_lo = _mm512_and_si512(yy, mask);
        const __m512i yy_hi = _mm512_and_si512(_mm512_srli_epi16(yy, 4), mask);
        const __m512i d_lo = _mm512_abs_epi8(_mm512_sub_epi8(xx_lo, yy_lo));
        const __m512i d_hi = _mm512_abs_epi8(_mm512_sub_epi8(xx_hi, yy_hi));
        sum16 = _mm512_add_epi16(sum16, _mm512_maddubs_epi16(d_lo, d_lo));
        sum16 = _mm512_add_epi16(sum16, _mm512_maddubs_epi16(d_hi, d_hi));
    }

  public:
    static constexpr const char* get_instruction() { return "AVX512"; }

    DEGLIB_TARGET_AVX512 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *((size_t*)qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t num_bytes = (dim + 1) / 2;
        const uint8_t* last_full_byte = a + num_bytes;

        __m512i sum32 = _mm512_setzero_si512();
        __m512i sum16_1 = _mm512_setzero_si512();
        __m512i sum16_2 = _mm512_setzero_si512();
        const __m512i mask = _mm512_set1_epi8(0x0F);
        const __m512i ones = _mm512_set1_epi16(1);

        if constexpr (HasDualSimd) {
            // Dual loop: 128 bytes = 256 dimensions per iteration.
            // Each 64B adds at most 2 * 450 = 900 per int16 lane, so 36 iterations stay <= 32400 (< 32767).
            while (a + 127 < last_full_byte) {
                const uint8_t* chunk_end = std::min(last_full_byte - 127, a + 36 * 128);
                while (a < chunk_end) {
                    acc_64_sq16(sum16_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b)), mask);
                    acc_64_sq16(sum16_2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a + 64)),
                                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b + 64)), mask);
                    a += 128;
                    b += 128;
                }
                if (a + 127 < last_full_byte) {
                    sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_1, ones));
                    sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_2, ones));
                    sum16_1 = _mm512_setzero_si512();
                    sum16_2 = _mm512_setzero_si512();
                }
            }
        }

        if constexpr (HasSimd) {
            // Single loop: 64 bytes = 128 dimensions
            while (a + 63 < last_full_byte) {
                acc_64_sq16(sum16_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b)), mask);
                a += 64;
                b += 64;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last_full_byte - a;
            if (rem > 0) {
                const __mmask64 tail_mask = tail_mask::mask64(static_cast<size_t>(rem));
                acc_64_sq16(sum16_1, _mm512_maskz_loadu_epi8(tail_mask, a), _mm512_maskz_loadu_epi8(tail_mask, b), mask);
            }
        }

        sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_1, ones));
        sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_2, ones));
        return static_cast<float>(uint4_l2_hsum512(sum32));
    }
};

template <ResidualMode Mode = ResidualMode::Full>
class L2Uint4_AVX2 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

    DEGLIB_TARGET_AVX2 inline static void acc_32_sq16(__m256i& sum16, const __m256i xx, const __m256i yy, const __m256i mask) noexcept {
        const __m256i xx_lo = _mm256_and_si256(xx, mask);
        const __m256i xx_hi = _mm256_and_si256(_mm256_srli_epi16(xx, 4), mask);
        const __m256i yy_lo = _mm256_and_si256(yy, mask);
        const __m256i yy_hi = _mm256_and_si256(_mm256_srli_epi16(yy, 4), mask);
        const __m256i d_lo = _mm256_abs_epi8(_mm256_sub_epi8(xx_lo, yy_lo));
        const __m256i d_hi = _mm256_abs_epi8(_mm256_sub_epi8(xx_hi, yy_hi));
        sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(d_lo, d_lo));
        sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(d_hi, d_hi));
    }

  public:
    static constexpr const char* get_instruction() { return "AVX2"; }

    DEGLIB_TARGET_AVX2 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *((size_t*)qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t num_bytes = (dim + 1) / 2;
        const uint8_t* last_full_byte = a + num_bytes;

        __m256i sum32 = _mm256_setzero_si256();
        __m256i sum16_1 = _mm256_setzero_si256();
        __m256i sum16_2 = _mm256_setzero_si256();
        const __m256i mask = _mm256_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi16(1);

        if constexpr (HasDualSimd) {
            // Dual loop: 64 bytes = 128 dimensions per iteration.
            // Each 32B adds at most 2 * 450 = 900 per int16 lane, so 36 iterations stay <= 32400 (< 32767).
            while (a + 63 < last_full_byte) {
                const uint8_t* chunk_end = std::min(last_full_byte - 63, a + 36 * 64);
                while (a < chunk_end) {
                    acc_32_sq16(sum16_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)), mask);
                    acc_32_sq16(sum16_2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32)),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32)), mask);
                    a += 64;
                    b += 64;
                }
                if (a + 63 < last_full_byte) {
                    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_1, ones));
                    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_2, ones));
                    sum16_1 = _mm256_setzero_si256();
                    sum16_2 = _mm256_setzero_si256();
                }
            }
        }

        if constexpr (HasSimd) {
            // Single loop: 32 bytes = 64 dimensions
            while (a + 31 < last_full_byte) {
                acc_32_sq16(sum16_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)), mask);
                a += 32;
                b += 32;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last_full_byte - a;
            if (rem > 0) {
                acc_32_sq16(sum16_1, tail_mask::load_tail_bytes_32(a, static_cast<size_t>(rem), num_bytes),
                            tail_mask::load_tail_bytes_32(b, static_cast<size_t>(rem), num_bytes), mask);
            }
        }

        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_1, ones));
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_2, ones));
        return static_cast<float>(uint4_l2_hsum256(sum32));
    }
};

#endif  // DEGLIB_X86

using DistanceVariant = std::variant<
    L2Uint4
#if defined(DEGLIB_X86)
    ,
    L2Uint4_AVX512<ResidualMode::Full>,
    L2Uint4_AVX512<ResidualMode::DualPlusSimd>,
    L2Uint4_AVX512<ResidualMode::DualTail>,
    L2Uint4_AVX512<ResidualMode::DualOnly>,
    L2Uint4_AVX512<ResidualMode::SimdTail>,
    L2Uint4_AVX512<ResidualMode::SimdOnly>,
    L2Uint4_AVX512<ResidualMode::TailOnly>,
    L2Uint4_AVX2<ResidualMode::Full>,
    L2Uint4_AVX2<ResidualMode::DualPlusSimd>,
    L2Uint4_AVX2<ResidualMode::DualTail>,
    L2Uint4_AVX2<ResidualMode::DualOnly>,
    L2Uint4_AVX2<ResidualMode::SimdTail>,
    L2Uint4_AVX2<ResidualMode::SimdOnly>,
    L2Uint4_AVX2<ResidualMode::TailOnly>
#endif
    >;

inline DistanceVariant select_dist(const size_t dim, const deglib::cpu::InstructionSet instruction = deglib::cpu::InstructionSet::Auto) {
    const auto target = deglib::cpu::resolve_instruction_set(instruction);

#if defined(DEGLIB_X86)
    const size_t num_bytes = (dim + 1) / 2;
    // AVX512: 1 SIMD iteration = 64 bytes, Dual = 128 bytes
    if (target == deglib::cpu::InstructionSet::AVX512 || target == deglib::cpu::InstructionSet::AVX512_VNNI) {
        if (num_bytes < 64) {
            return L2Uint4_AVX512<ResidualMode::TailOnly>{};
        } else if (num_bytes < 128) {
            if (num_bytes == 64)
                return L2Uint4_AVX512<ResidualMode::SimdOnly>{};
            else
                return L2Uint4_AVX512<ResidualMode::SimdTail>{};
        } else {
            const size_t rem = num_bytes % 128;
            if (rem == 0)
                return L2Uint4_AVX512<ResidualMode::DualOnly>{};
            else if (rem == 64)
                return L2Uint4_AVX512<ResidualMode::DualPlusSimd>{};
            else if (rem < 64)
                return L2Uint4_AVX512<ResidualMode::DualTail>{};
            else
                return L2Uint4_AVX512<ResidualMode::Full>{};
        }
    } else if (target == deglib::cpu::InstructionSet::AVX2 || target == deglib::cpu::InstructionSet::AVX2_VNNI) {
        // AVX2: 1 SIMD iteration = 32 bytes, Dual = 64 bytes
        if (num_bytes < 32) {
            return L2Uint4_AVX2<ResidualMode::TailOnly>{};
        } else if (num_bytes < 64) {
            if (num_bytes == 32)
                return L2Uint4_AVX2<ResidualMode::SimdOnly>{};
            else
                return L2Uint4_AVX2<ResidualMode::SimdTail>{};
        } else {
            const size_t rem = num_bytes % 64;
            if (rem == 0)
                return L2Uint4_AVX2<ResidualMode::DualOnly>{};
            else if (rem == 32)
                return L2Uint4_AVX2<ResidualMode::DualPlusSimd>{};
            else if (rem < 32)
                return L2Uint4_AVX2<ResidualMode::DualTail>{};
            else
                return L2Uint4_AVX2<ResidualMode::Full>{};
        }
    }
#endif

    return L2Uint4{};
}

}  // namespace deglib::distances::uint4_l2

