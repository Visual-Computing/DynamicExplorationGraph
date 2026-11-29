#pragma once

#include "deglib/distance/int4.h"
#include "deglib/distance/residual_mode.h"
#include "deglib/distance/tail_mask.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <variant>

namespace deglib::distances::int4_ip {

inline static int8_t sign_extend_nibble(uint8_t n) {
    int8_t s = static_cast<int8_t>(n & 0x0F);
    if (s & 0x08) s |= 0xF0;
    return s;
}

// Scalar fallback — no SIMD required.
// Packed int4 contract: for odd dimensions, the last byte stores the final element
// in its low nibble and 0x0 in its high nibble, so summing all num_bytes = (dim + 1) / 2
// bytes is exact without an odd-dimension tail branch.
class InnerProductInt4 {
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

            int32_t a0 = sign_extend_nibble(byte_a);
            int32_t a1 = sign_extend_nibble(byte_a >> 4);
            int32_t b0 = sign_extend_nibble(byte_b);
            int32_t b1 = sign_extend_nibble(byte_b >> 4);

            result += a0 * b0 + a1 * b1;
        }

        return -static_cast<float>(result);
    }
};

#if defined(DEGLIB_X86)

DEGLIB_TARGET_AVX2 inline static int64_t int4_ip_hsum256(__m256i s) {
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2)));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<int64_t>(_mm_cvtsi128_si32(sum128));
}

DEGLIB_TARGET_AVX512 inline static int64_t int4_ip_hsum512(__m512i s) {
    return static_cast<int64_t>(_mm512_reduce_add_epi32(s));
}

DEGLIB_TARGET_AVX512 inline static void int4_ip_acc64_avx512(
    __m512i xx, __m512i yy, __m512i mask, __m512i s8, __m512i eights, __m512i& sum16, __m512i& bias16
) noexcept {
    const __m512i a_lo_u8 = _mm512_xor_si512(_mm512_and_si512(xx, mask), s8);
    const __m512i a_hi_u8 = _mm512_xor_si512(_mm512_and_si512(_mm512_srli_epi16(xx, 4), mask), s8);
    const __m512i b_lo_s8 = _mm512_sub_epi8(_mm512_xor_si512(_mm512_and_si512(yy, mask), s8), s8);
    const __m512i b_hi_s8 = _mm512_sub_epi8(_mm512_xor_si512(_mm512_and_si512(_mm512_srli_epi16(yy, 4), mask), s8), s8);

    sum16 = _mm512_add_epi16(sum16, _mm512_maddubs_epi16(a_lo_u8, b_lo_s8));
    sum16 = _mm512_add_epi16(sum16, _mm512_maddubs_epi16(a_hi_u8, b_hi_s8));
    bias16 = _mm512_add_epi16(bias16, _mm512_maddubs_epi16(eights, b_lo_s8));
    bias16 = _mm512_add_epi16(bias16, _mm512_maddubs_epi16(eights, b_hi_s8));
}

DEGLIB_TARGET_AVX2 inline static void int4_ip_acc32_avx2(
    __m256i xx, __m256i yy, __m256i mask, __m256i s8, __m256i eights, __m256i& sum16, __m256i& bias16
) noexcept {
    const __m256i a_lo_u8 = _mm256_xor_si256(_mm256_and_si256(xx, mask), s8);
    const __m256i a_hi_u8 = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(xx, 4), mask), s8);
    const __m256i b_lo_s8 = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(yy, mask), s8), s8);
    const __m256i b_hi_s8 = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(yy, 4), mask), s8), s8);

    sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(a_lo_u8, b_lo_s8));
    sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(a_hi_u8, b_hi_s8));
    bias16 = _mm256_add_epi16(bias16, _mm256_maddubs_epi16(eights, b_lo_s8));
    bias16 = _mm256_add_epi16(bias16, _mm256_maddubs_epi16(eights, b_hi_s8));
}

// In AVX2/AVX512: bias 'a' by +8 into unsigned [0, 15] so maddubs_epi16(a+8, b) accumulates in 16-bit,
// then subtract 8 * sum(b) at chunk boundaries when widening to 32-bit.
template <ResidualMode Mode = ResidualMode::Full>
class InnerProductInt4_AVX512 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

  public:
    static constexpr const char* get_instruction() { return "AVX512"; }

    DEGLIB_TARGET_AVX512 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *((size_t*)qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t num_bytes = (dim + 1) / 2;
        const uint8_t* last_byte = a + num_bytes;

        const __m512i mask = _mm512_set1_epi8(0x0F);
        const __m512i s8 = _mm512_set1_epi8(0x08);
        const __m512i eights = _mm512_set1_epi8(8);
        const __m512i ones = _mm512_set1_epi16(1);
        __m512i sum32 = _mm512_setzero_si512();
        __m512i sum16_1 = _mm512_setzero_si512();
        __m512i sum16_2 = _mm512_setzero_si512();
        __m512i bias16 = _mm512_setzero_si512();

        if constexpr (HasDualSimd) {
            while (a + 127 < last_byte) {
                const uint8_t* chunk_end = std::min(last_byte - 127, a + 36 * 128);
                while (a < chunk_end) {
                    int4_ip_acc64_avx512(
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b)),
                        mask, s8, eights, sum16_1, bias16
                    );
                    int4_ip_acc64_avx512(
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a + 64)),
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b + 64)),
                        mask, s8, eights, sum16_2, bias16
                    );
                    a += 128;
                    b += 128;
                }
                if (a + 127 < last_byte) {
                    sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_1, ones));
                    sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_2, ones));
                    sum32 = _mm512_sub_epi32(sum32, _mm512_madd_epi16(bias16, ones));
                    sum16_1 = _mm512_setzero_si512();
                    sum16_2 = _mm512_setzero_si512();
                    bias16 = _mm512_setzero_si512();
                }
            }
        }

        if constexpr (HasSimd) {
            if (a + 63 < last_byte) {
                int4_ip_acc64_avx512(
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a)),
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b)),
                    mask, s8, eights, sum16_1, bias16
                );
                a += 64;
                b += 64;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last_byte - a;
            if (rem > 0) {
                const __mmask64 tm = tail_mask::mask64(static_cast<size_t>(rem));
                int4_ip_acc64_avx512(
                    _mm512_maskz_loadu_epi8(tm, a),
                    _mm512_maskz_loadu_epi8(tm, b),
                    mask, s8, eights, sum16_1, bias16
                );
            }
        }

        sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_1, ones));
        sum32 = _mm512_add_epi32(sum32, _mm512_madd_epi16(sum16_2, ones));
        sum32 = _mm512_sub_epi32(sum32, _mm512_madd_epi16(bias16, ones));
        const int64_t result = int4_ip_hsum512(sum32);
        return -static_cast<float>(result);
    }
};

template <ResidualMode Mode = ResidualMode::Full>
class InnerProductInt4_AVX2 {
    static constexpr bool HasDualSimd = has_flag(Mode, ResidualMode::DualSimd);
    static constexpr bool HasSimd = has_flag(Mode, ResidualMode::Simd);
    static constexpr bool HasTail = has_flag(Mode, ResidualMode::Tail);

  public:
    static constexpr const char* get_instruction() { return "AVX2"; }

    DEGLIB_TARGET_AVX2 inline static float compare(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
        const size_t dim = *((size_t*)qty_ptr);
        const uint8_t* a = static_cast<const uint8_t*>(pVect1v);
        const uint8_t* b = static_cast<const uint8_t*>(pVect2v);

        const size_t num_bytes = (dim + 1) / 2;
        const uint8_t* last_byte = a + num_bytes;

        const __m256i mask = _mm256_set1_epi8(0x0F);
        const __m256i s8 = _mm256_set1_epi8(0x08);
        const __m256i eights = _mm256_set1_epi8(8);
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i sum32 = _mm256_setzero_si256();
        __m256i sum16_1 = _mm256_setzero_si256();
        __m256i sum16_2 = _mm256_setzero_si256();
        __m256i bias16 = _mm256_setzero_si256();

        if constexpr (HasDualSimd) {
            while (a + 63 < last_byte) {
                const uint8_t* chunk_end = std::min(last_byte - 63, a + 36 * 64);
                while (a < chunk_end) {
                    int4_ip_acc32_avx2(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)),
                        mask, s8, eights, sum16_1, bias16
                    );
                    int4_ip_acc32_avx2(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32)),
                        mask, s8, eights, sum16_2, bias16
                    );
                    a += 64;
                    b += 64;
                }
                if (a + 63 < last_byte) {
                    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_1, ones));
                    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_2, ones));
                    sum32 = _mm256_sub_epi32(sum32, _mm256_madd_epi16(bias16, ones));
                    sum16_1 = _mm256_setzero_si256();
                    sum16_2 = _mm256_setzero_si256();
                    bias16 = _mm256_setzero_si256();
                }
            }
        }

        if constexpr (HasSimd) {
            if (a + 31 < last_byte) {
                int4_ip_acc32_avx2(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)),
                    mask, s8, eights, sum16_1, bias16
                );
                a += 32;
                b += 32;
            }
        }

        if constexpr (HasTail) {
            const ptrdiff_t rem = last_byte - a;
            if (rem > 0) {
                const __m256i ra = tail_mask::load_tail_bytes_32(a, static_cast<size_t>(rem), num_bytes);
                const __m256i rb = tail_mask::load_tail_bytes_32(b, static_cast<size_t>(rem), num_bytes);
                int4_ip_acc32_avx2(ra, rb, mask, s8, eights, sum16_1, bias16);
            }
        }

        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_1, ones));
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(sum16_2, ones));
        sum32 = _mm256_sub_epi32(sum32, _mm256_madd_epi16(bias16, ones));
        const int64_t result = int4_ip_hsum256(sum32);
        return -static_cast<float>(result);
    }
};

#endif  // DEGLIB_X86

using DistanceVariant = std::variant<
    InnerProductInt4
#if defined(DEGLIB_X86)
    ,
    InnerProductInt4_AVX512<ResidualMode::Full>,
    InnerProductInt4_AVX2<ResidualMode::Full>
#endif
    >;

inline DistanceVariant select_dist(const size_t dim, const deglib::cpu::InstructionSet instruction = deglib::cpu::InstructionSet::Auto) {
    const auto target = deglib::cpu::resolve_instruction_set(instruction);

#if defined(DEGLIB_X86)
    if (target == deglib::cpu::InstructionSet::AVX512 || target == deglib::cpu::InstructionSet::AVX512_VNNI) {
        return InnerProductInt4_AVX512<ResidualMode::Full>{};
    } else if (target == deglib::cpu::InstructionSet::AVX2 || target == deglib::cpu::InstructionSet::AVX2_VNNI) {
        return InnerProductInt4_AVX2<ResidualMode::Full>{};
    }
#endif

    return InnerProductInt4{};
}

}  // namespace deglib::distances::int4_ip
