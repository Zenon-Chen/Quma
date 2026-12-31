#pragma once
#include <immintrin.h>
#include <stdint.h>
#if !defined(__AVX512VNNI__) || !defined(__AVX512BW__)
#error "Build mini_q3 only in an AVX512-VNNI, AVX512BW CPU backend."
#endif

// Low nibbles of scales 0..7 and 8..15 share 8 bytes. Final 4 bytes hold
// 2 high bits per scale. Read exactly 12 bytes, including for the final block.
static inline __m256i mini_q3_scales(const uint8_t *p) {
    const __m128i a = _mm_loadl_epi64((const __m128i *)p);
    const __m128i b = _mm_shuffle_epi32(_mm_loadu_si32(p + 8), 0);
    const __m128i lo = _mm_unpacklo_epi64(a, _mm_srli_epi16(a, 4));
    const __m128i hi = _mm_srlv_epi32(b, _mm_setr_epi32(0, 2, 4, 6));
    const __m128i u =
        _mm_or_si128(_mm_and_si128(lo, _mm_set1_epi8(15)), _mm_slli_epi16(_mm_and_si128(hi, _mm_set1_epi8(3)), 4));
    return _mm256_cvtepi8_epi16(_mm_sub_epi8(u, _mm_set1_epi8(32)));
}

static inline __m256i mini_q3_integer(const block_q3_K *x, const int8_t *y) {
    const __m512i scales = _mm512_broadcast_i64x4(mini_q3_scales(x->scales));
    // Two adjacent 32-element planes in each 512-bit vector. Keep the
    // original groups of four, then merge both halves before the float FMA.
    const __m512i low0 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x->qs));
    const __m512i low1 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x->qs + 32)));
    const __m512i high = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x->hmask));
    const __m512i v3 = _mm512_set1_epi8(3), v4 = _mm512_set1_epi8(4);
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
#define MINI_Q3_PLANE(j, acc)                                                                                      \
    do {                                                                                                           \
        const __m512i bit = _mm512_mask_blend_epi8(0xffffffff00000000ULL, _mm512_set1_epi8(1 << (2 * (j))),        \
                                                   _mm512_set1_epi8((char)(2 << (2 * (j)))));                      \
        const __m512i h = _mm512_maskz_mov_epi8(_mm512_testn_epi8_mask(high, bit), v4);                            \
        const __m512i shift = _mm512_mask_blend_epi16(0xffff0000, _mm512_set1_epi16((j) % 2 * 4),                  \
                                                      _mm512_set1_epi16((j) % 2 * 4 + 2));                         \
        const __m512i l = _mm512_and_si512(_mm512_srlv_epi16((j) < 2 ? low0 : low1, shift), v3);                   \
        const __m512i q = _mm512_loadu_si512(y + 64 * (j));                                                        \
        const __m512i pairs = _mm512_sub_epi16(_mm512_maddubs_epi16(l, q), _mm512_maddubs_epi16(h, q));            \
        const __m512i idx = _mm512_add_epi8(_mm512_set1_epi8((char)(8 * ((j) & 1))),                               \
                                            _mm512_setr_epi32(0x01000100, 0x01000100, 0x01000100, 0x01000100,      \
                                                              0x03020302, 0x03020302, 0x03020302, 0x03020302,      \
                                                              0x05040504, 0x05040504, 0x05040504, 0x05040504,      \
                                                              0x07060706, 0x07060706, 0x07060706, 0x07060706));    \
        const __m512i spread = _mm512_shuffle_i32x4(scales, scales, (j) < 2 ? 0x00 : 0x55);                        \
        acc = _mm512_dpwssd_epi32(acc, _mm512_shuffle_epi8(spread, idx), pairs);                                   \
    } while (0)
    MINI_Q3_PLANE(0, acc0);
    MINI_Q3_PLANE(1, acc1);
    MINI_Q3_PLANE(2, acc0);
    MINI_Q3_PLANE(3, acc1);
#undef MINI_Q3_PLANE
    const __m512i acc = _mm512_add_epi32(acc0, acc1);
    return _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
}

static inline void mini_q3(int n, float *s, const void *vx, const void *vy) {
    const block_q3_K *x = (const block_q3_K *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    __m256 sum = _mm256_setzero_ps();
    for (int i = 0; i < n / 256; ++i) {
        const float d = y[i].d * _cvtsh_ss(x[i].d);
        const __m256i acc = mini_q3_integer(x + i, y[i].qs);
        sum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc), sum);
    }
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    *s = _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}
