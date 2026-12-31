#ifndef MINI_PREFILL_H
#define MINI_PREFILL_H
// Group prompt tokens by expert. Unpack each Q3_K plane once for 2-4
// independent Q8 activations. Keep ggml's float lane order per output.
static inline __attribute__((always_inline)) void prefill_group(const block_q3_K *x, const block_q8_K *const *y,
                                                                float *const *out, int row, int nb, int count) {
    __m256 f[4];
    for (int a = 0; a < count; a++) {
        f[a] = _mm256_setzero_ps();
    }
    const __m512i base = _mm512_setr_epi32(0, 0, 0, 0, 0x10001, 0x10001, 0x10001, 0x10001, 0x20002, 0x20002,
                                           0x20002, 0x20002, 0x30003, 0x30003, 0x30003, 0x30003);
    for (int i = 0; i < nb; i++) {
        const __m512i sc = _mm512_castsi256_si512(mini_q3_scales(x[i].scales));
        const __m512i hi = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x[i].hmask));
        __m512i sum[4];
        for (int a = 0; a < count; a++) {
            sum[a] = _mm512_setzero_si512();
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const __m512i lo =
                _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x[i].qs + 32 * (j / 2))));
            const __m512i shift = _mm512_mask_blend_epi16(0xffff0000, _mm512_set1_epi16((short)(4 * (j & 1))),
                                                          _mm512_set1_epi16((short)(4 * (j & 1) + 2)));
            const __m512i low = _mm512_and_si512(_mm512_srlv_epi16(lo, shift), _mm512_set1_epi8(3));
            const __m512i bits =
                _mm512_mask_blend_epi8(0xffffffff00000000ULL, _mm512_set1_epi8((char)(1 << (2 * j))),
                                       _mm512_set1_epi8((char)(2 << (2 * j))));
            const __m512i high = _mm512_maskz_mov_epi8(_mm512_testn_epi8_mask(hi, bits), _mm512_set1_epi8(4));
            const __m512i scale =
                _mm512_permutexvar_epi16(_mm512_add_epi16(base, _mm512_set1_epi16((short)(4 * j))), sc);
            for (int a = 0; a < count; a++) {
                const __m512i v = _mm512_loadu_si512(y[a][i].qs + 64 * j);
                const __m512i pairs = _mm512_sub_epi16(_mm512_maddubs_epi16(low, v), _mm512_maddubs_epi16(high, v));
                sum[a] = _mm512_dpwssd_epi32(sum[a], pairs, scale);
            }
        }
        const float d = _cvtsh_ss(x[i].d);
        for (int a = 0; a < count; a++) {
            const __m256i u =
                _mm256_add_epi32(_mm512_castsi512_si256(sum[a]), _mm512_extracti64x4_epi64(sum[a], 1));
            f[a] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[a][i].d), _mm256_cvtepi32_ps(u), f[a]);
        }
    }
    for (int a = 0; a < count; a++) {
        __m128 h = _mm_add_ps(_mm256_extractf128_ps(f[a], 1), _mm256_castps256_ps128(f[a]));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        out[a][row] = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
    }
}

// Call only after ggml has grouped the routes, quantized activations, and
// declined its tiled matmul. This preserves the exact per-expert dispatch
// (including the original accumulation order for popular experts).
static bool mini_prompt(const struct ggml_compute_params *p, struct ggml_tensor *dst, int e, int nrows,
                        const struct mmid_row_mapping *map) {
    const struct ggml_tensor *w = dst->src[0], *x = dst->src[1], *ids = dst->src[2];
    const int64_t nt = ids->ne[1], k = w->ne[0], m = w->ne[1], nx = x->ne[1];
    if (p->use_ref || dst->src[3] || nt < 2 || nt > 32 || nrows < 1 || nrows >= 8 || w->type != GGML_TYPE_Q3_K ||
        x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 || w->ne[2] != 256 ||
        w->ne[3] != 1 || x->ne[0] != k || x->ne[2] != nt || x->ne[3] != 1 ||
        !((k == 2048 && m == 512 && nx == 1) || (k == 512 && m == 2048 && nx == 8)) || ids->ne[0] != 8 ||
        ggml_nelements(ids) != 8 * nt || dst->ne[0] != m || dst->ne[1] != 8 || dst->ne[2] != nt ||
        dst->ne[3] != 1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int nb = (int)k / 256;
    const block_q8_K *act = p->wdata;
    const int first = (int)m * p->ith / p->nth, last = (int)m * (p->ith + 1) / p->nth;
    const block_q3_K *we = (const block_q3_K *)w->data + e * m * nb;
    for (int j = 0; j < nrows; j += 4) {
        const int n = nrows - j < 4 ? nrows - j : 4;
        const block_q8_K *y[4];
        float *out[4];
        for (int a = 0; a < n; a++) {
            const int slot = map[j + a].i1, t = map[j + a].i2;
            y[a] = act + (nx * t + slot % nx) * nb;
            out[a] = (float *)dst->data + (t * 8 + slot) * m;
        }
        if (n == 4) {
            for (int r = first; r < last; r++) {
                prefill_group(we + r * nb, y, out, r, nb, 4);
            }
        } else if (n == 3) {
            for (int r = first; r < last; r++) {
                prefill_group(we + r * nb, y, out, r, nb, 3);
            }
        } else if (n == 2) {
            for (int r = first; r < last; r++) {
                prefill_group(we + r * nb, y, out, r, nb, 2);
            }
        } else {
            for (int r = first; r < last; r++) {
                mini_q3((int)k, out[0] + r, we + r * nb, y[0]);
            }
        }
        if (mini_verify) {
            for (int a = 0; a < n; a++) {
                for (int r = first; r < last; r++) {
                    float ref;
                    ggml_vec_dot_q3_K_q8_K((int)k, &ref, 0, we + r * nb, 0, y[a], 0, 1);
                    if (memcmp(&ref, out[a] + r, 4)) {
                        GGML_ABORT("prompt mismatch %s e=%d row=%d n=%d", w->name, e, r, n);
                    }
                }
            }
        }
    }
    if (mini_verify && !p->ith) {
        fprintf(stderr, "[MiniCPM] verified prefill %s tokens=%d rows=%d\n", w->name, (int)nt, nrows);
    }
    return true;
}
#endif
