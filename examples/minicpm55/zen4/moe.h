#pragma once

static bool is_miniproj(const struct ggml_tensor *y, int k) {
    if (y->op != GGML_OP_MUL_MAT_ID || y->src[3] || !(y->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    const struct ggml_tensor *w = y->src[0], *x = y->src[1], *ids = y->src[2];
    if (!w || !x || !ids || !w->data || !x->data || !ids->data || !y->data) {
        return false;
    }
    const int m = k == 2048 ? 512 : 2048;
    return w->type == GGML_TYPE_Q3_K && w->ne[0] == k && w->ne[1] == m && w->ne[2] == 256 && w->ne[3] == 1 &&
           w->nb[2] == 4096 * sizeof(block_q3_K) && ggml_is_contiguous(w) && x->type == GGML_TYPE_F32 &&
           x->ne[0] == k && x->ne[1] == (k == 2048 ? 1 : 8) && x->ne[2] == 1 && x->ne[3] == 1 &&
           ggml_is_contiguous(x) && ids->type == GGML_TYPE_I32 && ids->ne[0] == 8 && ggml_nelements(ids) == 8 &&
           ids->nb[0] == 4 && y->type == GGML_TYPE_F32 && y->ne[0] == m && y->ne[1] == 8 && y->ne[2] == 1 &&
           y->ne[3] == 1 && ggml_is_contiguous(y);
}

// The Q8_K quantizer leaves bsums undefined for a zero block. Compare all defined bytes.
static inline bool q8_equal(const block_q8_K *a, const block_q8_K *b) {
    return !memcmp(a, b, a->d == 0 ? offsetof(block_q8_K, bsums) : sizeof(*a));
}

// Top-8, batch 1, one owner per expert on 8 cores. Keep the original slot
// order and leave the weighted combination (including rounding) to ggml.
// Only replace the four adjacent, single-consumer ops in this graph.
static int mini_experts(const struct ggml_cgraph *graph, int pos, const struct ggml_compute_params *p) {
    if (pos + 3 >= graph->n_nodes || !graph->use_counts || p->use_ref || !is_miniproj(graph->nodes[pos], 2048) ||
        !is_miniproj(graph->nodes[pos + 1], 2048) || p->wsize < 8 * sizeof(block_q8_K) || !p->wdata) {
        return 0;
    }
    struct ggml_tensor *a = graph->nodes[pos], *b = graph->nodes[pos + 1];
    if (a->src[1] != b->src[1] || a->src[2] != b->src[2] || a->data == b->data) {
        return 0;
    }
    struct ggml_tensor *s = graph->nodes[pos + 2], *d = graph->nodes[pos + 3];
    if (s->op != GGML_OP_GLU || !(s->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        ggml_get_op_params_i32(s, 0) != GGML_GLU_OP_SWIGLU || s->src[0] != a || s->src[1] != b ||
        !is_miniproj(d, 512) || d->src[1] != s || d->src[2] != a->src[2] || p->nth > 8 || 8 % p->nth) {
        return 0;
    }
    for (int j = pos; j < pos + 3; j++) {
        if (!ggml_node_has_n_uses(graph, j, 1)) {
            return 0;
        }
    }
    const int32_t *ids = (const int32_t *)a->src[2]->data;
    const block_q3_K *wg = a->src[0]->data, *wu = b->src[0]->data, *wd = d->src[0]->data;
    if (mini_overlaps(d, a->src[0]) || mini_overlaps(d, b->src[0]) || mini_overlaps(d, d->src[0])) {
        return 0;
    }
    if (mini_overlaps(d, a->src[2])) {
        return 0;
    }
    const float *x = a->src[1]->data;
    _Alignas(64) block_q8_K private_q[8];
    block_q8_K *shared_q = p->wdata;
    // Without the shared input barrier, no worker may overwrite another's
    // input. The graph's ordinary end-of-node barrier remains in both modes.
    const bool local = mini_local_q8 && p->nth == 8 && !mini_overlaps(d, a->src[1]);
    const ggml_from_float_t quant = type_traits_cpu[GGML_TYPE_Q8_K].from_float;
    if (local) {
        quant(x, private_q, 2048);
    }
    if (!local || mini_verify) {
        for (int j = p->ith; j < 8; j += p->nth) {
            quant(x + 256 * j, shared_q + j, 256);
        }
        ggml_barrier(p->threadpool);
        if (local) {
            for (int j = 0; j < 8; j++) {
                if (!q8_equal(private_q + j, shared_q + j)) {
                    GGML_ABORT("Q8_K activation mismatch %s worker=%d block=%d", a->src[0]->name, p->ith, j);
                }
            }
        }
    }
    const block_q8_K *q = local ? private_q : shared_q;
    const block_q8_K *reference_q = mini_verify ? shared_q : q;
    for (int slot = p->ith; slot < 8; slot += p->nth) {
        const int e = ids[slot];
        GGML_ASSERT(e >= -1 && e < 256);
        float *out = (float *)d->data + slot * 2048;
        if (e < 0) {
            memset(out, 0, 2048 * sizeof(float));
            continue;
        }
        const block_q3_K *gate = wg + e * 4096, *up = wu + e * 4096, *down = wd + e * 4096;
        _Alignas(64) float g[512], u[512], mid[512];
        _Alignas(64) block_q8_K act[2];
        for (int r = 0; r < 512; r++) {
            mini_q3(2048, g + r, gate + 8 * r, q);
            mini_q3(2048, u + r, up + 8 * r, q);
        }
        ggml_vec_swiglu_f32(512, mid, g, u);
        type_traits_cpu[GGML_TYPE_Q8_K].from_float(mid, act, 512);
        for (int r = 0; r < 2048; r++) {
            mini_q3(512, out + r, down + 2 * r, act);
        }
        if (mini_verify) {
            float ref[512], v, refup[512], refmid[512];
            block_q8_K refq[2];
            for (int j = 0; j < 512; j++) {
                ggml_vec_dot_q3_K_q8_K(2048, ref + j, 0, gate + 8 * j, 0, reference_q, 0, 1);
                ggml_vec_dot_q3_K_q8_K(2048, refup + j, 0, up + 8 * j, 0, reference_q, 0, 1);
            }
            GGML_ASSERT(!memcmp(ref, g, sizeof(g)) && !memcmp(refup, u, sizeof(u)));
            ggml_vec_swiglu_f32(512, refmid, ref, refup);
            type_traits_cpu[GGML_TYPE_Q8_K].from_float(refmid, refq, 512);
            GGML_ASSERT(!memcmp(refmid, mid, sizeof(mid)));
            for (int h = 0; h < 2; h++) {
                GGML_ASSERT(q8_equal(act + h, refq + h));
            }
            for (int j = 0; j < 2048; j++) {
                ggml_vec_dot_q3_K_q8_K(512, &v, 0, down + 2 * j, 0, refq, 0, 1);
                GGML_ASSERT(!memcmp(&v, out + j, 4));
            }
        }
    }
    if (mini_verify) {
        ggml_barrier(p->threadpool);
    }
    if (mini_verify && !p->ith) {
        fprintf(stderr, "[MiniCPM] verified experts %s q8=%s workers=%d\n", a->src[0]->name,
                local ? "private" : "shared", p->nth);
    }
    return 3;
}

// MiniCPM-o 5.5: 256 experts, 8 selected, two input widths.
// Each row is independent; preserve the eight original result slots, even
// if the router sends the same expert more than once. Packed K blocks and
// post scales stay with ggml when an additional scale tensor is present.
static bool mini_mmid(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    const struct ggml_tensor *w = dst->src[0], *x = dst->src[1], *ids = dst->src[2];
    const int64_t k = w->ne[0], m = w->ne[1], nt = ids->ne[1], nx = x->ne[1];
    if (w->type != GGML_TYPE_Q3_K || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        dst->type != GGML_TYPE_F32 || dst->src[3] || ids->ne[0] != 8 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        nt != 1 || w->ne[2] != 256 || w->ne[3] != 1 || x->ne[0] != k || x->ne[2] != nt || x->ne[3] != 1 ||
        dst->ne[0] != m || dst->ne[1] != 8 || dst->ne[2] != nt || dst->ne[3] != 1 ||
        !((k == 2048 && m == 512 && nx == 1) || (k == 512 && m == 2048 && nx == 8)) ||
        w->nb[0] != sizeof(block_q3_K) || x->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int ith = params->ith, nth = params->nth;
    const int blocks = (int)k / 256;
    block_q8_K *act = (block_q8_K *)params->wdata;
    if (!act || params->wsize < (size_t)(nt * nx * blocks) * sizeof(block_q8_K)) {
        return false;
    }
    // Use the exact upstream block quantizer; contiguous blocks of a token
    // go to one thread when enough tokens/experts are in flight.
    const int nrows = (int)nx;
    const ggml_from_float_t quant = type_traits_cpu[GGML_TYPE_Q8_K].from_float;
    if (nrows >= nth) {
        for (int i = ith; i < nrows; i += nth) {
            const char *row = (const char *)x->data + (i / nx) * x->nb[2] + (i % nx) * x->nb[1];
            quant((const float *)row, act + i * blocks, k);
        }
    } else {
        for (int ib = ith; ib < nrows * blocks; ib += nth) {
            const int i = ib / blocks;
            const char *row = (const char *)x->data + (i / nx) * x->nb[2] + (i % nx) * x->nb[1];
            quant((const float *)row + (ib % blocks) * 256, act + ib, 256);
        }
    }
    ggml_barrier(params->threadpool);
    // Row tiles span the whole Top-8 list; no [256][n_tokens*8] table or per-expert atomic counters.
    const int tile = k == 2048 ? 64 : 256;
    const int ntiles = (int)m / tile;
    for (int job = ith; job < nt * 8 * ntiles; job += nth) {
        const int sel = job / ntiles, t = sel / 8, slot = sel % 8, row0 = (job % ntiles) * tile;
        const int32_t e = ((const int32_t *)((const char *)ids->data + t * ids->nb[1]))[slot];
        GGML_ASSERT(e >= -1 && e < 256);
        char *out = (char *)dst->data + t * dst->nb[2] + slot * dst->nb[1] + row0 * 4;
        if (e == -1) {
            memset(out, 0, tile * 4);
            continue;
        }
        const char *data = (const char *)w->data + e * w->nb[2] + row0 * w->nb[1];
        const block_q8_K *q = act + (t * nx + slot % nx) * blocks;
        for (int j = 0; j < tile; ++j) {
            const char *a = data + j * w->nb[1];
            float *y = (float *)out + j;
            if (k == 2048) {
                mini_q3(2048, y, a, q);
            } else {
                mini_q3(512, y, a, q);
            }
            if (mini_verify) {
                float ref;
                ggml_vec_dot_q3_K_q8_K((int)k, &ref, 0, a, 0, q, 0, 1);
                GGML_ASSERT(!memcmp(&ref, y, sizeof(ref)));
            }
        }
    }
    return true;
}
