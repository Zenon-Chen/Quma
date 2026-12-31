#ifndef MINI_FAST_GDN_H
#define MINI_FAST_GDN_H
#include <immintrin.h>

// ggml-cpu.c, b13844. Single-token single-slot ZEN4 path. The score prefix
// remains live in the graph, the snapshot tail goes directly to cache_s_l*.
static bool mini_fast_shape(const struct ggml_tensor *x, int n0, int n1, int n2) {
    return x && x->data && x->type == GGML_TYPE_F32 && x->ne[0] == n0 && x->ne[1] == n1 && x->ne[2] == n2 &&
           x->ne[3] == 1 && ggml_is_contiguous(x);
}

// Require two uses of the GDN node: the score view and the state-tail view.
// Only the immediate cache copy may read that tail. No intervening compute.
static int mini_fast_skip(const struct ggml_cgraph *graph, int pos) {
    const struct ggml_tensor *node = graph->nodes[pos];
    if (!graph->use_counts || !ggml_node_has_n_uses(graph, pos, 2)) {
        return 0;
    }
    int tail = -1, copy = -1, scores = -1;
    for (int i = pos + 1; i < graph->n_nodes && i <= pos + 32; ++i) {
        const struct ggml_tensor *x = graph->nodes[i];
        if (x->op == GGML_OP_VIEW && x->view_src == node && x->src[0] == node) {
            if (x->view_offs == 4096 * sizeof(float) && mini_fast_shape(x, 128, 128, 32) &&
                x->data == (float *)node->data + 4096 && !(x->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_node_get_use_count(graph, i) == 1) {
                tail = i;
            } else if (x->view_offs == 0 && x->data == node->data && mini_fast_shape(x, 128, 32, 1)) {
                scores = i;
            } else {
                return 0;
            }
        } else if (copy < 0 && x->op != GGML_OP_VIEW && x->op != GGML_OP_RESHAPE && x->op != GGML_OP_NONE &&
                   x->op != GGML_OP_PERMUTE && x->op != GGML_OP_TRANSPOSE) {
            const struct ggml_tensor *dest = x->src[1];
            if (x->op != GGML_OP_CPY || !(x->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                (x->flags & GGML_TENSOR_FLAG_OUTPUT) || tail < 0 || x->src[0] != graph->nodes[tail] ||
                !mini_fast_shape(dest, 524288, 1, 1) || dest->op != GGML_OP_VIEW ||
                dest->nb[1] != 524288 * sizeof(float) || dest->data != node->src[5]->data ||
                x->data != dest->data || !mini_fast_shape(x, 524288, 1, 1)) {
                return 0;
            }
            copy = i;
        }
        if (copy >= 0 && scores >= 0) {
            return copy - pos;
        }
    }
    return 0;
}

// Match ggml_vec_dot_f32: four independent 16-lane FMA accumulators,
// add (0+2) + (1+3), then the AVX512 horizontal reduction.
static inline float mini_dot128(const __m512 *row, const __m512 *x) {
    __m512 acc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const __m512 a = _mm512_fmadd_ps(row[i], x[i], _mm512_setzero_ps());
        acc[i] = _mm512_fmadd_ps(row[4 + i], x[4 + i], a);
    }
    const __m512 even = _mm512_add_ps(acc[0], acc[2]);
    const __m512 odd = _mm512_add_ps(acc[1], acc[3]);
    return _mm512_reduce_add_ps(_mm512_add_ps(even, odd));
}

static void mini_fast_head(const float *q, const float *k, const float *v, float g, float beta, float *state,
                           float *scores) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    const __m512 decay = _mm512_set1_ps(expf(g));
    const float scale = 1.0f / sqrtf(128.0f);
    __m512 query[8], key[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        key[i] = _mm512_loadu_ps(k + i * 16);
        query[i] = _mm512_loadu_ps(q + i * 16);
    }
    for (int j = 0; j < 128; j++) {
        float *p = state + j * 128;
        __m512 row[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            row[i] = _mm512_mul_ps(_mm512_loadu_ps(p + i * 16), decay);
        }
        const __m512 delta = _mm512_set1_ps((v[j] - mini_dot128(row, key)) * beta);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            row[i] = _mm512_fmadd_ps(key[i], delta, row[i]);
            _mm512_storeu_ps(p + i * 16, row[i]);
        }
        scores[j] = mini_dot128(row, query) * scale;
    }
}

static int mini_fast_gdn(const struct ggml_cgraph *cgraph, int node_n, const struct ggml_compute_params *params) {
    if (params->use_ref) {
        return 0;
    }
    struct ggml_tensor *node = cgraph->nodes[node_n];
    if (node->op != GGML_OP_GATED_DELTA_NET || node->src[6] || ggml_get_op_params_i32(node, 0) != 1 ||
        !mini_fast_shape(node, 4096, 129, 1) || !mini_fast_shape(node->src[0], 128, 16, 1) ||
        !mini_fast_shape(node->src[1], 128, 16, 1) || !mini_fast_shape(node->src[2], 128, 32, 1) ||
        !mini_fast_shape(node->src[3], 1, 32, 1) || !mini_fast_shape(node->src[4], 1, 32, 1) ||
        !mini_fast_shape(node->src[5], 128, 128, 32)) {
        return 0;
    }
    const int skip = mini_fast_skip(cgraph, node_n);
    if (!skip) {
        return 0;
    }
    // Only the immediately following, confirmed cache copy can mutate state.
    for (int i = 0; i < 5; ++i) {
        if (mini_overlaps(node->src[5], node->src[i]) || mini_overlaps(node, node->src[i])) {
            return 0;
        }
    }
    if (mini_overlaps(node, node->src[5])) {
        return 0;
    }
    if (mini_verify) {
        // Use the unconsumed snapshot tail of this node as the reference.
        // The original recurrence reads src[5] and writes only to node->data.
        ggml_compute_forward_gated_delta_net(params, node);
        ggml_barrier(params->threadpool);
    }
    const float *q = node->src[0]->data, *k = node->src[1]->data, *v = node->src[2]->data;
    const float *g = node->src[3]->data, *beta = node->src[4]->data;
    float *state = node->src[5]->data, *scores = node->data;
    for (int h = params->ith; h < 32; h += params->nth) {
        const int qpos = (h % 16) * 128;
        float checked[128];
        float *result = mini_verify ? checked : scores + h * 128;
        mini_fast_head(q + qpos, k + qpos, v + h * 128, g[h], beta[h], state + h * 16384, result);
        if (mini_verify) {
            GGML_ASSERT(!memcmp(checked, scores + h * 128, 128 * sizeof(float)));
            GGML_ASSERT(!memcmp(state + h * 16384, scores + 4096 + h * 16384, 16384 * sizeof(float)));
        }
    }
    if (mini_verify && !params->ith) {
        fprintf(stderr, "[MiniCPM] verified GDN %s\n", node->src[5]->name);
    }
    return skip;
}
#endif
