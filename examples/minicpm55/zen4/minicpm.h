// Included by the generated b13844 ggml-cpu.c for the Zen 4 backend only.
#pragma once

#include "q3.h"

// ggml_cpu_init() holds the ggml lock and runs this once per backend.
// Other CPU variants continue to use the stock runtime's modules.
static bool mini_enabled, mini_local_q8, mini_verify;

static bool mini_flag(const char *name) {
    const char *value = getenv(name);
    return value && !strcmp(value, "1");
}

static void mini_init(void) {
    mini_enabled = mini_flag("MINICPM_KERNEL");
    mini_local_q8 = mini_enabled && mini_flag("MINICPM_LOCAL_Q8");
    mini_verify = mini_enabled && mini_flag("MINICPM_VERIFY");
    if (mini_enabled) {
        fprintf(stderr, "[MiniCPM] Zen4 local_q8=%d verify=%d\n", mini_local_q8, mini_verify);
    }
}

static bool mini_overlaps(const struct ggml_tensor *d, const struct ggml_tensor *x) {
    const uintptr_t a = (uintptr_t)d->data, b = (uintptr_t)x->data;
    return a < b + ggml_nbytes(x) && b < a + ggml_nbytes(d);
}

#include "moe.h"
#include "prefill.h"
#include "gdn.h"
