#ifndef INK_SERVER_H
#define INK_SERVER_H

#include "engine.h"
#include "tokenizer.h"
#include "tui.h"

typedef struct {
    const char *kernels, *effort, *profile, *record_experts;
    int context, batch, max_tokens;
    float temperature;
    unsigned seed;
    bool gpu_kv, adaptive_kv, blas_prefill, q8_kv, localhost_only;
} ServerOptions;

void server_run(const Gguf *model, Tokenizer *tokenizer, Tui *tui, ServerOptions options);

#endif
