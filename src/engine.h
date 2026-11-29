#ifndef INK_ENGINE_H
#define INK_ENGINE_H

#include "gguf.h"

typedef struct Engine Engine;

typedef struct {
    const char *kernels, *profile, *record_experts;
    int context, batch;
    bool gpu_kv, adaptive_kv, blas_prefill, q8_kv, tuned_serve;
} EngineOptions;

Engine *engine_open(const Gguf *model, EngineOptions opt);
bool engine_prepare_decode(Engine *e, int tokens);
bool engine_decode_needs_migration(const Engine *e, int tokens);
void engine_reset(Engine *e);
void engine_profile_window(Engine *e, const char *phase, int start, int count);
void engine_close(Engine *e);
int engine_position(const Engine *e);
int engine_vocab(const Engine *e);
int engine_global_kv_device_tokens(const Engine *e);
void engine_submit(Engine *e, const int *tokens, int count, float *logits);
#endif
