#ifndef INK_ENGINE_H
#define INK_ENGINE_H

#include "gguf.h"

typedef struct Engine Engine;

Engine *engine_open(const Gguf *model, const char *kernels, int context, int batch, bool gpu_kv,
                    bool adaptive_kv, bool blas_prefill, bool q8_kv, const char *profile,
                    const char *record_experts);
bool engine_prepare_decode(Engine *e, int tokens);
bool engine_decode_needs_migration(const Engine *e, int tokens);
void engine_reset(Engine *e);
void engine_profile_window(Engine *e, const char *phase, int start, int count);
void engine_close(Engine *e);
int engine_position(const Engine *e);
int engine_vocab(const Engine *e);
void engine_submit(Engine *e, const int *tokens, int count, float *logits);
#endif
