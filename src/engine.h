#ifndef INK_ENGINE_H
#define INK_ENGINE_H
#include "gguf.h"

typedef struct Engine Engine;

Engine *engine_open(const Gguf *model, const char *kernels, int context, int batch, bool gpu_kv);
void engine_close(Engine *e);
int engine_position(const Engine *e);
int engine_vocab(const Engine *e);
void engine_submit(Engine *e, const int *tokens, int count, float *logits);
#endif
