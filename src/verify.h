#ifndef INK_VERIFY_H
#define INK_VERIFY_H

#include "gguf.h"

void verify_inference(const Gguf *model, const char *kernels);
void verify_quant(const Gguf *model, const char *kernels);

#endif
