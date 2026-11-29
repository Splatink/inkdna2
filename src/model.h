#ifndef INK_MODEL_H
#define INK_MODEL_H

#include "common.h"

typedef bool (*ModelProgress)(void *context, const char *phase, uint64_t received, uint64_t total);

// The caller owns the returned path. A null callback reports progress on stderr.
char *default_model_path(ModelProgress progress, void *context);

#endif
