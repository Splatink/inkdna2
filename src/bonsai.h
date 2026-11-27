#ifndef INK_BONSAI_H
#define INK_BONSAI_H

#include "gguf.h"
#include "kernel_types.h"

enum {
    bonsai_layers = 64, bonsai_width = 5120, bonsai_ffn = 17408, bonsai_vocab = 248320,
    bonsai_heads = 24, bonsai_kv_heads = 4, bonsai_head = 256, bonsai_rope = 64,
    bonsai_full_interval = 4, bonsai_conv = 4, bonsai_state = 128,
    bonsai_key_groups = 16, bonsai_value_heads = 48,
    bonsai_value = bonsai_state * bonsai_value_heads,
    bonsai_qkv = bonsai_value + 2 * bonsai_state * bonsai_key_groups
};

typedef struct {
    Matrix norm, post_norm, gate, up, down;
    union {
        struct { Matrix q, k, v, out, q_norm, k_norm; } full;
        struct { Matrix qkv, z, alpha, beta, a, dt, conv, norm, out; } delta;
    };
} BonsaiLayer;

typedef struct {
    void *storage;
    size_t bytes;
    float epsilon, rope_base;
    const float *signs_width, *signs_value, *signs_ffn;
    Matrix embedding, output, norm;
    BonsaiLayer layers[bonsai_layers];
} BonsaiWeights;

BonsaiWeights *bonsai_weights_open(const Gguf *model);
void bonsai_weights_close(BonsaiWeights *weights);

#endif
