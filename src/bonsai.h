#ifndef INK_BONSAI_H
#define INK_BONSAI_H

#include "gguf.h"
#include "kernel_types.h"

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
typedef struct {
    void *storage;
    size_t bytes;
    BonsaiLayer layer;
    Matrix combine, embedding_norm, hidden_norm, output_norm;
} BonsaiMtpWeights;

BonsaiMtpWeights *bonsai_mtp_weights_open(const Gguf *model);
void bonsai_mtp_weights_close(BonsaiMtpWeights *weights);

typedef struct BonsaiMtp BonsaiMtp;
BonsaiMtp *bonsai_mtp_open(const Gguf *model, const char *kernels, int context, bool q4);
// Input rows and the borrowed, normalized output row live on the GPU.
const float *bonsai_mtp_step(BonsaiMtp *draft, const float *embedding, const float *hidden, int rope_position);
void bonsai_mtp_append(BonsaiMtp *draft, const float *embedding, const float *hidden, int rope_position);
void bonsai_mtp_rewind(BonsaiMtp *draft, int position);
void bonsai_mtp_close(BonsaiMtp *draft);

typedef struct Bonsai Bonsai;
Bonsai *bonsai_open(const Gguf *model, const char *kernels, int context, int batch, bool q4, bool blas);
void bonsai_enable_mtp(Bonsai *engine, const Gguf *model, const char *kernels);
void bonsai_mtp_sync(Bonsai *engine, const int *tokens, int count);
int bonsai_mtp_propose(Bonsai *engine, int token, float *logits);
void bonsai_submit(Bonsai *engine, const int *tokens, int count, float *logits);
// Writes count vocabulary rows and saves the recurrent state after keep rows.
void bonsai_verify_candidates(Bonsai *engine, const int *tokens, int count, int keep, float *logits);
void bonsai_reject_candidates(Bonsai *engine);
const float *bonsai_hidden_row(const Bonsai *engine, int row);
void bonsai_submit_image(Bonsai *engine, const float *device, int width, int height);
int bonsai_position(const Bonsai *engine);
void bonsai_close(Bonsai *engine);

#endif
