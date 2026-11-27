#include "bonsai.h"
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(const Gguf *g, const char *name, Matrix m) {
    const Tensor *t = gguf_tensor(g, name);
    size_t offset = t->bytes - t->row_bytes;
    void *host = allocate(1, t->row_bytes);
    hipPointerAttribute_t attributes;
    if (hipPointerGetAttributes(&attributes, m.data) != hipSuccess ||
        attributes.type != hipMemoryTypeDevice ||
        hipMemcpy(host, m.data + offset, t->row_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        memcmp(host, t->data + offset, t->row_bytes)) fail("GPU tensor mismatch for %s", name);
    free(host);
}

int main(int argc, char **argv) {
    if (argc != 2) fail("Usage: verify_bonsai_weights MODEL");
    Gguf g = gguf_open(argv[1]);
    size_t before, after, total;
    if (hipMemGetInfo(&before, &total) != hipSuccess) fail("hipMemGetInfo");
    BonsaiWeights *w = bonsai_weights_open(&g);
    if (hipMemGetInfo(&after, &total) != hipSuccess) fail("hipMemGetInfo");
    check(&g, "token_embd.weight", w->embedding);
    check(&g, "output.weight", w->output);
    check(&g, "blk.0.attn_qkv.weight", w->layers[0].delta.qkv);
    check(&g, "blk.3.attn_q.weight", w->layers[3].full.q);
    check(&g, "blk.62.ssm_out.weight", w->layers[62].delta.out);
    check(&g, "blk.63.ffn_down.weight", w->layers[63].down);
    GgufArray signs = gguf_array(&g, "prism.hadamard.sign_values", 5);
    float host[bonsai_ffn];
    const float *vectors[] = {w->signs_width, w->signs_value, w->signs_ffn};
    const int widths[] = {bonsai_width, bonsai_value, bonsai_ffn};
    for (int v = 0; v < 3; ++v) {
        if (hipMemcpy(host, vectors[v], widths[v] * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
            fail("Cannot read signs");
        for (int i = 0; i < widths[v]; ++i)
            if (host[i] != (gguf_array_u32(&signs) == 1 ? 1.0f : -1.0f)) fail("GPU sign mismatch");
    }
    printf("Bonsai packed text weights and signs: %zu bytes requested, %zu bytes VRAM delta\n", w->bytes, before - after);
    gguf_close(&g);
    bonsai_weights_close(w);
}
