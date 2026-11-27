#include "bonsai_vision.h"
#include "kernel_types.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

enum { layers = 27, dim = bonsai_vision_width, hidden = 4304, merge = 4 * dim };

typedef struct {
    hipModule_t module;
    hipFunction_t patch, norm, bias, rope, attention, q8, f16;
    const uint8_t *host, *device;
    const Gguf *g;
    float epsilon;
} Vision;

static const Tensor *tensor(const Vision *v, int layer, const char *suffix, int type, int rank,
                            uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    char name[96];
    if (layer < 0) snprintf(name, sizeof name, "%s", suffix);
    else snprintf(name, sizeof name, "v.blk.%d.%s", layer, suffix);
    const Tensor *t = gguf_tensor(v->g, name);
    const uint64_t shape[] = {a, b, c, d};
    if (t->type != (unsigned)type || t->rank != (unsigned)rank) fail("Unexpected vision tensor %s", name);
    for (int i = 0; i < rank; ++i)
        if (t->shape[i] != shape[i]) fail("Unexpected shape for vision tensor %s", name);
    return t;
}

static const uint8_t *device_tensor(const Vision *v, const Tensor *t) {
    return v->device + (t->data - v->host);
}

static void launch(hipFunction_t fn, int x, int y, int threads, void **args) {
    HIP(hipModuleLaunchKernel(fn, x, y, 1, threads, 1, 1, 0, nullptr, args, nullptr));
}

static void norm(const Vision *v, float *out, const float *x, int layer,
                 const char *weight, const char *bias, int count) {
    int cols = dim;
    const uint8_t *w = device_tensor(v, tensor(v, layer, weight, 0, 1, cols, 0, 0, 0));
    const uint8_t *b = device_tensor(v, tensor(v, layer, bias, 0, 1, cols, 0, 0, 0));
    float epsilon = v->epsilon;
    launch(v->norm, count, 1, 128, (void *[]){&out, &x, &w, &b, &cols, &epsilon});
}

static void project(const Vision *v, float *out, const float *x, int layer, const char *weight, const char *bias,
                    int type, int cols, int rows, int count, bool gelu, const float *skip) {
    const Tensor *t = tensor(v, layer, weight, type, 2, cols, rows, 0, 0);
    Matrix m = {.data = device_tensor(v, t), .cols = cols, .rows = rows, .type = type, .stride = t->row_bytes};
    const int *ids = nullptr;
    int stride = 1;
    launch(type == 8 ? v->q8 : v->f16, (rows + 31) / 32, (count + 31) / 32, 64,
           (void *[]){&m, &x, &out, &count, &ids, &ids, &stride});
    const uint8_t *b = device_tensor(v, tensor(v, layer, bias, 0, 1, rows, 0, 0, 0));
    int elements = rows * count;
    launch(v->bias, (elements + 127) / 128, 1, 128,
           (void *[]){&out, &b, &skip, &rows, &elements, &gelu});
}

static void *gpu(size_t bytes) {
    void *p;
    HIP(hipMalloc(&p, bytes));
    return p;
}

float *bonsai_vision_encode(const Gguf *g, const BonsaiImage *image, const char *kernels) {
    if (!g->tensor_count || !image->rgb || image->width < 2 * bonsai_patch || image->height < 2 * bonsai_patch ||
        image->width % (2 * bonsai_patch) || image->height % (2 * bonsai_patch) ||
        gguf_u32(g, "clip.vision.embedding_length") != dim ||
        gguf_u32(g, "clip.vision.block_count") != layers ||
        gguf_u32(g, "clip.vision.projection_dim") != bonsai_width ||
        gguf_u32(g, "clip.vision.attention.head_count") != bonsai_vision_heads ||
        gguf_u32(g, "clip.vision.feed_forward_length") != hidden || !gguf_bool(g, "clip.use_gelu"))
        fail("Unsupported Bonsai vision configuration");
    GgufArray deep = gguf_array(g, "clip.vision.is_deepstack_layers", 7);
    if (deep.count != layers) fail("Invalid vision layer flags");
    while (deep.count)
        if (gguf_array_bool(&deep)) fail("Unsupported Bonsai deepstack layer");
    Vision v = {.g = g, .epsilon = gguf_f32(g, "clip.vision.attention.layer_norm_epsilon")};
    if (!isfinite(v.epsilon) || v.epsilon <= 0) fail("Invalid Bonsai vision LayerNorm epsilon");
    HIP(hipModuleLoad(&v.module, kernels));
#define GET(member, name) HIP(hipModuleGetFunction(&v.member, v.module, #name))
    GET(patch, bonsai_vision_patch);
    GET(norm, bonsai_vision_norm);
    GET(bias, bonsai_vision_bias);
    GET(rope, bonsai_vision_rope);
    GET(attention, bonsai_vision_attention);
    GET(q8, tiled_8);
    GET(f16, tiled_1);
#undef GET

    const uint8_t *end = g->data;
    v.host = g->data + g->size;
    for (size_t i = 0; i < g->tensor_count; ++i) {
        const Tensor *t = &g->tensors[i];
        if (t->data < v.host) v.host = t->data;
        if (t->data + t->bytes > end) end = t->data + t->bytes;
    }
    size_t weight_bytes = end - v.host;
    void *weights = gpu(weight_bytes);
    HIP(hipMemcpy(weights, v.host, weight_bytes, hipMemcpyHostToDevice));
    v.device = weights;

    int w = image->width, h = image->height, nx = w / bonsai_patch;
    int patches = nx * (h / bonsai_patch), merged = patches / 4;
    size_t image_bytes = (size_t)w * h * 3 * sizeof(float);
    float *rgb = gpu(image_bytes);
    HIP(hipMemcpy(rgb, image->rgb, image_bytes, hipMemcpyHostToDevice));
    size_t activations = (size_t)patches * dim;
    float *scratch = gpu(((size_t)patches * (6 * dim + hidden)) * sizeof(float));
    float *x = scratch, *n = x + activations, *qkv = n + activations;
    float *temp = qkv + 3 * activations, *up = temp + activations;
    const uint8_t *w0 = device_tensor(&v, tensor(&v, -1, "v.patch_embd.weight", 0, 4, bonsai_patch, bonsai_patch, 3, dim));
    const uint8_t *w1 = device_tensor(&v, tensor(&v, -1, "v.patch_embd.weight.1", 0, 4, bonsai_patch, bonsai_patch, 3, dim));
    const uint8_t *bias = device_tensor(&v, tensor(&v, -1, "v.patch_embd.bias", 0, 1, dim, 0, 0, 0));
    const uint8_t *pos = device_tensor(&v, tensor(&v, -1, "v.position_embd.weight", 0, 2, dim,
                                               bonsai_vision_pos_side * bonsai_vision_pos_side, 0, 0));
    launch(v.patch, dim / 4, patches, 128, (void *[]){&x, &rgb, &w, &h, &w0, &w1, &bias, &pos});

    for (int i = 0; i < layers; ++i) {
        norm(&v, n, x, i, "ln1.weight", "ln1.bias", patches);
        project(&v, qkv, n, i, "attn_qkv.weight", "attn_qkv.bias", 8, dim, 3 * dim, patches, false, nullptr);
        launch(v.rope, 2 * bonsai_vision_heads, patches, bonsai_vision_head / 2, (void *[]){&qkv, &nx});
        launch(v.attention, bonsai_vision_heads, patches, wave, (void *[]){&n, &qkv, &patches});
        project(&v, temp, n, i, "attn_out.weight", "attn_out.bias", 8, dim, dim, patches, false, x);
        norm(&v, n, temp, i, "ln2.weight", "ln2.bias", patches);
        project(&v, up, n, i, "ffn_up.weight", "ffn_up.bias", 8, dim, hidden, patches, true, nullptr);
        project(&v, x, up, i, "ffn_down.weight", "ffn_down.bias", 1, hidden, dim, patches, false, temp);
    }
    norm(&v, n, x, -1, "v.post_ln.weight", "v.post_ln.bias", patches);
    project(&v, up, n, -1, "mm.0.weight", "mm.0.bias", 8, merge, merge, merged, true, nullptr);
    float *out = gpu((size_t)merged * bonsai_width * sizeof(float));
    project(&v, out, up, -1, "mm.2.weight", "mm.2.bias", 8, merge, bonsai_width, merged, false, nullptr);
    HIP(hipDeviceSynchronize());
    HIP(hipFree(scratch));
    HIP(hipFree(rgb));
    HIP(hipFree(weights));
    HIP(hipModuleUnload(v.module));
    return out;
}

void bonsai_image_release(float *device) {
    HIP(hipFree(device));
}
