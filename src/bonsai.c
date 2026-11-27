#include "bonsai.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

typedef struct {
    Matrix *matrix;
    const Tensor *tensor;
    size_t offset;
} Binding;

typedef struct {
    const Gguf *model;
    uint8_t *rotation;
    Binding bindings[bonsai_layers * 14 + 3];
    size_t count, bytes;
} Layout;

static size_t reserve(Layout *layout, size_t bytes) {
    // All accepted tensor dimensions and row layouts are fixed above.
    size_t offset = (layout->bytes + 255) & ~(size_t)255;
    layout->bytes = offset + bytes;
    return offset;
}

static void bind(Layout *layout, Matrix *matrix, int layer, const char *key,
                 int type, int columns, int rows, unsigned rotation) {
    char name[96];
    if (layer >= 0) snprintf(name, sizeof name, "blk.%d.%s", layer, key);
    else snprintf(name, sizeof name, "%s", key);
    const Tensor *tensor = gguf_tensor(layout->model, name);
    if (tensor->type != (unsigned)type || tensor->rank != (rows ? 2u : 1u) ||
        tensor->shape[0] != (uint64_t)columns || (rows && tensor->shape[1] != (uint64_t)rows))
        fail("Unexpected Bonsai tensor layout for %s", name);
    if (layout->rotation[tensor - layout->model->tensors] != rotation)
        fail("Unexpected Bonsai rotation for %s", name);
    if (layout->count == sizeof layout->bindings / sizeof *layout->bindings)
        fail("Bonsai tensor binding table exhausted");
    layout->bindings[layout->count++] = (Binding){matrix, tensor, reserve(layout, tensor->bytes)};
    *matrix = (Matrix){.cols = columns, .rows = rows ? rows : 1, .type = type, .stride = tensor->row_bytes};
}

static void read_rotations(Layout *layout, const char *key, unsigned rotation, size_t expected) {
    const Gguf *g = layout->model;
    GgufArray names = gguf_array(g, key, 8);
    if (names.count != expected) fail("Unexpected number of names in %s", key);
    while (names.count) {
        Text name = gguf_array_text(&names);
        for (size_t i = 0;; ++i) {
            if (i == g->tensor_count) fail("Missing Bonsai rotation tensor %.*s", (int)name.size, name.data);
            Text candidate = g->tensors[i].name;
            if (candidate.size != name.size || memcmp(candidate.data, name.data, name.size)) continue;
            if (layout->rotation[i]) fail("Duplicate Bonsai rotation tensor %.*s", (int)name.size, name.data);
            layout->rotation[i] = rotation;
            break;
        }
    }
}

static void validate(const Gguf *g) {
    if (!text_equal(gguf_text(g, "general.architecture"), "qwen35"))
        fail("Expected a qwen35 Bonsai checkpoint");
    static const struct { const char *key; uint32_t value; } fields[] = {
        {"qwen35.block_count", bonsai_layers + 1}, {"qwen35.nextn_predict_layers", 1},
        {"qwen35.embedding_length", bonsai_width}, {"qwen35.feed_forward_length", bonsai_ffn},
        {"qwen35.attention.head_count", bonsai_heads}, {"qwen35.attention.head_count_kv", bonsai_kv_heads},
        {"qwen35.attention.key_length", bonsai_head}, {"qwen35.attention.value_length", bonsai_head},
        {"qwen35.rope.dimension_count", bonsai_rope}, {"qwen35.full_attention_interval", bonsai_full_interval},
        {"qwen35.ssm.conv_kernel", bonsai_conv}, {"qwen35.ssm.state_size", bonsai_state},
        {"qwen35.ssm.group_count", bonsai_key_groups}, {"qwen35.ssm.time_step_rank", bonsai_value_heads},
        {"qwen35.ssm.inner_size", bonsai_value}, {"prism.hadamard.version", 1},
        {"prism.hadamard.block_size", bonsai_rotation_size},
    };
    for (size_t i = 0; i < sizeof fields / sizeof *fields; ++i)
        if (gguf_u32(g, fields[i].key) != fields[i].value)
            fail("Unsupported Bonsai metadata value for %s", fields[i].key);
    if (!text_equal(gguf_text(g, "prism.hadamard.transform"), "normalized-sylvester-walsh-hadamard") ||
        !text_equal(gguf_text(g, "prism.hadamard.axis"), "input-last-dimension") ||
        !text_equal(gguf_text(g, "prism.hadamard.sign_mode"), "explicit") ||
        !gguf_bool(g, "prism.hadamard.gdn_v_grouped"))
        fail("Unsupported Bonsai Hadamard configuration");
}

BonsaiWeights *bonsai_weights_open(const Gguf *g) {
    validate(g);
    BonsaiWeights *w = allocate(1, sizeof *w);
    w->epsilon = gguf_f32(g, "qwen35.attention.layer_norm_rms_epsilon");
    w->rope_base = gguf_f32(g, "qwen35.rope.freq_base");
    if (!isfinite(w->epsilon) || w->epsilon <= 0 || !isfinite(w->rope_base) || w->rope_base <= 0)
        fail("Invalid Bonsai RMS epsilon or RoPE base");

    enum { forward = 1, inverse = 2, ptq = 143 };
    Layout layout = {.model = g, .rotation = allocate(g->tensor_count, 1)};
    read_rotations(&layout, "prism.hadamard.weight_names",
                   forward, 1 + bonsai_layers * 6 + bonsai_layers / bonsai_full_interval);
    read_rotations(&layout, "prism.hadamard.inverse_weight_names", inverse, 1);
    bind(&layout, &w->embedding, -1, "token_embd.weight", ptq, bonsai_width, bonsai_vocab, inverse);
    bind(&layout, &w->output, -1, "output.weight", ptq, bonsai_width, bonsai_vocab, forward);
    bind(&layout, &w->norm, -1, "output_norm.weight", 0, bonsai_width, 0, 0);
    for (int i = 0; i < bonsai_layers; ++i) {
        BonsaiLayer *layer = &w->layers[i];
#define BIND(member, name, type, cols, rows, rotation) \
        bind(&layout, &layer->member, i, name, type, cols, rows, rotation)
        BIND(norm, "attn_norm.weight", 0, bonsai_width, 0, 0);
        BIND(post_norm, "post_attention_norm.weight", 0, bonsai_width, 0, 0);
        BIND(gate, "ffn_gate.weight", ptq, bonsai_width, bonsai_ffn, forward);
        BIND(up, "ffn_up.weight", ptq, bonsai_width, bonsai_ffn, forward);
        BIND(down, "ffn_down.weight", ptq, bonsai_ffn, bonsai_width, forward);
        if ((i + 1) % bonsai_full_interval == 0) {
            BIND(full.q, "attn_q.weight", ptq, bonsai_width, 2 * bonsai_heads * bonsai_head, forward);
            BIND(full.k, "attn_k.weight", ptq, bonsai_width, bonsai_kv_heads * bonsai_head, forward);
            BIND(full.v, "attn_v.weight", ptq, bonsai_width, bonsai_kv_heads * bonsai_head, forward);
            BIND(full.out, "attn_output.weight", ptq, bonsai_heads * bonsai_head, bonsai_width, forward);
            BIND(full.q_norm, "attn_q_norm.weight", 0, bonsai_head, 0, 0);
            BIND(full.k_norm, "attn_k_norm.weight", 0, bonsai_head, 0, 0);
        } else {
            BIND(delta.qkv, "attn_qkv.weight", ptq, bonsai_width, bonsai_qkv, forward);
            BIND(delta.z, "attn_gate.weight", ptq, bonsai_width, bonsai_value, forward);
            BIND(delta.out, "ssm_out.weight", ptq, bonsai_value, bonsai_width, forward);
            BIND(delta.alpha, "ssm_alpha.weight", 0, bonsai_width, bonsai_value_heads, 0);
            BIND(delta.beta, "ssm_beta.weight", 0, bonsai_width, bonsai_value_heads, 0);
            BIND(delta.a, "ssm_a", 0, bonsai_value_heads, 0, 0);
            BIND(delta.dt, "ssm_dt.bias", 0, bonsai_value_heads, 0, 0);
            BIND(delta.conv, "ssm_conv1d.weight", 0, bonsai_conv, bonsai_qkv, 0);
            BIND(delta.norm, "ssm_norm.weight", 0, bonsai_state, 0, 0);
        }
#undef BIND
    }
    free(layout.rotation);

    GgufArray widths = gguf_array(g, "prism.hadamard.sign_widths", 5);
    GgufArray values = gguf_array(g, "prism.hadamard.sign_values", 5);
    enum { sign_count = bonsai_width + bonsai_value + bonsai_ffn };
    if (widths.count != 3 || values.count != sign_count) fail("Unexpected Bonsai sign table size");
    float signs[sign_count];
    const unsigned sign_widths[] = {bonsai_width, bonsai_value, bonsai_ffn};
    const float **targets[] = {&w->signs_width, &w->signs_value, &w->signs_ffn};
    size_t starts[3];
    size_t at = 0;
    for (size_t i = 0; i < 3; ++i) {
        if (gguf_array_u32(&widths) != sign_widths[i]) fail("Unexpected Bonsai sign width");
        starts[i] = at;
        for (unsigned j = 0; j < sign_widths[i]; ++j) {
            uint32_t sign = gguf_array_u32(&values);
            if (sign != 1 && sign != UINT32_MAX) fail("Invalid Bonsai Hadamard sign value");
            signs[at++] = sign == 1 ? 1.0f : -1.0f;
        }
    }

    size_t sign_offset = reserve(&layout, sizeof signs);
    w->bytes = layout.bytes;
    HIP(hipMalloc(&w->storage, w->bytes));
    uint8_t *base = w->storage;
    for (size_t i = 0; i < layout.count; ++i) {
        Binding *b = &layout.bindings[i];
        HIP(hipMemcpy(base + b->offset, b->tensor->data, b->tensor->bytes, hipMemcpyHostToDevice));
        b->matrix->data = base + b->offset;
    }
    float *device_signs = (float *)(base + sign_offset);
    HIP(hipMemcpy(device_signs, signs, sizeof signs, hipMemcpyHostToDevice));
    for (size_t i = 0; i < 3; ++i) *targets[i] = device_signs + starts[i];
    return w;
}

void bonsai_weights_close(BonsaiWeights *w) {
    HIP(hipFree(w->storage));
    free(w);
}
