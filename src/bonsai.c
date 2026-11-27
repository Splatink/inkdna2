#include "bonsai.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef INK_ROCBLAS
#include <rocblas/rocblas.h>
#define BLAS(call) do { \
    rocblas_status status = (call); \
    if (status != rocblas_status_success) fail("%s: rocBLAS status %d", #call, status); \
} while (0)
#endif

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

enum { rotation_forward = 1, rotation_inverse = 2, ptq = 143, q4_weight = 2 };

static void init_layout(Layout *layout, const Gguf *g) {
    layout->model = g;
    layout->rotation = allocate(g->tensor_count, 1);
    read_rotations(layout, "prism.hadamard.weight_names", rotation_forward,
                   1 + bonsai_layers * 6 + bonsai_layers / bonsai_full_interval);
    read_rotations(layout, "prism.hadamard.inverse_weight_names", rotation_inverse, 1);
}

static void *upload_layout(Layout *layout) {
    uint8_t *base;
    HIP(hipMalloc((void **)&base, layout->bytes));
    for (size_t i = 0; i < layout->count; ++i) {
        Binding *b = &layout->bindings[i];
        HIP(hipMemcpy(base + b->offset, b->tensor->data, b->tensor->bytes, hipMemcpyHostToDevice));
        b->matrix->data = base + b->offset;
    }
    free(layout->rotation);
    return base;
}

static void bind_feed_forward(Layout *layout, BonsaiLayer *layer, int index, int type, unsigned rotation) {
    bind(layout, &layer->norm, index, "attn_norm.weight", 0, bonsai_width, 0, 0);
    bind(layout, &layer->post_norm, index, "post_attention_norm.weight", 0, bonsai_width, 0, 0);
    bind(layout, &layer->gate, index, "ffn_gate.weight", type, bonsai_width, bonsai_ffn, rotation);
    bind(layout, &layer->up, index, "ffn_up.weight", type, bonsai_width, bonsai_ffn, rotation);
    bind(layout, &layer->down, index, "ffn_down.weight", type, bonsai_ffn, bonsai_width, rotation);
}

static void bind_full_attention(Layout *layout, BonsaiLayer *layer, int index, int type, unsigned rotation) {
    bind(layout, &layer->full.q, index, "attn_q.weight", type, bonsai_width, 2 * bonsai_heads * bonsai_head, rotation);
    bind(layout, &layer->full.k, index, "attn_k.weight", type, bonsai_width, bonsai_kv_heads * bonsai_head, rotation);
    bind(layout, &layer->full.v, index, "attn_v.weight", type, bonsai_width, bonsai_kv_heads * bonsai_head, rotation);
    bind(layout, &layer->full.out, index, "attn_output.weight", type, bonsai_heads * bonsai_head, bonsai_width, rotation);
    bind(layout, &layer->full.q_norm, index, "attn_q_norm.weight", 0, bonsai_head, 0, 0);
    bind(layout, &layer->full.k_norm, index, "attn_k_norm.weight", 0, bonsai_head, 0, 0);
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
    GgufArray rope = gguf_array(g, "qwen35.rope.dimension_sections", 5);
    if (rope.count != 4 || gguf_array_u32(&rope) != 11 || gguf_array_u32(&rope) != 11 ||
        gguf_array_u32(&rope) != 10 || gguf_array_u32(&rope) != 0)
        fail("Unsupported Bonsai M-RoPE sections");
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

    Layout layout = {};
    init_layout(&layout, g);
    bind(&layout, &w->embedding, -1, "token_embd.weight", ptq, bonsai_width, bonsai_vocab, rotation_inverse);
    bind(&layout, &w->output, -1, "output.weight", ptq, bonsai_width, bonsai_vocab, rotation_forward);
    bind(&layout, &w->norm, -1, "output_norm.weight", 0, bonsai_width, 0, 0);
    for (int i = 0; i < bonsai_layers; ++i) {
        BonsaiLayer *layer = &w->layers[i];
#define BIND(member, name, type, cols, rows, rotation) \
        bind(&layout, &layer->member, i, name, type, cols, rows, rotation)
        bind_feed_forward(&layout, layer, i, ptq, rotation_forward);
        if ((i + 1) % bonsai_full_interval == 0) {
            bind_full_attention(&layout, layer, i, ptq, rotation_forward);
        } else {
            BIND(delta.qkv, "attn_qkv.weight", ptq, bonsai_width, bonsai_qkv, rotation_forward);
            BIND(delta.z, "attn_gate.weight", ptq, bonsai_width, bonsai_value, rotation_forward);
            BIND(delta.out, "ssm_out.weight", ptq, bonsai_value, bonsai_width, rotation_forward);
            BIND(delta.alpha, "ssm_alpha.weight", 0, bonsai_width, bonsai_value_heads, 0);
            BIND(delta.beta, "ssm_beta.weight", 0, bonsai_width, bonsai_value_heads, 0);
            BIND(delta.a, "ssm_a", 0, bonsai_value_heads, 0, 0);
            BIND(delta.dt, "ssm_dt.bias", 0, bonsai_value_heads, 0, 0);
            BIND(delta.conv, "ssm_conv1d.weight", 0, bonsai_conv, bonsai_qkv, 0);
            BIND(delta.norm, "ssm_norm.weight", 0, bonsai_state, 0, 0);
        }
#undef BIND
    }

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
    w->storage = upload_layout(&layout);
    uint8_t *base = w->storage;
    float *device_signs = (float *)(base + sign_offset);
    HIP(hipMemcpy(device_signs, signs, sizeof signs, hipMemcpyHostToDevice));
    for (size_t i = 0; i < 3; ++i) *targets[i] = device_signs + starts[i];
    return w;
}

void bonsai_weights_close(BonsaiWeights *w) {
    HIP(hipFree(w->storage));
    free(w);
}

BonsaiMtpWeights *bonsai_mtp_weights_open(const Gguf *g) {
    validate(g);
    BonsaiMtpWeights *w = allocate(1, sizeof *w);
    Layout layout = {};
    init_layout(&layout, g);
    const int index = bonsai_layers;
    // The draft head uses Q4_0 matrices in the ordinary basis.
    bind_feed_forward(&layout, &w->layer, index, q4_weight, 0);
    bind_full_attention(&layout, &w->layer, index, q4_weight, 0);
    bind(&layout, &w->combine, index, "nextn.eh_proj.weight", q4_weight, 2 * bonsai_width, bonsai_width, 0);
    bind(&layout, &w->embedding_norm, index, "nextn.enorm.weight", 0, bonsai_width, 0, 0);
    bind(&layout, &w->hidden_norm, index, "nextn.hnorm.weight", 0, bonsai_width, 0, 0);
    bind(&layout, &w->output_norm, index, "nextn.shared_head_norm.weight", 0, bonsai_width, 0, 0);
    w->bytes = layout.bytes;
    w->storage = upload_layout(&layout);
    return w;
}

void bonsai_mtp_weights_close(BonsaiMtpWeights *w) {
    HIP(hipFree(w->storage));
    free(w);
}

#define BONSAI_KERNELS(X) \
    X(bonsai_embedding) X(bonsai_rotate) X(vector_143) X(vector_0) X(vector_2) X(tiled_143) X(tiled_0) X(tiled_2) X(norm) \
    X(bonsai_conv_step) X(bonsai_delta) X(bonsai_split_q) X(bonsai_rope_text) X(bonsai_rope_image) \
    X(bonsai_kv_store) X(bonsai_kv_store_q4) X(bonsai_attention) X(bonsai_attention_four) X(bonsai_attention_heads) X(bonsai_attention_merge) X(bonsai_swiglu) X(bonsai_residual)
#define ENUM(name) K_##name,
enum { BONSAI_KERNELS(ENUM) kernel_count };
#undef ENUM

enum {
    delta_layers = bonsai_layers - bonsai_layers / bonsai_full_interval,
    full_layers = bonsai_layers / bonsai_full_interval,
    history_stride = (bonsai_conv - 1) * bonsai_qkv,
    state_stride = bonsai_value_heads * bonsai_state * bonsai_state,
};

enum {
    profile_embedding, profile_projection, profile_delta, profile_attention,
    profile_ffn, profile_logits, profile_count,
    profile_marks = 4 * bonsai_layers + 3
};

typedef struct {
    hipEvent_t events[profile_marks];
    unsigned labels[profile_marks], used;
} BonsaiProfile;

struct Bonsai {
    BonsaiWeights *weights;
    BonsaiMtp *draft;
    float *pending_hidden;
    BonsaiProfile *profile;
#ifdef INK_ROCBLAS
    rocblas_handle blas;
    hipFunction_t unpack_half, half_input;
    uint16_t *half_weights, *half_x;
#endif
    hipModule_t module;
    hipFunction_t kernels[kernel_count];
    int context, position, rope_position, batch, last_count;
    int keep, saved_position, saved_rope_position;
    float *saved_history, *saved_state;
    float epsilon, rope_base;
    int *token;
    uint8_t *cache;
    size_t cache_span;
    bool q4;
    float *attention_parts;
    float *history, *state, *scratch;
    float *x, *n, *r, *p, *q, *k, *v, *gate, *up, *out;
};

static void *device_bytes(size_t bytes) {
    void *p;
    HIP(hipMalloc(&p, bytes));
    return p;
}

static void load_kernels(Bonsai *e, const char *kernels) {
    HIP(hipInit(0));
    HIP(hipModuleLoad(&e->module, kernels));
#define GET(name) HIP(hipModuleGetFunction(&e->kernels[K_##name], e->module, #name));
    BONSAI_KERNELS(GET)
#undef GET
}

static size_t allocate_attention(Bonsai *e, int layers) {
    const size_t head_bytes = e->q4 ? bonsai_head / 32 * 18 : bonsai_head * sizeof(uint16_t);
    e->cache_span = (size_t)e->context * bonsai_kv_heads * head_bytes;
    e->cache = device_bytes(2 * layers * e->cache_span);
    size_t tiles = (e->context + bonsai_attention_tile - 1) / bonsai_attention_tile;
    const size_t rows = e->batch < bonsai_attention_rows ? e->batch : bonsai_attention_rows;
    const size_t bytes = rows * tiles * bonsai_heads * bonsai_attention_record * sizeof(float);
    e->attention_parts = device_bytes(bytes);
    return bytes;
}

static size_t allocate_scratch(Bonsai *e) {
    const size_t bytes = ((size_t)9 * e->batch * bonsai_ffn + bonsai_vocab) * sizeof(float);
    e->scratch = device_bytes(bytes);
    float **buffers[] = {&e->x, &e->n, &e->r, &e->p, &e->q, &e->k, &e->v, &e->gate, &e->up, &e->out};
    for (size_t i = 0; i < sizeof buffers / sizeof *buffers; ++i)
        *buffers[i] = e->scratch + i * e->batch * bonsai_ffn;
    return bytes;
}

Bonsai *bonsai_open(const Gguf *g, const char *kernels, int context, int batch, bool q4, bool blas) {
#ifndef INK_ROCBLAS
    if (blas) fail("Build with INK_ROCBLAS=1 to use Bonsai rocBLAS prefill");
#endif
    if (context < 1 || (uint32_t)context > gguf_u32(g, "qwen35.context_length"))
        fail("Bonsai context is outside the checkpoint limit");
    if (batch < 1 || batch > 4096) fail("Bonsai batch must be between 1 and 4096");
    Bonsai *e = allocate(1, sizeof *e);
    e->context = context;
    e->q4 = q4;
    e->batch = batch;
    load_kernels(e, kernels);
    e->weights = bonsai_weights_open(g);
    e->epsilon = e->weights->epsilon;
    e->rope_base = e->weights->rope_base;
    size_t blas_bytes = 0;
#ifdef INK_ROCBLAS
    if (blas) {
        BLAS(rocblas_create_handle(&e->blas));
        HIP(hipModuleGetFunction(&e->unpack_half, e->module, "bonsai_unpack_half"));
        HIP(hipModuleGetFunction(&e->half_input, e->module, "bonsai_half_input"));
        const size_t weight_bytes = (size_t)bonsai_width * bonsai_ffn * sizeof(uint16_t);
        const size_t input_bytes = (size_t)batch * bonsai_ffn * sizeof(uint16_t);
        blas_bytes = weight_bytes + input_bytes;
        e->half_weights = device_bytes(weight_bytes);
        e->half_x = device_bytes(input_bytes);
        fprintf(stderr, "Bonsai rocBLAS prefill uses FP16 operands and FP32 accumulation\n");
    }
#endif
    if (getenv("INK_PROFILE")) {
        e->profile = allocate(1, sizeof *e->profile);
        for (int i = 0; i < profile_marks; ++i) HIP(hipEventCreate(&e->profile->events[i]));
    }
    const size_t parts_bytes = allocate_attention(e, full_layers);
    const size_t cache_bytes = 2 * full_layers * e->cache_span;
    const size_t history_bytes = (size_t)delta_layers * history_stride * sizeof(float);
    const size_t state_bytes = (size_t)delta_layers * state_stride * sizeof(float);
    e->history = device_bytes(history_bytes);
    e->state = device_bytes(state_bytes);
    HIP(hipMemset(e->history, 0, history_bytes));
    HIP(hipMemset(e->state, 0, state_bytes));
    e->token = device_bytes(batch * sizeof *e->token);
    const size_t scratch_bytes = allocate_scratch(e);
    fprintf(stderr, "Bonsai GPU weights %.0f MiB, %s KV %.0f MiB, recurrent state %.0f MiB, scratch %.0f MiB, batch %d\n",
            e->weights->bytes / 1048576.0, q4 ? "Q4_0" : "FP16", cache_bytes / 1048576.0,
            (history_bytes + state_bytes) / 1048576.0, (parts_bytes + scratch_bytes + blas_bytes) / 1048576.0, batch);
    return e;
}

#define GRID(n, b) (((n) + (b) - 1) / (b))
#define LAUNCH(name, grid, block, ...) \
    launch(e, K_##name, grid, 1, block, (const void *[]){__VA_ARGS__})
#define ROWS(name, grid, rows, block, ...) \
    launch(e, K_##name, grid, rows, block, (const void *[]){__VA_ARGS__})
#define ELEMENTS(name, n, ...) LAUNCH(name, GRID(n, 128), 128, __VA_ARGS__)

static void launch(Bonsai *e, int kernel, int grid, int rows, int block, const void **args) {
    HIP(hipModuleLaunchKernel(e->kernels[kernel], grid, rows, 1, block, 1, 1, 0, nullptr, (void **)args, nullptr));
}

static void rotate(Bonsai *e, float *out, const float *x, const float *signs, int cols,
                   bool inverse, bool grouped, int count) {
    int dim = bonsai_state, keys = bonsai_key_groups;
    int repeats = grouped ? bonsai_value_heads / bonsai_key_groups : 1;
    ROWS(bonsai_rotate, cols / bonsai_rotation_size, count, bonsai_rotation_threads,
           &out, &x, &signs, &cols, &inverse, &dim, &keys, &repeats);
}

#ifdef INK_ROCBLAS
static void project_blas(Bonsai *e, float *out, Matrix m, const float *x, int count) {
    int values = m.cols * count;
    void *unpack_args[] = {&m, &e->half_weights};
    void *convert_args[] = {&e->half_x, &x, &values};
    HIP(hipModuleLaunchKernel(e->unpack_half, GRID((size_t)m.cols * m.rows / 8, 128),
                              1, 1, 128, 1, 1, 0, nullptr, unpack_args, nullptr));
    HIP(hipModuleLaunchKernel(e->half_input, GRID(values, 128), 1, 1, 128, 1, 1,
                              0, nullptr, convert_args, nullptr));
    const float one = 1, zero = 0;
    BLAS(rocblas_gemm_ex(e->blas, rocblas_operation_transpose, rocblas_operation_none,
        m.rows, count, m.cols, &one, e->half_weights, rocblas_datatype_f16_r, m.cols,
        e->half_x, rocblas_datatype_f16_r, m.cols, &zero, out, rocblas_datatype_f32_r,
        m.rows, out, rocblas_datatype_f32_r, m.rows, rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0));
}
#endif

static void project(Bonsai *e, float *out, Matrix m, const float *x, int count) {
#ifdef INK_ROCBLAS
    if (e->blas && m.type == 143 && count >= 32) {
        project_blas(e, out, m, x, count);
        return;
    }
#endif
    int stride = 1;
    const int *ids = nullptr;
    if (count == 1) {
        const int lanes = m.type == 0 ? wave : quant_vector_lanes;
        launch(e, m.type == 0 ? K_vector_0 : m.type == q4_weight ? K_vector_2 : K_vector_143, GRID(m.rows, 128 / lanes), 1, 128,
               (const void *[]){&m, &x, &out, &ids, &stride});
    } else {
        launch(e, m.type == 0 ? K_tiled_0 : m.type == q4_weight ? K_tiled_2 : K_tiled_143, GRID(m.rows, 32), GRID(count, 32), 64,
               (const void *[]){&m, &x, &out, &count, &ids, &ids, &stride});
    }
}

static void normalize(Bonsai *e, float *out, const float *x, Matrix w, int heads, int count) {
    const float *weight = (const float *)w.data;
    int groups = 1;
    float epsilon = e->epsilon, clip = 0;
    const int *position = nullptr;
    LAUNCH(norm, heads * count, 128, &out, &x, &weight, &w.cols, &groups, &epsilon, &clip, &position);
}

static void mark(Bonsai *e, unsigned label) {
    BonsaiProfile *p = e->profile;
    if (!p) return;
    if (p->used == profile_marks) fail("Bonsai profile mark capacity exceeded");
    p->labels[p->used] = label;
    HIP(hipEventRecord(p->events[p->used++], nullptr));
}

static void report_profile(Bonsai *e, int count) {
    BonsaiProfile *p = e->profile;
    if (!p) return;
    static const char *const names[] = {"embedding", "attention-projections", "delta", "kv-attention", "ffn", "logits"};
    double totals[profile_count] = {};
    for (unsigned i = 1; i < p->used; ++i) {
        float ms;
        HIP(hipEventElapsedTime(&ms, p->events[i - 1], p->events[i]));
        totals[p->labels[i]] += ms;
    }
    fprintf(stderr, "Bonsai profile [%d,%d) (%d tokens), GPU timeline ms",
            e->position - count, e->position, count);
    for (unsigned i = 0; i < profile_count; ++i) fprintf(stderr, " %s=%.3f", names[i], totals[i]);
    fputc('\n', stderr);
    p->used = 0;
}

static void delta_step(Bonsai *e, const BonsaiLayer *layer, int index, int count) {
    project(e, e->p, layer->delta.qkv, e->r, count);
    project(e, e->gate, layer->delta.z, e->r, count);
    project(e, e->q, layer->delta.alpha, e->n, count);
    project(e, e->k, layer->delta.beta, e->n, count);
    mark(e, profile_projection);
    float *history = e->history + (size_t)index * history_stride;
    float *state = e->state + (size_t)index * state_stride;
    float *saved_history = e->keep ? e->saved_history + (size_t)index * history_stride : nullptr;
    float *saved_state = e->keep ? e->saved_state + (size_t)index * state_stride : nullptr;
    ELEMENTS(bonsai_conv_step, bonsai_qkv, &e->p, &history, &layer->delta.conv.data, &count,
             &saved_history, &e->keep);
    LAUNCH(bonsai_delta, bonsai_value_heads, bonsai_state,
           &e->v, &e->p, &e->gate, &e->q, &e->k, &layer->delta.a.data,
           &layer->delta.dt.data, &layer->delta.norm.data, &state, &e->epsilon, &count, &saved_state, &e->keep);
    mark(e, profile_delta);
    rotate(e, e->r, e->v, e->weights->signs_value, bonsai_value, false, true, count);
    project(e, e->p, layer->delta.out, e->r, count);
}

static const float *full_step(Bonsai *e, const BonsaiLayer *layer, int index, int count, int columns, int image_at, bool kv_only) {
    const bool rotated = layer->full.q.type == ptq;
    const float *input = rotated ? e->r : e->n;
    if (!kv_only) project(e, e->p, layer->full.q, input, count);
    project(e, e->k, layer->full.k, input, count);
    project(e, e->v, layer->full.v, input, count);
    if (!kv_only) {
        ROWS(bonsai_split_q, GRID(bonsai_heads * bonsai_head, 128), count, 128, &e->q, &e->gate, &e->p);
        normalize(e, e->q, e->q, layer->full.q_norm, bonsai_heads, count);
    }
    normalize(e, e->k, e->k, layer->full.k_norm, bonsai_kv_heads, count);
    if (columns) {
        ROWS(bonsai_rope_image, bonsai_heads, count, bonsai_rope / 2,
             &e->q, &e->rope_position, &e->rope_base, &columns, &image_at);
        ROWS(bonsai_rope_image, bonsai_kv_heads, count, bonsai_rope / 2,
             &e->k, &e->rope_position, &e->rope_base, &columns, &image_at);
    } else {
        if (!kv_only) ROWS(bonsai_rope_text, bonsai_heads, count, bonsai_rope / 2,
             &e->q, &e->rope_position, &e->rope_base);
        ROWS(bonsai_rope_text, bonsai_kv_heads, count, bonsai_rope / 2,
             &e->k, &e->rope_position, &e->rope_base);
    }
    mark(e, profile_projection);
    uint8_t *k = e->cache + index * 2 * e->cache_span, *v = k + e->cache_span;
    const int channels = bonsai_kv_heads * bonsai_head;
    if (e->q4)
        ROWS(bonsai_kv_store_q4, 1, count, channels / 32, &k, &v, &e->k, &e->v, &e->position);
    else
        ROWS(bonsai_kv_store, GRID(channels, 128), count, 128, &k, &v, &e->k, &e->v, &e->position);
    if (kv_only) return nullptr;
    for (int token = 0; token < count; token += bonsai_attention_rows) {
        int rows = count - token;
        if (rows > bonsai_attention_rows) rows = bonsai_attention_rows;
        int position = e->position + token;
        int pitch = (position + rows - 1) / bonsai_attention_tile + 1;
        const float *q = e->q + (size_t)token * bonsai_value;
        const float *gate = e->gate + (size_t)token * bonsai_value;
        float *out = e->p + (size_t)token * bonsai_value;
        if (rows == bonsai_attention_rows)
            LAUNCH(bonsai_attention_four, bonsai_heads * pitch, bonsai_head,
                   &e->attention_parts, &q, &k, &v, &position, &pitch, &e->q4);
        else if (rows == 1 && pitch >= 8)
            LAUNCH(bonsai_attention_heads, bonsai_heads / bonsai_attention_head_group * pitch, bonsai_head,
                   &e->attention_parts, &q, &k, &v, &position, &pitch, &e->q4);
        else
            ROWS(bonsai_attention, bonsai_heads * pitch, rows, bonsai_head,
                 &e->attention_parts, &q, &k, &v, &position, &pitch, &e->q4);
        ROWS(bonsai_attention_merge, bonsai_heads, rows, bonsai_head,
             &out, &e->attention_parts, &gate, &position, &pitch);
    }
    mark(e, profile_attention);
    if (rotated) {
        rotate(e, e->r, e->p, e->weights->signs_value, bonsai_value, false, false, count);
        project(e, e->p, layer->full.out, e->r, count);
        return e->p;
    }
    // The projected cache values have already been stored.
    project(e, e->v, layer->full.out, e->p, count);
    return e->v;
}

struct BonsaiMtp {
    Bonsai core;
    BonsaiMtpWeights *weights;
};

BonsaiMtp *bonsai_mtp_open(const Gguf *g, const char *kernels, int context, bool q4) {
    if (context < 1 || (uint32_t)context > gguf_u32(g, "qwen35.context_length"))
        fail("Bonsai draft context is outside the checkpoint limit");
    BonsaiMtp *draft = allocate(1, sizeof *draft);
    Bonsai *e = &draft->core;
    e->context = context;
    e->batch = 1;
    e->q4 = q4;
    e->epsilon = gguf_f32(g, "qwen35.attention.layer_norm_rms_epsilon");
    e->rope_base = gguf_f32(g, "qwen35.rope.freq_base");
    if (!isfinite(e->epsilon) || e->epsilon <= 0 || !isfinite(e->rope_base) || e->rope_base <= 0)
        fail("Invalid Bonsai draft RMS epsilon or RoPE base");
    load_kernels(e, kernels);
    draft->weights = bonsai_mtp_weights_open(g);
    allocate_attention(e, 1);
    allocate_scratch(e);
    return draft;
}

static const float *draft_step(BonsaiMtp *draft, const float *embedding, const float *hidden,
                               int rope_position, bool kv_only) {
    Bonsai *e = &draft->core;
    BonsaiMtpWeights *w = draft->weights;
    BonsaiLayer *layer = &w->layer;
    if (e->position >= e->context || rope_position < 0) fail("Bonsai draft position is out of range");
    e->rope_position = rope_position;
    normalize(e, e->n, embedding, w->embedding_norm, 1, 1);
    normalize(e, e->n + bonsai_width, hidden, w->hidden_norm, 1, 1);
    project(e, e->x, w->combine, e->n, 1);

    int count = 1;
    normalize(e, e->n, e->x, layer->norm, 1, count);
    const float *attention = full_step(e, layer, 0, count, 0, 0, kv_only);
    ++e->position;
    if (kv_only) return nullptr;
    ELEMENTS(bonsai_residual, bonsai_width, &e->x, &attention, &count);
    normalize(e, e->n, e->x, layer->post_norm, 1, count);
    project(e, e->gate, layer->gate, e->n, count);
    project(e, e->up, layer->up, e->n, count);
    ELEMENTS(bonsai_swiglu, bonsai_ffn, &e->gate, &e->up, &count);
    project(e, e->p, layer->down, e->gate, count);
    ELEMENTS(bonsai_residual, bonsai_width, &e->x, &e->p, &count);
    normalize(e, e->out, e->x, w->output_norm, 1, count);
    return e->out;
}

const float *bonsai_mtp_step(BonsaiMtp *draft, const float *embedding, const float *hidden, int rope_position) {
    return draft_step(draft, embedding, hidden, rope_position, false);
}

void bonsai_mtp_append(BonsaiMtp *draft, const float *embedding, const float *hidden, int rope_position) {
    draft_step(draft, embedding, hidden, rope_position, true);
}

void bonsai_mtp_rewind(BonsaiMtp *draft, int position) {
    if (position < 0 || position > draft->core.position) fail("Bonsai draft rewind is out of range");
    draft->core.position = position;
}

void bonsai_mtp_close(BonsaiMtp *draft) {
    HIP(hipFree(draft->core.scratch));
    HIP(hipFree(draft->core.attention_parts));
    HIP(hipFree(draft->core.cache));
    bonsai_mtp_weights_close(draft->weights);
    HIP(hipModuleUnload(draft->core.module));
    free(draft);
}

static void forward(Bonsai *e, int count, float *logits, int columns, int image_at, bool all_logits) {
    BonsaiWeights *w = e->weights;
    int full = 0, delta = 0;
    for (int i = 0; i < bonsai_layers; ++i) {
        const BonsaiLayer *layer = &w->layers[i];
        normalize(e, e->n, e->x, layer->norm, 1, count);
        rotate(e, e->r, e->n, w->signs_width, bonsai_width, false, false, count);
        const float *attention = e->p;
        if ((i + 1) % bonsai_full_interval == 0) attention = full_step(e, layer, full++, count, columns, image_at, false);
        else delta_step(e, layer, delta++, count);
        ELEMENTS(bonsai_residual, count * bonsai_width, &e->x, &attention, &count);

        mark(e, profile_projection);
        normalize(e, e->n, e->x, layer->post_norm, 1, count);
        rotate(e, e->r, e->n, w->signs_width, bonsai_width, false, false, count);
        project(e, e->gate, layer->gate, e->r, count);
        project(e, e->up, layer->up, e->r, count);
        ELEMENTS(bonsai_swiglu, count * bonsai_ffn, &e->gate, &e->up, &count);
        rotate(e, e->r, e->gate, w->signs_ffn, bonsai_ffn, false, false, count);
        project(e, e->p, layer->down, e->r, count);
        ELEMENTS(bonsai_residual, count * bonsai_width, &e->x, &e->p, &count);
        mark(e, profile_ffn);
    }
    e->position += count;
    e->last_count = count;
    if (logits) {
        for (int row = all_logits ? 0 : count - 1; row < count; ++row) {
            normalize(e, e->n, e->x + (size_t)row * bonsai_width, w->norm, 1, 1);
            rotate(e, e->r, e->n, w->signs_width, bonsai_width, false, false, 1);
            project(e, e->out, w->output, e->r, 1);
            if (row == count - 1) mark(e, profile_logits);
            HIP(hipMemcpy(logits, e->out, bonsai_vocab * sizeof(float), hipMemcpyDeviceToHost));
            logits += bonsai_vocab;
        }
    } else {
        HIP(hipDeviceSynchronize());
    }
    report_profile(e, count);
}

static void submit_tokens(Bonsai *e, const int *tokens, int count, float *logits, bool all_logits) {
    if (count < 1 || count > e->batch || count > e->context - e->position)
        fail("Bonsai context or batch exhausted");
    for (int i = 0; i < count; ++i)
        if ((unsigned)tokens[i] >= bonsai_vocab) fail("Invalid Bonsai token %d", tokens[i]);
    BonsaiWeights *w = e->weights;
    HIP(hipMemcpy(e->token, tokens, count * sizeof *tokens, hipMemcpyHostToDevice));
    mark(e, profile_embedding);
    ROWS(bonsai_embedding, GRID(bonsai_width, 128), count, 128, &w->embedding, &e->token, &e->p);
    rotate(e, e->x, e->p, w->signs_width, bonsai_width, true, false, count);
    mark(e, profile_embedding);
    forward(e, count, logits, 0, 0, all_logits);
    e->rope_position += count;
}

void bonsai_submit(Bonsai *e, const int *tokens, int count, float *logits) {
    e->keep = 0;
    submit_tokens(e, tokens, count, logits, false);
}

void bonsai_verify_candidates(Bonsai *e, const int *tokens, int count, int keep, float *logits) {
    if (keep < 1 || keep >= count || !logits) fail("Invalid Bonsai candidate verification request");
    if (!e->saved_history) {
        e->saved_history = device_bytes((size_t)delta_layers * history_stride * sizeof(float));
        e->saved_state = device_bytes((size_t)delta_layers * state_stride * sizeof(float));
    }
    e->keep = keep;
    e->saved_position = e->position + keep;
    e->saved_rope_position = e->rope_position + keep;
    submit_tokens(e, tokens, count, logits, true);
}

void bonsai_reject_candidates(Bonsai *e) {
    if (!e->keep) fail("No Bonsai candidate checkpoint to restore");
    HIP(hipMemcpy(e->history, e->saved_history, (size_t)delta_layers * history_stride * sizeof(float),
                  hipMemcpyDeviceToDevice));
    HIP(hipMemcpy(e->state, e->saved_state, (size_t)delta_layers * state_stride * sizeof(float),
                  hipMemcpyDeviceToDevice));
    e->position = e->saved_position;
    e->rope_position = e->saved_rope_position;
    e->last_count = e->keep;
    e->keep = 0;
}

const float *bonsai_hidden_row(const Bonsai *e, int row) {
    if (row < 0 || row >= e->last_count) fail("Bonsai hidden row is out of range");
    return e->x + (size_t)row * bonsai_width;
}

void bonsai_enable_mtp(Bonsai *e, const Gguf *g, const char *kernels) {
    if (e->position || e->draft) fail("Enable Bonsai MTP before prefill");
    e->draft = bonsai_mtp_open(g, kernels, e->context, e->q4);
    e->pending_hidden = device_bytes(bonsai_width * sizeof(float));
    HIP(hipMemset(e->pending_hidden, 0, bonsai_width * sizeof(float)));
    fprintf(stderr, "Bonsai MTP uses one draft candidate, %.0f MiB draft weights and %.0f MiB draft KV\n",
            e->draft->weights->bytes / 1048576.0, 2 * e->draft->core.cache_span / 1048576.0);
}

static const float *draft_embedding(Bonsai *e, int token) {
    HIP(hipMemcpy(e->token, &token, sizeof token, hipMemcpyHostToDevice));
    ELEMENTS(bonsai_embedding, bonsai_width, &e->weights->embedding, &e->token, &e->p);
    rotate(e, e->r, e->p, e->weights->signs_width, bonsai_width, true, false, 1);
    return e->r;
}

static void remember_hidden(Bonsai *e, int row) {
    normalize(e, e->pending_hidden, bonsai_hidden_row(e, row), e->weights->norm, 1, 1);
}

void bonsai_mtp_sync(Bonsai *e, const int *tokens, int count) {
    int start = e->position - e->last_count;
    int next = e->draft->core.position;
    if (count != e->last_count || next < start || next > e->position)
        fail("Bonsai draft cache cannot synchronize with the last submission");
    for (int i = next - start; i < count; ++i) {
        if (i) remember_hidden(e, i - 1);
        const float *embedding = draft_embedding(e, tokens[i]);
        bonsai_mtp_append(e->draft, embedding, e->pending_hidden, start + i);
    }
    remember_hidden(e, count - 1);
    HIP(hipDeviceSynchronize());
}

int bonsai_mtp_propose(Bonsai *e, int token, float *logits) {
    if (e->draft->core.position != e->position) fail("Bonsai draft cache is out of sync");
    const float *embedding = draft_embedding(e, token);
    const float *row = bonsai_mtp_step(e->draft, embedding, e->pending_hidden, e->rope_position);
    rotate(e, e->r, row, e->weights->signs_width, bonsai_width, false, false, 1);
    project(e, e->out, e->weights->output, e->r, 1);
    HIP(hipMemcpy(logits, e->out, bonsai_vocab * sizeof(float), hipMemcpyDeviceToHost));
    int best = 0;
    for (int i = 1; i < bonsai_vocab; ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

void bonsai_submit_image(Bonsai *e, const float *device, int width, int height) {
    if (!device || width <= 0 || height <= 0 || width > (e->context - e->position) / height)
        fail("Bonsai image exceeds remaining context");
    e->keep = 0;
    const int rows = width * height;
    for (int at = 0; at < rows;) {
        int count = rows - at;
        if (count > e->batch) count = e->batch;
        mark(e, profile_embedding);
        HIP(hipMemcpy(e->x, device + (size_t)at * bonsai_width,
                      (size_t)count * bonsai_width * sizeof(float), hipMemcpyDeviceToDevice));
        mark(e, profile_embedding);
        forward(e, count, nullptr, width, at, false);
        at += count;
    }
    e->rope_position += width > height ? width : height;
}

int bonsai_position(const Bonsai *e) { return e->position; }

void bonsai_close(Bonsai *e) {
    if (e->draft) {
        bonsai_mtp_close(e->draft);
        HIP(hipFree(e->pending_hidden));
    }
#ifdef INK_ROCBLAS
    if (e->blas) {
        BLAS(rocblas_destroy_handle(e->blas));
        HIP(hipFree(e->half_x));
        HIP(hipFree(e->half_weights));
    }
#endif
    if (e->profile) {
        for (int i = 0; i < profile_marks; ++i) HIP(hipEventDestroy(e->profile->events[i]));
        free(e->profile);
    }
    if (e->saved_history) {
        HIP(hipFree(e->saved_history));
        HIP(hipFree(e->saved_state));
    }
    HIP(hipFree(e->scratch));
    HIP(hipFree(e->token));
    HIP(hipFree(e->state));
    HIP(hipFree(e->history));
    HIP(hipFree(e->attention_parts));
    HIP(hipFree(e->cache));
    bonsai_weights_close(e->weights);
    HIP(hipModuleUnload(e->module));
    free(e);
}
