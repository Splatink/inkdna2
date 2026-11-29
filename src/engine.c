#include "engine.h"
#include "kernel_types.h"

#include <hip/hip_runtime_api.h>
#ifdef INK_ROCBLAS
#include <rocblas/rocblas.h>
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float *base;
    size_t used, limit;
} Arena;

// The loop FFN retains the state and four messages while allocating its
// normalized and mixed inputs, router, expert projections, and outputs.
enum { temporary_per_token = 10 * width + experts + selected * (inner + width) };

enum {
    PROFILE_MISC,
    PROFILE_ATTN_PROJECTIONS,
    PROFILE_ATTN_SLIDING,
    PROFILE_ATTN_GLOBAL,
    PROFILE_ATTN_OUTPUT,
    PROFILE_ROUTING,
    PROFILE_EXPERTS,
    PROFILE_EXPERT_UNPACK,
    PROFILE_EXPERT_GATHER,
    PROFILE_EXPERT_GEMM,
    PROFILE_EXPERT_SCATTER,
    PROFILE_ATTN_STAGE,
    PROFILE_ATTN_READ,
    PROFILE_ATTN_MERGE,
    PROFILE_COUNT
};

enum {
    profile_marks = 400,
    attention_batch = 32,
    blas_attention_batch = 128,
    dense_unpack_limit = 3072 * 2304,
    blas_expert_group = 4,
    blas_expert_tile = 1024,
    blas_expert_min_batch = 512,
    blas_expert_alignment = 8,
    blas_expert_launch_rows = 64
};
typedef struct {
    hipEvent_t event;
    unsigned label;
} ProfileMark;

typedef struct {
    ProfileMark *marks;
    unsigned capacity, used, batches[2];
    bool detail_experts, detail_attention;
    size_t expert_rows, expert_rows_padded;
    double total[2][PROFILE_COUNT], reported[PROFILE_COUNT];
} Profile;

typedef struct {
    Matrix down, gain, forget;
} Controller;

typedef struct {
    bool sliding;
    Matrix q, k, v, o, gate, rel, sink, k_dynamic, v_dynamic;
    Matrix router, up, down;
    const float *attn_mix, *ffn_mix, *message_query;
    const float *q_norm, *k_norm, *v_norm, *ffn_norm;
    const float *q_clip, *rel_clip, *rel_bias;
    const float *k_conv, *v_conv, *attn_conv, *ffn_conv, *router_bias;
    Controller controllers[4];
} Layer;

typedef struct {
    Cache cache;
    const void *host_tail;
    float *k_history, *v_history, *attn_history, *ffn_history;
} SequenceLayer;

#define KERNELS(X)               \
    X(stage_experts)             \
    X(embedding)                 \
    X(norm)                      \
    X(mix)                       \
    X(control_input)             \
    X(control_single)            \
    X(control_output)            \
    X(convolve)                  \
    X(save_history)              \
    X(add)                       \
    X(gate_attention)            \
    X(route)                     \
    X(combine)                   \
    X(expert_output_single)      \
    X(save_kv)                   \
    X(kv_single)                 \
    X(expand_q8_kv)              \
    X(relative_scores)           \
    X(attention_parts)           \
    X(attention_decode_gqa)      \
    X(attention_decode_q8)       \
    X(attention_prefill)         \
    X(attention_prefill_q8_half) \
    X(attention_merge)           \
    X(attention_merge_long)

#define ENTRY(name) K_##name,
enum {
    KERNELS(ENTRY) kernel_count
};
#undef ENTRY

struct Engine {
    const Gguf *model;
    const Tensor *embeddings;
    int capacity, max_batch, vocab, next_pos, n;
    float *history;
    hipStream_t stream;
    hipModule_t module;
#ifdef INK_ROCBLAS
    rocblas_handle blas;
    hipFunction_t unpack[43], unpack_transpose[43];
    bool expand_q8_once, blas_attention_f16, expert_transpose, compact_experts;
    float *dequant, *blas_query, *blas_result, *blas_denominator;
    hipFunction_t blas_pack, blas_weight, blas_unpack, blas_sort, blas_gather, blas_scatter;
    float *blas_inputs, *blas_outputs;
    size_t blas_unpack_values;
    int *blas_counts, *blas_order, *blas_order_gpu, blas_experts;
    int blas_group_size[experts];
#endif
    unsigned *expert_usage;
    const char *record_experts, *expert_profile;
    bool adaptive_kv;
    Profile *profile;
    hipGraphExec_t decode_graph;
    int graph_splits, graph_sliding_splits, q8_decode_span;
    bool enable_graph, enable_gqa_decode, tile_q8_decode, q8_flash_half;
    const char *q8_replay_kernels;
    int q8_replay_at;
    int *position_gpu, *position_host;
    float *logits_host;
    hipFunction_t kernels[kernel_count], mat[4][43];
    struct {
        void *ptr;
        bool mapped;
    } allocations[80];
    size_t allocation_count;
    Arena temporary, persistent;
    const uint8_t **device;
    struct {
        const uint8_t *mapped, *host;
        const int16_t *map;
        unsigned hot;
    } *placements;
    uint8_t *weight_stage;
    size_t weight_stage_bytes;
    Layer layers[24];
    SequenceLayer sequence[48];
    const float *embedding_norm, *output_norm, *output_query;
    Matrix output;
    uint8_t *embedding_stage, *embedding_data;
    float *partials, *bias, *logits_gpu, *routing_weights;
    void *kv_stage;
    void *full_device, *full_host, *weight_pool;
    size_t kv_stage_bytes;
    int *ids, *counts, *pairs;
};

static void hip_check(hipError_t error, const char *operation) {
    if (error != hipSuccess)
        fail("%s: %s", operation, hipGetErrorString(error));
}

#ifdef INK_ROCBLAS
static void blas_check(rocblas_status status, const char *call) {
    if (status != rocblas_status_success)
        fail("%s: rocBLAS status %d", call, (int)status);
}
#define BLAS(call) blas_check((call), #call)
#endif

#define HIP(call) hip_check((call), #call)
static void reserve_profile_marks(Profile *p, unsigned capacity) {
    ProfileMark *marks = realloc(p->marks, capacity * sizeof *marks);
    if (!marks)
        fail("Cannot allocate GPU profile marks");
    p->marks = marks;
    for (unsigned i = p->capacity; i < capacity; ++i)
        HIP(hipEventCreate(&marks[i].event));
    p->capacity = capacity;
}

static void mark(Engine *e, unsigned label) {
    Profile *p = e->profile;
    if (!p)
        return;
    if (p->used == p->capacity)
        reserve_profile_marks(p, p->capacity * 2);
    ProfileMark *current = &p->marks[p->used++];
    current->label = label;
    HIP(hipEventRecord(current->event, e->stream));
}

static void finish_profile_batch(Engine *e, int count) {
    Profile *p = e->profile;
    if (!p)
        return;
    unsigned single = count == 1;
    for (unsigned i = 1; i < p->used; ++i) {
        float ms;
        unsigned label = p->marks[i].label;
        HIP(hipEventElapsedTime(&ms, p->marks[i - 1].event, p->marks[i].event));
        p->total[single][label] += ms;
        if (label >= PROFILE_ATTN_STAGE)
            p->total[single][PROFILE_ATTN_GLOBAL] += ms;
        else if (label >= PROFILE_EXPERT_UNPACK)
            p->total[single][PROFILE_EXPERTS] += ms;
    }
    ++p->batches[single];
    p->used = 0;
}

static bool profile_category(const Profile *p, int category) {
    if (category >= PROFILE_ATTN_STAGE)
        return p->detail_attention;
    return category < PROFILE_EXPERT_UNPACK || p->detail_experts;
}

#define ARG(type, value) (&(type){(value)})
#define GRID(value, block) (((value) + (block) - 1) / (block))
#define LAUNCH(name, gx, gy, gz, bx, by, ...) \
    launch(e, e->kernels[K_##name], #name, gx, gy, gz, bx, by, (void *[]){__VA_ARGS__})
#define ELEMENTS(name, count, ...) LAUNCH(name, GRID(count, 128), 1, 1, 128, 1, __VA_ARGS__)

static void launch(Engine *e, hipFunction_t fn, const char *label, unsigned gx, unsigned gy,
                   unsigned gz, unsigned bx, unsigned by, void **params) {
    hip_check(hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, 1, 0, e->stream, params, nullptr), label);
}

static void *keep_gpu(Engine *e, void *raw, bool mapped) {
    if (e->allocation_count == sizeof e->allocations / sizeof *e->allocations)
        fail("GPU allocation table exhausted");
    e->allocations[e->allocation_count].ptr = raw;
    e->allocations[e->allocation_count++].mapped = mapped;
    if (!mapped)
        return raw;
    void *device;
    HIP(hipHostGetDevicePointer(&device, raw, 0));
    return device;
}

static void *gpu_memory(Engine *e, size_t bytes, bool mapped) {
    void *p = nullptr;
    if (mapped)
        HIP(hipHostMalloc(&p, bytes, hipHostMallocMapped));
    else
        HIP(hipMalloc(&p, bytes));
    return keep_gpu(e, p, mapped);
}

static void release_gpu(Engine *e, void *p) {
    if (!p)
        return;
    for (size_t i = 0; i < e->allocation_count; ++i) {
        if (e->allocations[i].ptr != p)
            continue;
        if (e->allocations[i].mapped)
            HIP(hipHostFree(p));
        else
            HIP(hipFree(p));
        e->allocations[i] = e->allocations[--e->allocation_count];
        return;
    }
    fail("Untracked GPU allocation");
}

#define GPU(type, count) gpu_memory(e, sizeof(type) * (size_t)(count), false)

static float *arena_get(Arena *a, size_t count) {
    count = (count + 63) & ~(size_t)63;
    if (count > a->limit - a->used)
        fail("Scratch arena overflow");
    float *p = a->base + a->used;
    a->used += count;
    return p;
}
#define TEMP(count) arena_get(&e->temporary, (count))
#define PERSIST(count) arena_get(&e->persistent, (count))

static int min_i(int a, int b) {
    return a < b ? a : b;
}
static int physical_layer(int slot) {
    return slot < 24 ? slot : 6 + (slot - 24) % 12;
}

static void get_kernel(Engine *e, hipFunction_t *fn, const char *name) {
    hip_check(hipModuleGetFunction(fn, e->module, name), name);
}

static void prepare_kernels(Engine *e, const char *path) {
    extern const unsigned char ink_kernels[];
    if (path && *path)
        HIP(hipModuleLoad(&e->module, path));
    else
        HIP(hipModuleLoadData(&e->module, ink_kernels));
#define ENTRY(name) get_kernel(e, &e->kernels[K_##name], #name);
    KERNELS(ENTRY)
#undef ENTRY
    const int types[] = {0, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 30, 42};
#ifdef INK_ROCBLAS
    if (e->blas) {
        get_kernel(e, &e->blas_pack, "reorder_q");
        get_kernel(e, &e->blas_weight, "weight_rows");
        get_kernel(e, &e->blas_unpack, "reorder_output");
        get_kernel(e, &e->blas_sort, "sort_expert_pairs");
        get_kernel(e, &e->blas_gather, "blas_gather");
        get_kernel(e, &e->blas_scatter, "blas_scatter");
        for (unsigned i = 1; i < sizeof types / sizeof *types; ++i) {
            char name[32];
            snprintf(name, sizeof name, "unpack_%d", types[i]);
            get_kernel(e, &e->unpack[types[i]], name);
            if (e->expert_transpose) {
                snprintf(name, sizeof name, "unpack_transpose_%d", types[i]);
                get_kernel(e, &e->unpack_transpose[types[i]], name);
            }
        }
    }
#endif
    const char *prefix[] = {"vector", "expert_vector", "tiled", "expert_tiled"};
    for (unsigned family = 0; family < 4; ++family) {
        for (unsigned i = 0; i < sizeof types / sizeof *types; ++i) {
            char name[32];
            snprintf(name, sizeof name, "%s_%d", prefix[family], types[i]);
            get_kernel(e, &e->mat[family][types[i]], name);
        }
    }
}

#ifdef INK_ROCBLAS
static void project_experts_blas(Engine *e, Matrix m, const float *in, float *out, int batch,
                                 int stride) {
    const float one = 1.f, zero = 0.f;
    const int *counts = e->counts, *pairs = e->pairs;
    int out_width = m.fused_situ ? inner : m.rows;
    Profile *profile = e->profile && e->profile->detail_experts ? e->profile : nullptr;
    const int tile = expert_unpack_tile;
    bool transpose = e->expert_transpose && m.rows % tile == 0 && m.cols % tile == 0;
    rocblas_operation weight_op = transpose ? rocblas_operation_none : rocblas_operation_transpose;
    int weight_ld = transpose ? m.rows : m.cols;
    for (int at = 0, group; at < e->blas_experts; at += group) {
        group = e->compact_experts ? e->blas_group_size[at]
                                   : min_i(blas_expert_group, e->blas_experts - at);
        const int *order = e->blas_order_gpu + at;
        int population = e->blas_counts[e->blas_order[at]];
        void *unpack[] = {&m, &e->dequant, &order};
        if (transpose)
            launch(e, e->unpack_transpose[m.type], "unpack transposed experts", m.rows / tile, group,
                   m.cols / tile, expert_unpack_threads, 1, unpack);
        else
            launch(e, e->unpack[m.type], "unpack experts", m.rows, group, 1, 128, 1, unpack);
        if (profile)
            mark(e, PROFILE_EXPERT_UNPACK);
        for (int first = 0; first < population; first += blas_expert_tile) {
            int n = GRID(min_i(blas_expert_tile, population - first), blas_expert_alignment) *
                    blas_expert_alignment;
            void *gather[] = {&e->blas_inputs, &in, &order,  &counts, &pairs,
                              &batch,          &n,  &m.cols, &stride, &first};
            launch(e, e->blas_gather, "gather experts", GRID(m.cols, 128), n, group, 128, 1, gather);
            if (profile)
                mark(e, PROFILE_EXPERT_GATHER);
            BLAS(rocblas_sgemm_strided_batched(e->blas, weight_op, rocblas_operation_none, m.rows, n,
                                               m.cols, &one, e->dequant, weight_ld,
                                               (rocblas_stride)m.rows * m.cols, e->blas_inputs, m.cols,
                                               (rocblas_stride)n * m.cols, &zero, e->blas_outputs,
                                               m.rows, (rocblas_stride)n * m.rows, group));
            if (profile)
                mark(e, PROFILE_EXPERT_GEMM);
            void *scatter[] = {&out, &e->blas_outputs, &m, &order, &counts, &pairs, &batch, &n, &first};
            launch(e, e->blas_scatter, "scatter experts", GRID(out_width, 128), n, group, 128, 1,
                   scatter);
            if (profile) {
                mark(e, PROFILE_EXPERT_SCATTER);
                profile->expert_rows_padded += (size_t)group * n;
                for (int i = 0; i < group; ++i) {
                    int count = e->blas_counts[e->blas_order[at + i]] - first;
                    if (count > 0)
                        profile->expert_rows += min_i(count, n);
                }
            }
        }
    }
}

static void plan_expert_groups(Engine *e) {
    int cost[experts + 1];
    cost[e->blas_experts] = 0;
    // Populations are descending, so the first expert sets the GEMM
    // width for every member. Price each launch in equivalent rows.
    for (int at = e->blas_experts - 1; at >= 0; --at) {
        int population = e->blas_counts[e->blas_order[at]];
        int rows = GRID(population, blas_expert_alignment) * blas_expert_alignment;
        int launches = GRID(population, blas_expert_tile) * blas_expert_launch_rows;
        int limit = min_i(blas_expert_group, e->blas_experts - at);
        int best = rows + launches + cost[at + 1];
        int size = 1;
        for (int group = 2; group <= limit; ++group) {
            int candidate = group * rows + launches + cost[at + group];
            if (candidate <= best) {
                best = candidate;
                size = group;
            }
        }
        cost[at] = best;
        e->blas_group_size[at] = size;
    }
}

static void prepare_expert_blas(Engine *e) {
    // Atomic appends can put a token in a different GEMM column on each run.
    // Order the rows by token and routing rank to keep the FP32 reductions stable.
    void *sort[] = {&e->pairs, &e->counts, &e->n};
    launch(e, e->blas_sort, "sort expert pairs", experts, 1, 1, 128, 1, sort);
    HIP(hipMemcpyAsync(e->blas_counts, e->counts, experts * sizeof(int), hipMemcpyDeviceToHost,
                       e->stream));
    HIP(hipStreamSynchronize(e->stream));
    e->blas_experts = 0;
    for (int expert = 0; expert < experts; ++expert) {
        if (!e->blas_counts[expert])
            continue;
        int at = e->blas_experts++;
        while (at > 0 && e->blas_counts[e->blas_order[at - 1]] < e->blas_counts[expert]) {
            e->blas_order[at] = e->blas_order[at - 1];
            --at;
        }
        e->blas_order[at] = expert;
    }
    if (e->compact_experts)
        plan_expert_groups(e);
    HIP(hipMemcpyAsync(e->blas_order_gpu, e->blas_order, e->blas_experts * sizeof(int),
                       hipMemcpyHostToDevice, e->stream));
}
#endif

static void project(Engine *e, Matrix m, const float *in, float *out, int n, bool routed, int stride) {
    const int *ids = routed ? e->ids : nullptr;
    const int *counts = routed ? e->counts : nullptr;
    const int *pairs = routed ? e->pairs : nullptr;
#ifdef INK_ROCBLAS
    if (e->blas && routed && n >= blas_expert_min_batch && !m.mapped_weights && m.type != 0) {
        project_experts_blas(e, m, in, out, n, stride);
        return;
    }
    size_t matrix_values = (size_t)m.rows * m.cols;
    if (e->blas && n >= 128 && !routed && !m.scales && matrix_values >= 1024 * 1024 &&
        matrix_values <= dense_unpack_limit) {
        const float *dense = (const float *)m.data;
        if (m.type != 0) {
            const int *order = nullptr;
            void *args[] = {&m, &e->dequant, &order};
            launch(e, e->unpack[m.type], "unpack", m.rows, 1, 1, 128, 1, args);
            dense = e->dequant;
        }
        const float one = 1.f, zero = 0.f;
        BLAS(rocblas_sgemm(e->blas, rocblas_operation_transpose, rocblas_operation_none, m.rows, n,
                           m.cols, &one, dense, m.cols, in, m.cols, &zero, out, m.rows));
        return;
    }
#endif
    if (routed && e->weight_stage && m.mapped_weights) {
        size_t per_expert = (size_t)m.rows * m.stride;
        if (n == 1 && per_expert % 16 == 0 && selected * per_expert <= e->weight_stage_bytes) {
            LAUNCH(stage_experts, GRID(per_expert, 128 * 4 * 16), selected, 1, 128, 1, &e->weight_stage,
                   &m, &ids);
            m.staged = e->weight_stage;
            m.staged_by_slot = true;
        } else if (n > 1) {
            size_t bytes = (experts - m.hot_experts) * per_expert;
            if (bytes <= e->weight_stage_bytes) {
                HIP(hipMemcpyAsync(e->weight_stage, m.host_weights, bytes, hipMemcpyHostToDevice,
                                   e->stream));
                m.staged = e->weight_stage;
            }
        }
    }
    if (n == 1) {
        void *args[] = {&m, &in, &out, &ids, &stride};
        int lanes = m.type == 0 || m.type == 30 ? wave : quant_vector_lanes;
        launch(e, e->mat[routed][m.type], "matvec", GRID(m.rows, 128 / lanes), routed ? selected : 1, 1,
               128, 1, args);
    } else {
        void *args[] = {&m, &in, &out, &n, &counts, &pairs, &stride};
        launch(e, e->mat[2 + routed][m.type], "matmul", GRID(m.rows, 32), routed ? 1 : GRID(n, 32),
               routed ? experts : 1, 64, 1, args);
    }
}

static const float *weights(Engine *e, const char *name, size_t count) {
    const Tensor *t = gguf_tensor(e->model, name);
    if (t->type != 0 || t->bytes != sizeof(float) * count)
        fail("Unexpected vector layout for %s", name);
    return (const float *)e->device[t - e->model->tensors];
}

static Matrix matrix(Engine *e, const char *key, int cols, int rows, bool routed) {
    const Tensor *t = gguf_tensor(e->model, key);
    if (t->rank != (routed ? 3u : 2u) || t->shape[0] != (unsigned)cols ||
        t->shape[1] != (unsigned)rows || (routed && t->shape[2] != experts))
        fail("Unexpected matrix shape for %s", key);
    char scale[128];
    snprintf(scale, sizeof scale, "%.*s.scale", (int)strlen(key) - 7, key);
    size_t ix = t - e->model->tensors;
    return (Matrix){
        .data = e->device[ix],
        .cols = cols,
        .rows = rows,
        .type = t->type,
        .stride = t->row_bytes,
        .scales = gguf_find_tensor(e->model, scale) ? weights(e, scale, routed ? experts : 1) : nullptr,
        .mapped_weights = e->placements[ix].mapped,
        .host_weights = e->placements[ix].host,
        .expert_map = e->placements[ix].map,
        .hot_experts = e->placements[ix].hot};
}

static void check_model(Engine *e) {
    const Gguf *g = e->model;
    if (!text_equal(gguf_text(g, "general.architecture"), "inkling2_loop"))
        fail("This engine requires the Inkling 2 loop model");
    const struct {
        const char *name;
        unsigned value;
    } integers[] = {{"block_count", 24},
                    {"embedding_length", width},
                    {"expert_count", experts},
                    {"expert_used_count", selected},
                    {"attention.key_length", head_dim},
                    {"attention.value_length", head_dim},
                    {"attention.relative_length", relative},
                    {"attention.relative_extent", extent},
                    {"attention.sliding_window", extent},
                    {"attention.log_scale_floor", 8192},
                    {"shortconv.l_cache", 4},
                    {"attn_res.block_size", 6},
                    {"loop.start", 6},
                    {"loop.end", 18},
                    {"loop.count", 3},
                    {"loop.gate_rank", 64},
                    {"expert_feed_forward_length", inner}};
    const struct {
        const char *name;
        float value;
    } scalars[] = {{"attention.layer_norm_rms_epsilon", 1e-6f},
                   {"attention.log_scale_alpha", 0.1f},
                   {"attention.qk_clip", 22.627416610717773f},
                   {"attention.relative_clip", 8.f},
                   {"activation.situ_beta", 4.f},
                   {"activation.situ_linear_beta", 25.f},
                   {"expert_weights_scale", 8.f},
                   {"final_logit_softcapping", 30.f}};
    char name[128];
    for (size_t i = 0; i < sizeof integers / sizeof *integers; ++i) {
        snprintf(name, sizeof name, "inkling2_loop.%s", integers[i].name);
        if (gguf_u32(g, name) != integers[i].value)
            fail("Unsupported model parameter %s", name);
    }
    for (size_t i = 0; i < sizeof scalars / sizeof *scalars; ++i) {
        snprintf(name, sizeof name, "inkling2_loop.%s", scalars[i].name);
        if (gguf_f32(g, name) != scalars[i].value)
            fail("Unsupported model parameter %s", name);
    }
    const Tensor *emb = e->embeddings;
    if (gguf_bool(g, "inkling2_loop.loop.varying") || e->vocab <= 0 ||
        (unsigned)e->vocab > emb->shape[1] || emb->rank != 2 || emb->shape[0] != width ||
        emb->shape[1] != gguf_u32(g, "inkling2_loop.vocab_size") || emb->type != 30 ||
        (unsigned)e->capacity > gguf_u32(g, "inkling2_loop.context_length"))
        fail("Unsupported model embedding, context or loop layout");
    GgufArray pattern = gguf_array(g, "inkling2_loop.attention.sliding_window_pattern", 7);
    GgufArray qheads = gguf_array(g, "inkling2_loop.attention.head_count", 5);
    GgufArray kvheads = gguf_array(g, "inkling2_loop.attention.head_count_kv", 5);
    if (pattern.count != 24 || qheads.count != 24 || kvheads.count != 24)
        fail("Unsupported attention head configuration");
    for (int i = 0; i < 24; ++i)
        if (gguf_array_bool(&pattern) != (i % 6 != 5) || gguf_array_u32(&qheads) != heads ||
            gguf_array_u32(&kvheads) != kv_heads)
            fail("Unsupported attention configuration at layer %d", i);
}

static size_t aligned_weight(const Tensor *t) {
    return (t->bytes + 255) & ~(size_t)255;
}

static int expert_tensor_layer(const Tensor *t) {
    if (t->rank != 3 || t->shape[2] != experts || t->name.size < 7 || memcmp(t->name.data, "blk.", 4))
        return -1;
    const char *p = t->name.data + 4;
    if (p[0] < '0' || p[0] > '9')
        return -1;
    int layer = *p++ - '0';
    if (*p >= '0' && *p <= '9')
        layer = layer * 10 + *p - '0';
    return layer < 24 ? layer : -1;
}

typedef struct {
    int layer, expert;
    double cost;
} SpillCandidate;

static int compare_spill(const void *a, const void *b) {
    const SpillCandidate *x = a, *y = b;
    if (x->cost != y->cost)
        return x->cost < y->cost ? -1 : 1;
    if (x->expert != y->expert)
        return y->expert - x->expert;
    return x->layer - y->layer;
}

static void read_usage(const char *path, double usage[24][experts]) {
    FILE *file = fopen(path, "r");
    if (!file)
        fail("Cannot open expert usage profile %s", path);
    unsigned layer, expert;
    unsigned long long count;
    int status;
    while ((status = fscanf(file, "%u %u %llu", &layer, &expert, &count)) == 3) {
        if (layer >= 48 || expert >= experts)
            fail("Invalid layer or expert in profile %s", path);
        usage[physical_layer(layer)][expert] += count;
    }
    if (status != EOF || ferror(file))
        fail("Invalid expert usage profile %s", path);
    fclose(file);
}

static size_t padded_bytes(size_t bytes) {
    return (bytes + 255) & ~(size_t)255;
}

static void plan_spill(Engine *e, const char *profile, size_t bytes, size_t available,
                       bool cold[24][experts]) {
    size_t per_expert[24] = {};
    for (size_t i = 0; i < e->model->tensor_count; ++i) {
        const Tensor *t = &e->model->tensors[i];
        int layer = expert_tensor_layer(t);
        if (layer >= 0)
            per_expert[layer] += t->bytes / experts;
    }
    double usage[24][experts] = {};
    if (profile) {
        read_usage(profile, usage);
    } else if (e->expert_usage && e->next_pos) {
        unsigned visits[48][experts];
        HIP(hipMemcpy(visits, e->expert_usage, sizeof visits, hipMemcpyDeviceToHost));
        for (int slot = 0; slot < 48; ++slot)
            for (int k = 0; k < experts; ++k)
                usage[physical_layer(slot)][k] += visits[slot][k];
    } else {
        for (int i = 0; i < 24; ++i)
            for (int k = 0; k < experts; ++k)
                usage[i][k] = i < 6 || i >= 18 ? 1 : 3;
    }
    SpillCandidate order[24 * experts];
    size_t size = 0;
    for (int i = 0; i < 24; ++i)
        for (int k = 0; k < experts; ++k)
            if (per_expert[i])
                order[size++] = (SpillCandidate){i, k, usage[i][k] / per_expert[i]};
    qsort(order, size, sizeof *order, compare_spill);
    for (size_t i = 0; i < size && bytes > available; ++i) {
        int layer = order[i].layer;
        cold[layer][order[i].expert] = true;
        bytes -= per_expert[layer];
    }
    if (bytes > available)
        fail("Insufficient VRAM for dense weights with device KV");
}

static void upload_weights(Engine *e, bool spill_experts, const char *profile) {
    const size_t count = e->model->tensor_count;
    bool cold[24][experts] = {};
    unsigned choices[24] = {};
    size_t bytes = 0, host_bytes = 0, max_spill = 0;
    for (size_t i = 0; i < count; ++i) {
        const Tensor *t = &e->model->tensors[i];
        if (t != e->embeddings)
            bytes += aligned_weight(t);
    }
    if (spill_experts) {
        size_t free, total;
        HIP(hipMemGetInfo(&free, &total));
        const size_t reserve = 448ul << 20;
        size_t available = free > reserve ? free - reserve : 0;
        if (available > count * 256)
            available -= count * 256;
        plan_spill(e, profile, bytes, available, cold);
        for (int i = 0; i < 24; ++i)
            for (int k = 0; k < experts; ++k)
                choices[i] += cold[i][k];
        for (size_t i = 0; i < count; ++i) {
            const Tensor *t = &e->model->tensors[i];
            int layer = expert_tensor_layer(t);
            if (layer < 0 || !choices[layer])
                continue;
            size_t expert_bytes = t->bytes / experts;
            size_t host_weight_bytes = expert_bytes * choices[layer];
            if (max_spill < host_weight_bytes)
                max_spill = host_weight_bytes;
            host_bytes += padded_bytes(host_weight_bytes);
            bytes -= aligned_weight(t) - padded_bytes(expert_bytes * (experts - choices[layer]));
        }
    }

    uint8_t *pool = GPU(uint8_t, bytes);
    e->weight_pool = pool;
    void *host_base = nullptr;
    if (host_bytes)
        HIP(hipHostMalloc(&host_base, host_bytes, hipHostMallocMapped));
    uint8_t *host_raw = host_base;
    uint8_t *host_device = host_base ? keep_gpu(e, host_base, true) : nullptr;
    e->device = allocate(count, sizeof *e->device);
    e->placements = allocate(count, sizeof *e->placements);

    int16_t *expert_maps = max_spill ? GPU(int16_t, 24 * experts) : nullptr;
    for (int layer = 0; layer < 24; ++layer) {
        if (!choices[layer])
            continue;
        int16_t indices[experts];
        int host_slot = 0, device_slot = 0;
        for (int k = 0; k < experts; ++k)
            indices[k] = cold[layer][k] ? -++host_slot : device_slot++;
        HIP(hipMemcpy(expert_maps + layer * experts, indices, sizeof indices, hipMemcpyHostToDevice));
    }
    uint8_t *hot_buffer = nullptr;
    size_t hot_capacity = 0;
    for (size_t i = 0; i < count; ++i) {
        const Tensor *t = &e->model->tensors[i];
        if (t == e->embeddings)
            continue;
        e->device[i] = pool;
        int layer = expert_tensor_layer(t);
        unsigned cold_count = layer < 0 ? 0 : choices[layer];
        if (!cold_count) {
            HIP(hipMemcpy(pool, t->data, t->bytes, hipMemcpyHostToDevice));
            pool += aligned_weight(t);
            continue;
        }
        size_t per_expert = t->bytes / experts;
        size_t hot_bytes = per_expert * (experts - cold_count);
        size_t cold_bytes = per_expert * cold_count;
        if (hot_bytes > hot_capacity) {
            uint8_t *next = realloc(hot_buffer, hot_bytes);
            if (!next)
                fail("Cannot allocate hot expert packing buffer");
            hot_buffer = next;
            hot_capacity = hot_bytes;
        }
        for (int k = 0, h = 0, c = 0; k < experts; ++k) {
            uint8_t *target =
                cold[layer][k] ? host_raw + c++ * per_expert : hot_buffer + h++ * per_expert;
            memcpy(target, t->data + k * per_expert, per_expert);
        }
        if (hot_bytes)
            HIP(hipMemcpy(pool, hot_buffer, hot_bytes, hipMemcpyHostToDevice));
        e->placements[i].mapped = host_device;
        e->placements[i].host = host_raw;
        e->placements[i].map = expert_maps + layer * experts;
        e->placements[i].hot = experts - cold_count;
        size_t padded = padded_bytes(cold_bytes);
        host_raw += padded;
        host_device += padded;
        pool += padded_bytes(hot_bytes);
    }
    free(hot_buffer);
    if (max_spill && !getenv("INK_NO_WEIGHT_STAGE")) {
        const size_t upper = 320ul << 20, lower = 24ul << 20;
        size_t stage_bytes = max_spill < lower ? lower : max_spill > upper ? upper : max_spill;
        void *raw = nullptr;
        hipError_t error = hipMalloc(&raw, stage_bytes);
        if (error == hipSuccess) {
            e->weight_stage = keep_gpu(e, raw, false);
            e->weight_stage_bytes = stage_bytes;
            fprintf(stderr, "Expert staging %zu MiB\n", stage_bytes >> 20);
        } else if (error == hipErrorOutOfMemory) {
            (void)hipGetLastError();
        } else {
            hip_check(error, "Expert staging allocation");
        }
    }
    fprintf(stderr, "Weights %zu MiB VRAM, %zu MiB mapped host\n", bytes >> 20, host_bytes >> 20);
}

static const float *layer_weights(Engine *e, int layer, const char *suffix, int size) {
    char name[128];
    snprintf(name, sizeof name, "blk.%d.%s.weight", layer, suffix);
    return weights(e, name, size);
}

static Matrix layer_matrix(Engine *e, int layer, const char *suffix, int cols, int rows, bool routed) {
    char name[128];
    snprintf(name, sizeof name, "blk.%d.%s.weight", layer, suffix);
    return matrix(e, name, cols, rows, routed);
}

static void prepare_layers(Engine *e) {
    for (int i = 0; i < 24; ++i) {
        Layer *l = &e->layers[i];
#define W(name, size) layer_weights(e, i, name, size)
#define M(name, cols, rows) layer_matrix(e, i, name, cols, rows, false)
        l->sliding = i % 6 != 5;
        l->q = M("attn_q", width, heads * head_dim);
        l->k = M("attn_k", width, kv_width);
        l->v = M("attn_v", width, kv_width);
        l->gate = M("attn_gate", width, heads * head_dim);
        l->o = M("attn_output", heads * head_dim, width);
        l->rel = M("attn_rel", width, relative * heads);
        l->sink = M("attn_sink_proj", width, heads);
        l->attn_mix = i ? W("attn_res_query", width * (l->sliding ? 1 : 3)) : nullptr;
        l->ffn_mix = W("ffn_res_query", width);
        l->q_clip = W("attn_q_clip", heads * head_dim);
        l->rel_clip = W("attn_rel_clip", heads * relative);
        l->rel_bias = W("attn_rel_bias", extent * relative);
        l->k_conv = W("attn_k_conv", kv_width * 4);
        l->v_conv = W("attn_v_conv", kv_width * 4);
        l->attn_conv = W("attn_post_conv", width * 4);
        l->ffn_conv = W("ffn_post_conv", width * 4);
        l->ffn_norm = W("ffn_norm", width);
        if (l->sliding) {
            l->q_norm = l->k_norm = l->v_norm = W("attn_norm", width);
        } else {
            l->q_norm = W("attn_q_inp_norm", width);
            l->k_norm = W("attn_k_inp_norm", width);
            l->v_norm = W("attn_v_inp_norm", width);
            l->k_dynamic = M("attn_k_conv_proj", width, 4 * kv_heads);
            l->v_dynamic = M("attn_v_conv_proj", width, 4 * kv_heads);
        }
        l->router = M("ffn_gate_inp", width, experts);
        char router_bias[48];
        snprintf(router_bias, sizeof router_bias, "blk.%d.exp_probs_b.bias", i);
        if (gguf_find_tensor(e->model, router_bias))
            l->router_bias = weights(e, router_bias, experts);
        l->up = layer_matrix(e, i, "ffn_gate_up_exps", width, inner * 2, true);
        l->up.fused_situ = true;
        l->down = layer_matrix(e, i, "ffn_down_exps", inner, width, true);
        if (i >= 6 && i < 18) {
            l->message_query = W("loop_msg_query", 4 * width);
            const char *channels[] = {"q", "k", "v", "ffn"};
            for (int c = 0; c < 4; ++c) {
                char name[48];
                snprintf(name, sizeof name, "loop_%s_ctrl_down", channels[c]);
                l->controllers[c].down = M(name, 2 * width, 64);
                snprintf(name, sizeof name, "loop_%s_ctrl_gain", channels[c]);
                l->controllers[c].gain = M(name, 64, width);
                snprintf(name, sizeof name, "loop_%s_ctrl_forget", channels[c]);
                l->controllers[c].forget = M(name, 64, width);
            }
        }
#undef W
#undef M
    }
    e->embedding_norm = weights(e, "token_embd_norm.weight", width);
    e->output_norm = weights(e, "output_norm.weight", width);
    e->output_query = weights(e, "output_res_query.weight", width);
    e->output = matrix(e, "output.weight", width, e->embeddings->shape[1], false);
}

static size_t cache_head_bytes(bool q8) {
    return q8 ? q8_head_bytes : 2 * head_dim * sizeof(float);
}

enum { history_floats = 48 * 3 * (2 * kv_width + 2 * width) };

static void allocate_sequence(Engine *e, bool require_full, bool q8) {
    enum {
        row_floats = 2 * kv_width,
        histories = 3 * (2 * kv_width + 2 * width),
        full_count = 8
    };
    e->history = GPU(float, history_floats);
    HIP(hipMemset(e->history, 0, history_floats * sizeof(float)));
    int sliding_batch = attention_batch;
#ifdef INK_ROCBLAS
    if (e->blas)
        sliding_batch = blas_attention_batch;
#endif
    // Keep the entire first query's window when writing a full slice to the ring.
    const int sliding_capacity = min_i(e->capacity, extent + min_i(e->max_batch, sliding_batch) - 1);
    float *sliding = GPU(float, (size_t)40 * sliding_capacity * row_floats);
    for (int slot = 0; slot < 48; ++slot) {
        SequenceLayer *s = &e->sequence[slot];
        s->k_history = e->history + slot * histories;
        s->v_history = s->k_history + 3 * kv_width;
        s->attn_history = s->v_history + 3 * kv_width;
        s->ffn_history = s->attn_history + 3 * width;
        if (physical_layer(slot) % 6 != 5) {
            s->cache = (Cache){sliding, nullptr, sliding_capacity, sliding_capacity, 0, false};
            sliding += sliding_capacity * row_floats;
        }
    }

    // hipMemGetInfo is an estimate and other clients can consume VRAM.
    // Retry the contiguous allocation in smaller steps before mapping the tail.
    size_t available, total;
    HIP(hipMemGetInfo(&available, &total));
    const size_t row_bytes = kv_heads * cache_head_bytes(q8);
    const size_t reserve = 448ul << 20;
    const size_t usable = available > reserve ? available - reserve : 0;
    const int budget_rows = usable / row_bytes;
    const int stage_limit = (512ul << 20) / row_bytes;
    bool allow_stage = !require_full && e->max_batch >= 8 && !getenv("INK_NO_KV_STAGE");
    int resident = require_full ? e->capacity : min_i(e->capacity, budget_rows / full_count);
    if (allow_stage && resident < e->capacity && budget_rows > e->capacity) {
        int shared = (budget_rows - e->capacity) / (full_count - 1);
        resident =
            e->capacity - shared <= stage_limit ? shared : (budget_rows - stage_limit) / full_count;
    }
    const char *override = getenv("INK_KV_DEVICE_TOKENS");
    if (!require_full && override) {
        char *end;
        long value = strtol(override, &end, 10);
        if (end == override || *end || value < 0 || value > e->capacity)
            fail("Invalid INK_KV_DEVICE_TOKENS");
        resident = min_i(resident, value);
    }
    void *raw = nullptr;
    int stage_rows = 0;
    while (resident > 0) {
        int staging_budget = budget_rows - resident * full_count;
        stage_rows = allow_stage && staging_budget > 0
                         ? min_i(min_i(e->capacity - resident, stage_limit), staging_budget)
                         : 0;
        size_t bytes = ((size_t)resident * full_count + stage_rows) * row_bytes;
        hipError_t error = hipMalloc(&raw, bytes);
        if (error == hipSuccess)
            break;
        if (require_full || error != hipErrorOutOfMemory)
            hip_check(error, "Full-attention KV allocation");
        (void)hipGetLastError();
        resident -= min_i(resident, 2048);
    }
    // With no room for device rows, read the full cache from mapped host memory.
    if (!resident)
        stage_rows = 0;
    uint8_t *device = raw ? keep_gpu(e, raw, false) : nullptr;
    e->full_device = raw;
    if (stage_rows) {
        e->kv_stage = device + (size_t)resident * full_count * row_bytes;
        e->kv_stage_bytes = (size_t)stage_rows * row_bytes;
        fprintf(stderr, "Prefill KV staging %zu MiB\n", e->kv_stage_bytes >> 20);
    }
    size_t tail_rows = (size_t)(e->capacity - resident) * row_bytes;
    void *host_base = nullptr;
    if (tail_rows)
        HIP(hipHostMalloc(&host_base, tail_rows * full_count, hipHostMallocMapped));
    uint8_t *host = host_base ? keep_gpu(e, host_base, true) : nullptr;
    e->full_host = host_base;
    uint8_t *host_raw = host_base;
    for (int slot = 0; slot < 48; ++slot) {
        if (physical_layer(slot) % 6 != 5)
            continue;
        e->sequence[slot].cache =
            (Cache){device, host, e->capacity, resident, e->capacity - resident, q8};
        e->sequence[slot].host_tail = host_raw;
        if (device)
            device += (size_t)resident * row_bytes;
        if (host) {
            host += tail_rows;
            host_raw += tail_rows;
        }
    }
    fprintf(stderr, "%s full-attention cache per visit %d device tokens, %d mapped host tokens\n",
            q8 ? "Q8_0" : "FP32", resident, e->capacity - resident);
}

static void normalize(Engine *e, float *out, const float *in, const float *weight, int dim, int groups,
                      float clip, bool scale_position) {
    const int *position = scale_position ? e->position_gpu : nullptr;
    LAUNCH(norm, e->n * groups, 1, 1, dim >= 128 ? 128 : 32, 1, &out, &in, &weight, &dim, &groups,
           ARG(float, 1e-6f), &clip, &position);
}

static float *rms(Engine *e, const float *x, const float *scale, int dim, int groups) {
    float *out = TEMP(e->n * dim * groups);
    normalize(e, out, x, scale, dim, groups, 0, false);
    return out;
}

static float *normalized_state(Engine *e, const float *x, bool save) {
    float *out = save ? PERSIST(e->n * width) : TEMP(e->n * width);
    normalize(e, out, x, nullptr, width, 1, 0, false);
    return out;
}

static float *mix_states(Engine *e, States blocks, const float *current, const float *queries,
                         int count) {
    blocks.pointers[blocks.size++] = current;
    float *out = TEMP(e->n * width * count);
    LAUNCH(mix, e->n, count, 1, wave, blocks.size, &out, &blocks, &queries, &count, &e->n);
    return out;
}

static float *multiply(Engine *e, Matrix m, const float *x) {
    float *out = TEMP(e->n * m.rows);
    project(e, m, x, out, e->n, false, 1);
    return out;
}

static void convolve_into(Engine *e, float *out, const float *x, const float *coeff,
                          const float *dynamic, float *history, int dim) {
    LAUNCH(convolve, GRID(dim, 128), e->n, 1, 128, 1, &out, &x, &coeff, &dynamic, &history, &dim,
           &e->n);
    if (e->n > 1)
        ELEMENTS(save_history, dim, &history, &x, &dim, &e->n);
}

static float *convolution(Engine *e, const float *x, const float *coeff, const float *dynamic,
                          float *history, int dim) {
    float *out = TEMP(e->n * dim);
    convolve_into(e, out, x, coeff, dynamic, history, dim);
    return out;
}

static void control(Engine *e, float *out, const float *x, const float *message, Controller c) {
    size_t mark = e->temporary.used;
    int count = e->n * width;
    float *input = TEMP(2 * count);
    LAUNCH(control_input, e->n, 1, 1, 128, 1, &input, &x, &message);
    const float *latent = multiply(e, c.down, input);
    if (e->n == 1 && c.gain.type == 0 && c.forget.type == 0) {
        LAUNCH(control_single, width / 4, 1, 1, 128, 1, &out, &x, &message, &latent, &c.gain,
               &c.forget);
    } else {
        const float *gain = multiply(e, c.gain, latent);
        const float *forget = multiply(e, c.forget, latent);
        ELEMENTS(control_output, count, &out, &x, &message, &gain, &forget, &count);
    }
    e->temporary.used = mark;
}

#ifdef INK_ROCBLAS
static void blas_attention(Engine *e, Cache cache, const float *q, const float *sink, float *out,
                           int start, int count, int window, int first_head, int head_count) {
    int oldest = window && start >= window ? start - window + 1 : 0;
    int keys = start + count - oldest;
    int slots = count * (heads / kv_heads);
    const float scale = 0.08838834764831845f, zero = 0.f, one = 1.f;
    int first_query_head = first_head * (heads / kv_heads);
    int query_heads = head_count * (heads / kv_heads);
    void *pack[] = {&e->blas_query, &q, &count, &first_query_head, ARG(bool, false)};
    launch(e, e->blas_pack, "pack queries", query_heads, count, 1, head_dim, 1, pack);
    // Partition heads to keep the score matrix within the native score workspace.
    size_t workspace =
        (size_t)min_i(e->max_batch, attention_batch) * heads * GRID(e->capacity, span) * part_size;
    int head_batch = min_i(kv_heads, workspace / ((size_t)keys * slots));
    size_t expanded_values = (size_t)keys * 2 * head_dim;
    if (cache.q8)
        head_batch = min_i(head_batch, e->blas_unpack_values / expanded_values);
    int last_head = first_head + head_count;
    for (int first = first_head; first < last_head; first += head_batch) {
        int group = min_i(head_batch, last_head - first);
        float *query = e->blas_query + first * slots * head_dim;
        float *result = e->blas_result + first * slots * head_dim;
        float *denominator = e->blas_denominator + first * slots;
        // For Q8_0, reuse the weight-unpack scratch one head group at a time.
        // The same expanded rows feed both GEMMs.
        const float *blocks[2] = {};
        int sizes[2], pitches[2];
        if (cache.q8) {
            LAUNCH(expand_q8_kv, GRID(keys, 4), group, 1, 128, 1, &e->dequant, &cache, &keys, &first,
                   ARG(bool, false));
            blocks[0] = e->dequant;
            sizes[0] = pitches[0] = keys;
            sizes[1] = pitches[1] = 0;
        } else {
            // Split the range at the ring wrap or device/host boundary.
            int row = window ? oldest % cache.capacity : 0;
            sizes[0] = min_i(keys, cache.resident - row);
            sizes[1] = keys - sizes[0];
            pitches[0] = cache.resident;
            pitches[1] = window ? cache.resident : cache.tail_capacity;
            blocks[0] = (const float *)cache.device +
                        ((size_t)(first - first_head) * pitches[0] + row) * 2 * head_dim;
            const float *tail = window ? cache.device : cache.tail;
            if (sizes[1])
                blocks[1] = tail + (size_t)(first - first_head) * pitches[1] * 2 * head_dim;
        }
        for (int i = 0, offset = 0; i < 2; ++i) {
            int size = sizes[i];
            if (!size)
                continue;
            BLAS(
                rocblas_sgemm_strided_batched(e->blas, rocblas_operation_transpose,
                    rocblas_operation_none, size, slots, head_dim,
                    &scale, blocks[i], 2 * head_dim, (rocblas_stride)pitches[i] * 2 * head_dim, query,
                    head_dim, slots * head_dim, &zero, e->partials + offset, keys,
                    (rocblas_stride)keys * slots, group));
            offset += size;
        }
        void *weight[] = {
            &e->partials, &denominator,        &e->bias, &sink, &keys, &count, &start, &first, &oldest,
            &window,      ARG(void *, nullptr)};
        launch(e, e->blas_weight, "weight attention", slots * group, 1, 1, 256, 1, weight);
        for (int i = 0, offset = 0; i < 2; ++i) {
            int size = sizes[i];
            if (!size)
                continue;
            BLAS(
                rocblas_sgemm_strided_batched(e->blas, rocblas_operation_none,
                    rocblas_operation_none, head_dim, slots, size, &one,
                    blocks[i] + head_dim, 2 * head_dim, (rocblas_stride)pitches[i] * 2 * head_dim,
                    e->partials + offset, keys, (rocblas_stride)keys * slots, i ? &one : &zero, result,
                    head_dim, head_dim * slots, group));
            offset += size;
        }
    }
    void *unpack[] = {&out, &e->blas_result, &e->blas_denominator, &count, &first_query_head};
    launch(e, e->blas_unpack, "unpack attention", query_heads, count, 1, head_dim, 1, unpack);
}

static void blas_attention_f16(Engine *e, int first, int group, const uint16_t *kv, int pitch,
                               const float *q, const float *sink, float *out, int start, int count,
                               uint16_t *probabilities) {
    int first_query_head = first * (heads / kv_heads);
    int query_heads = group * (heads / kv_heads);
    int keys = start + count;
    int slots = count * (heads / kv_heads);
    rocblas_stride kv_stride = (rocblas_stride)pitch * 2 * head_dim;
    rocblas_stride score_stride = (rocblas_stride)keys * slots;
    rocblas_stride query_stride = (rocblas_stride)slots * head_dim;
    const float scale = 0.08838834764831845f, zero = 0.f, one = 1.f;
    uint16_t *query = (uint16_t *)e->blas_query + first * query_stride;
    float *result = e->blas_result + first * query_stride;
    float *denominator = e->blas_denominator + first * slots;
    void *pack[] = {&e->blas_query, &q, &count, &first_query_head, ARG(bool, true)};
    launch(e, e->blas_pack, "pack FP16 queries", query_heads, count, 1, head_dim, 1, pack);
    BLAS(
        rocblas_gemm_strided_batched_ex(e->blas, rocblas_operation_transpose,
            rocblas_operation_none, keys, slots, head_dim, &scale, kv,
            rocblas_datatype_f16_r, 2 * head_dim, kv_stride, query, rocblas_datatype_f16_r, head_dim,
            query_stride, &zero, e->partials, rocblas_datatype_f32_r, keys, score_stride, e->partials,
            rocblas_datatype_f32_r, keys, score_stride, group, rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0));
    void *weight[] = {&e->partials, &denominator, &e->bias,    &sink,       &keys,         &count,
                      &start,       &first,       ARG(int, 0), ARG(int, 0), &probabilities};
    launch(e, e->blas_weight, "FP16 attention probabilities", slots * group, 1, 1, 256, 1, weight);
    BLAS(
        rocblas_gemm_strided_batched_ex(e->blas, rocblas_operation_none,
            rocblas_operation_none, head_dim, slots, keys, &one,
            kv + head_dim, rocblas_datatype_f16_r, 2 * head_dim, kv_stride, probabilities,
            rocblas_datatype_f16_r, keys, score_stride, &zero, result, rocblas_datatype_f32_r, head_dim,
            query_stride, result, rocblas_datatype_f32_r, head_dim, query_stride, group,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    void *unpack[] = {&out, &e->blas_result, &e->blas_denominator, &count, &first_query_head};
    launch(e, e->blas_unpack, "unpack attention", query_heads, count, 1, head_dim, 1, unpack);
}

static void blas_q8_prefill(Engine *e, const Layer *layer, Cache cache, const float *query,
                            const float *relative_query, const float *sink, float *out, int key_count,
                            int head_batch, uint16_t *probabilities) {
    bool half = probabilities != nullptr;
    for (int first = 0; first < kv_heads; first += head_batch) {
        int group = min_i(head_batch, kv_heads - first);
        int first_query_head = first * (heads / kv_heads);
        LAUNCH(expand_q8_kv, GRID(key_count, 4), group, 1, 128, 1, &e->dequant, &cache, &key_count,
               &first, &half);
        Cache expanded = {e->dequant, nullptr, key_count, key_count, 0, false};
        for (int offset = 0; offset < e->n; offset += blas_attention_batch) {
            int count = min_i(blas_attention_batch, e->n - offset);
            const float *r = relative_query + offset * heads * relative;
            const float *q = query + offset * heads * head_dim;
            const float *s = sink + offset * heads;
            float *result = out + offset * heads * head_dim;
            LAUNCH(relative_scores, extent / 128, group * (heads / kv_heads), count, 128, 1, &e->bias,
                   &r, (void *)&layer->rel_bias, &first_query_head);
            if (half)
                blas_attention_f16(e, first, group, (const uint16_t *)e->dequant, key_count, q, s,
                                   result, e->next_pos + offset, count, probabilities);
            else
                blas_attention(e, expanded, q, s, result, e->next_pos + offset, count, 0, first, group);
        }
    }
}
#endif

static void merge_attention(Engine *e, hipFunction_t kernel, float *output, int count, int splits) {
    unsigned shared = splits >= 64 ? splits * sizeof(float) : 0;
    void *args[] = {&output, &e->partials, &splits};
    HIP(hipModuleLaunchKernel(kernel, count * heads, 1, 1, head_dim, 1, 1, shared, e->stream,
                              args, nullptr));
}

static void replay_q8_prefill(Engine *e, const SequenceLayer *s, Cache cache, int offset, int count,
                             int splits, hipFunction_t merge, const float *output, void **args) {
    enum { replay_tile = 8 };
    hipModule_t module;
    hipFunction_t read;
    HIP(hipModuleLoad(&module, e->q8_replay_kernels));
    HIP(hipModuleGetFunction(&read, module, "attention_prefill_q8_half"));
    size_t values = (size_t)count * heads * head_dim;
    float *device;
    HIP(hipMalloc((void **)&device, values * sizeof *device));
    // Use the same merge kernel to isolate the read kernel on the live inputs.
    launch(e, read, "replay eight-query Q8_0 prefill", kv_heads, GRID(count, replay_tile), splits,
           replay_tile * wave, 1, args);
    merge_attention(e, merge, device, count, splits);
    HIP(hipStreamSynchronize(e->stream));
    float *actual = allocate(values, sizeof *actual), *reference = allocate(values, sizeof *reference);
    HIP(hipMemcpy(actual, output, values * sizeof *actual, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(reference, device, values * sizeof *reference, hipMemcpyDeviceToHost));
    size_t different = 0, nonfinite = 0;
    double max_delta = 0;
    for (size_t i = 0; i < values; ++i) {
        different += memcmp(actual + i, reference + i, sizeof *actual) != 0;
        if (isfinite(actual[i]) && isfinite(reference[i]))
            max_delta = fmax(max_delta, fabs((double)actual[i] - reference[i]));
        else
            ++nonfinite;
    }
    fprintf(stderr,
            "Q8_0 prefill replay visit %td [%d,%d), batch=%d, batch-start=%d, offset=%d, splits=%d, "
            "capacity=%d, prefix-pitch=%zu B, tail-pitch=%zu B, staged=%s, "
            "different=%zu/%zu, nonfinite=%zu, max-finite-delta=%.9g\n",
            s - e->sequence, e->q8_replay_at, e->q8_replay_at + count, e->n, e->next_pos, offset,
            splits, cache.capacity, (size_t)cache.resident * q8_head_bytes,
            (size_t)cache.tail_capacity * q8_head_bytes,
            e->kv_stage && cache.tail == e->kv_stage ? "yes" : "no", different, values, nonfinite,
            max_delta);
    free(actual);
    free(reference);
    HIP(hipFree(device));
    HIP(hipModuleUnload(module));
    if (different || nonfinite)
        fail("Q8_0 prefill replay output differs or contains nonfinite values");
    e->q8_replay_kernels = nullptr;
}

static void attention(Engine *e, const Layer *l, SequenceLayer *s, float *const input[3], float *out) {
    mark(e, PROFILE_MISC);
    float *q = multiply(e, l->q, input[0]);
    const float *raw_k = multiply(e, l->k, input[1]);
    const float *k_taps = l->sliding ? nullptr : multiply(e, l->k_dynamic, input[1]);
    const float *raw_v = multiply(e, l->v, input[2]);
    const float *v_taps = l->sliding ? nullptr : multiply(e, l->v_dynamic, input[2]);
    float *r = multiply(e, l->rel, input[0]);
    const float *sink = multiply(e, l->sink, input[0]);

    bool scale_position = !l->sliding;
    normalize(e, q, q, l->q_clip, head_dim, heads, 22.62741661f, scale_position);
    normalize(e, r, r, l->rel_clip, relative, heads, 8.f, scale_position);
    float *k = nullptr, *v = nullptr;
    if (e->n == 1) {
        LAUNCH(kv_single, kv_heads, 1, 1, head_dim, 1, &s->cache, &raw_k, &raw_v, (void *)&l->k_conv,
               (void *)&l->v_conv, &k_taps, &v_taps, &s->k_history, &s->v_history, &e->position_gpu);
        mark(e, PROFILE_ATTN_PROJECTIONS);
    } else {
        k = convolution(e, raw_k, l->k_conv, k_taps, s->k_history, kv_width);
        v = convolution(e, raw_v, l->v_conv, v_taps, s->v_history, kv_width);
        normalize(e, k, k, nullptr, head_dim, kv_heads, 22.62741661f, false);
        v = rms(e, v, nullptr, head_dim, kv_heads);
        mark(e, PROFILE_ATTN_PROJECTIONS);
        if (!l->sliding)
            LAUNCH(save_kv, kv_width / 128, e->n, 1, 128, 1, &s->cache, &k, &v, &e->position_gpu,
                   ARG(int, 0));
    }
    Cache attention_cache = s->cache;
    enum {
        flash_min_batch = 8,
        flash_span = 1024
    };
    int window = l->sliding ? extent : 0;
    bool flash_half = e->q8_flash_half && !window && attention_cache.q8 && e->n >= flash_min_batch;
    bool detail_attention = flash_half && e->profile && e->profile->detail_attention;
    int tail_positions = e->next_pos + e->n - attention_cache.resident;
    if (detail_attention)
        mark(e, PROFILE_ATTN_GLOBAL);
    if (e->n >= 8 && s->host_tail && e->kv_stage && tail_positions > 0) {
        size_t row = cache_head_bytes(attention_cache.q8);
        size_t pitch = e->kv_stage_bytes / kv_heads;
        size_t width_bytes = (size_t)tail_positions * row;
        if (width_bytes <= pitch) {
            // Stage the active positions from each KV head. Each head's keys
            // and values remain contiguous for the attention kernels.
            HIP(hipMemcpy2DAsync(e->kv_stage, pitch, s->host_tail, attention_cache.tail_capacity * row,
                                 width_bytes, kv_heads, hipMemcpyHostToDevice, e->stream));
            if (detail_attention)
                mark(e, PROFILE_ATTN_STAGE);
            attention_cache.tail = e->kv_stage;
            attention_cache.tail_capacity = pitch / row;
        }
    }
    int values = e->n * heads * head_dim;
    float *result = TEMP(values);
    int offset = 0;
#ifdef INK_ROCBLAS
    int keys_in_batch = e->next_pos + e->n;
    int expanded_heads = 0;
    if (!flash_half && e->blas && e->expand_q8_once && attention_cache.q8 && e->n >= 64)
        expanded_heads =
            min_i(kv_heads, e->blas_unpack_values / ((size_t)keys_in_batch * 2 * head_dim));
    uint16_t *probabilities = nullptr;
    size_t attention_scratch = e->temporary.used;
    if (!flash_half && e->blas && e->blas_attention_f16 && attention_cache.q8 && e->n >= 64) {
        size_t scores_per_head =
            (size_t)keys_in_batch * min_i(e->n, blas_attention_batch) * (heads / kv_heads);
        size_t probability_words = (scores_per_head + 1) / 2;
        size_t score_workspace =
            (size_t)min_i(e->max_batch, attention_batch) * heads * GRID(e->capacity, span) * part_size;
        size_t remaining = e->temporary.limit - attention_scratch;
        int half_heads = min_i(kv_heads, e->blas_unpack_values / ((size_t)keys_in_batch * head_dim));
        half_heads = min_i(half_heads, score_workspace / scores_per_head);
        half_heads = min_i(half_heads, (remaining & ~(size_t)63) / probability_words);
        if (half_heads) {
            probabilities = (uint16_t *)TEMP(half_heads * probability_words);
            expanded_heads = half_heads;
        }
    }
    if (expanded_heads) {
        blas_q8_prefill(e, l, attention_cache, q, r, sink, result, keys_in_batch, expanded_heads,
                        probabilities);
        e->temporary.used = attention_scratch;
        offset = e->n;
    }
#endif
    for (int count; offset < e->n; offset += count) {
        count = min_i(attention_batch, e->n - offset);
#ifdef INK_ROCBLAS
        int wide = min_i(blas_attention_batch, e->n - offset);
        int wide_limit = e->next_pos + offset + wide;
        bool use_blas = !flash_half && e->blas && wide >= 64 &&
                        (attention_cache.q8 ? (size_t)wide_limit * 2 * head_dim <= e->blas_unpack_values
                                            : (window || wide_limit <= attention_cache.resident ||
                                               (e->kv_stage && attention_cache.tail == e->kv_stage)));
        if (use_blas)
            count = wide;
#endif
        if (flash_half) {
            int budget = min_i(e->max_batch, attention_batch) * GRID(e->capacity, span);
            count = min_i(min_i(128, e->n - offset), budget / GRID(e->next_pos + e->n, flash_span));
        }
        if (l->sliding && k) {
            const float *k_slice = k + offset * kv_width;
            const float *v_slice = v + offset * kv_width;
            LAUNCH(save_kv, kv_width / 128, count, 1, 128, 1, &s->cache, &k_slice, &v_slice,
                   &e->position_gpu, &offset);
        }
        int start = e->next_pos + offset;
        int limit = start + count;
        int keys = window ? min_i(window + min_i(query_tile, count) - 1, limit) : limit;
        bool tiled_decode = e->tile_q8_decode && attention_cache.q8 && e->n == 1;
        int splits = GRID(keys, flash_half ? flash_span : tiled_decode ? e->q8_decode_span : span);
        const float *rel_slice = r + offset * heads * relative;
        const float *query = q + offset * heads * head_dim;
        const float *sink_slice = sink + offset * heads;
        float *slice_result = result + offset * heads * head_dim;
        if (!tiled_decode && !flash_half)
            LAUNCH(relative_scores, extent / 128, heads, count, 128, 1, &e->bias, &rel_slice,
                   (void *)&l->rel_bias, ARG(int, 0));
#ifdef INK_ROCBLAS
        if (use_blas) {
            blas_attention(e, attention_cache, query, sink_slice, slice_result, start, count, window, 0,
                           kv_heads);
            continue;
        }
#endif
        hipFunction_t merge =
            e->kernels[splits >= 64 ? K_attention_merge_long : K_attention_merge];
        if (flash_half) {
            int split_span = flash_span;
            void *args[] = {&e->partials, &attention_cache, &query, &rel_slice, (void *)&l->rel_bias,
                            &sink_slice, &e->position_gpu, &offset, &count, &split_span};
            launch(e, e->kernels[K_attention_prefill_q8_half], "attention_prefill_q8_half",
                   kv_heads, GRID(count, q8_query_tile), splits, q8_query_tile * wave, 1, args);
            if (detail_attention)
                mark(e, PROFILE_ATTN_READ);
            merge_attention(e, merge, slice_result, count, splits);
            if (detail_attention)
                mark(e, PROFILE_ATTN_MERGE);
            if (e->q8_replay_kernels && start == e->q8_replay_at)
                replay_q8_prefill(e, s, attention_cache, offset, count, splits, merge, slice_result,
                                  args);
            continue;
        } else if (tiled_decode) {
            LAUNCH(attention_decode_q8, kv_heads, 1, splits, wave, 1, &e->partials, &attention_cache,
                   &query, &rel_slice, (void *)&l->rel_bias, &sink_slice, &e->position_gpu,
                   &e->q8_decode_span);
        } else if (count == 1) {
            if (!window && splits >= 64 && e->enable_gqa_decode) {
                LAUNCH(attention_decode_gqa, kv_heads, 1, splits, wave, 1, &e->partials,
                       &attention_cache, &query, &e->bias, &sink_slice, &e->position_gpu, &offset,
                       &window);
            } else {
                LAUNCH(attention_parts, heads, 1, splits, wave, 1, &e->partials, &attention_cache,
                       &query, &e->bias, &sink_slice, &e->position_gpu, &offset, &window);
            }
        } else {
            LAUNCH(attention_prefill, kv_heads, GRID(count, query_tile), splits, wave * query_tile, 1,
                   &e->partials, &attention_cache, &query, &e->bias, &sink_slice, &e->position_gpu,
                   &offset, &window, &count);
        }
        merge_attention(e, merge, slice_result, count, splits);
    }
    mark(e, l->sliding ? PROFILE_ATTN_SLIDING : PROFILE_ATTN_GLOBAL);
    const float *gate = multiply(e, l->gate, input[0]);
    ELEMENTS(gate_attention, values, &result, &gate, &values);
    convolve_into(e, out, multiply(e, l->o, result), l->attn_conv, nullptr, s->attn_history, width);
    mark(e, PROFILE_ATTN_OUTPUT);
}

static void feed_forward(Engine *e, const Layer *l, SequenceLayer *s, float *x, float *cur,
                         const float *residual, int slot) {
    mark(e, PROFILE_MISC);
    const float *input = rms(e, x, l->ffn_norm, width, 1);
    const float *router = multiply(e, l->router, input);
    if (e->n > 1)
        HIP(hipMemsetAsync(e->counts, 0, experts * sizeof(int), e->stream));
    unsigned *usage = e->expert_usage ? e->expert_usage + slot * experts : nullptr;
    LAUNCH(route, e->n, 1, 1, experts, 1, &router, (void *)&l->router_bias, &e->ids,
           &e->routing_weights, &e->counts, &e->pairs, &e->n, &usage);
#ifdef INK_ROCBLAS
    if (e->blas && e->n >= blas_expert_min_batch)
        prepare_expert_blas(e);
#endif
    mark(e, PROFILE_ROUTING);
    int hidden_size = e->n * selected * inner;
    float *hidden = TEMP(hidden_size);
    project(e, l->up, input, hidden, e->n, true, selected);
    float *down = TEMP((size_t)e->n * selected * width);
    project(e, l->down, hidden, down, e->n, true, 1);
    int elements = e->n * width;
    if (e->n == 1) {
        ELEMENTS(expert_output_single, width, &cur, &residual, &down, &e->routing_weights,
                 (void *)&l->ffn_conv, &s->ffn_history);
    } else {
        float *out = TEMP(elements);
        ELEMENTS(combine, elements, &out, &down, &e->routing_weights, &elements);
        out = convolution(e, out, l->ffn_conv, nullptr, s->ffn_history, width);
        ELEMENTS(add, elements, &cur, &residual, &out, &elements);
    }
    mark(e, PROFILE_EXPERTS);
}

static void visit(Engine *e, int slot, float *cur, States *blocks, const States *bank) {
    const int physical = physical_layer(slot);
    const Layer *l = &e->layers[physical];
    SequenceLayer *s = &e->sequence[slot];
    e->temporary.used = 0;
    int elements = e->n * width;
    bool new_block = physical % 6 == 0;
    float *retained = TEMP(elements);
    float *message = nullptr;
    if (bank) {
        States prior = *bank;
        const float *previous_end = prior.pointers[--prior.size];
        message = mix_states(e, prior, previous_end, l->message_query, 4);
    }
    size_t attention_mark = e->temporary.used;
    const float *state = l->attn_mix || new_block ? normalized_state(e, cur, new_block) : nullptr;
    float *input[3] = {cur, cur, cur};
    if (l->attn_mix) {
        float *mixed = mix_states(e, *blocks, state, l->attn_mix, l->sliding ? 1 : 3);
        if (l->sliding && message) {
            input[0] = mixed;
            for (int i = 1; i < 3; ++i)
                input[i] = TEMP(elements);
        } else {
            for (int i = 0; i < 3; ++i)
                input[i] = mixed + (l->sliding ? 0 : i * elements);
        }
    }
    if (message)
        for (int i = 2; i >= 0; --i)
            control(e, input[i], l->sliding ? input[0] : input[i], message + i * elements,
                    l->controllers[i]);
    input[0] = rms(e, input[0], l->q_norm, width, 1);
    if (l->sliding && !message) {
        input[1] = input[2] = input[0];
    } else {
        input[1] = rms(e, input[1], l->k_norm, width, 1);
        input[2] = rms(e, input[2], l->v_norm, width, 1);
    }
    attention(e, l, s, input, retained);
    if (new_block)
        blocks->pointers[blocks->size++] = state;
    else
        ELEMENTS(add, elements, &retained, &retained, &cur, &elements);
    e->temporary.used = attention_mark;
    const float *ffn_state = normalized_state(e, retained, false);
    float *ffn = mix_states(e, *blocks, ffn_state, l->ffn_mix, 1);
    if (message)
        control(e, ffn, ffn, message + 3 * elements, l->controllers[3]);
    feed_forward(e, l, s, ffn, cur, retained, slot);
}

Engine *engine_open(const Gguf *model, EngineOptions opt) {
    int context = opt.context, batch = opt.batch;
    bool q8_kv = opt.q8_kv;
    if (context <= 0 || batch <= 0 || batch > max_prefill_batch)
        fail("Invalid context or microbatch capacity");
    Engine *e = allocate(1, sizeof *e);
    e->model = model;
    e->embeddings = gguf_tensor(model, "token_embd.weight");
    e->capacity = context;
    e->max_batch = batch;
    e->adaptive_kv = opt.adaptive_kv;
    e->expert_profile = opt.profile;
    e->q8_flash_half = q8_kv && (opt.tuned_serve || getenv("INK_Q8_FLASH_F16"));
    e->q8_replay_kernels = getenv("INK_Q8_PREFILL_REPLAY");
    const char *replay_at = getenv("INK_Q8_PREFILL_REPLAY_AT");
    if (e->q8_replay_kernels || replay_at) {
        if (!e->q8_replay_kernels || !*e->q8_replay_kernels || !replay_at || !e->q8_flash_half)
            fail("Q8_0 prefill replay requires a code object, slice start, --q8-kv and INK_Q8_FLASH_F16");
        char *end;
        long value = strtol(replay_at, &end, 10);
        if (end == replay_at || *end || value < 0 || value >= context)
            fail("INK_Q8_PREFILL_REPLAY_AT must be a position within the context");
        e->q8_replay_at = value;
    }
    e->vocab = gguf_u32(model, "inkling2_loop.vocab_size_unpadded");
    check_model(e);

    hipDeviceProp_t prop;
    HIP(hipGetDeviceProperties(&prop, 0));
    if (strncmp(prop.gcnArchName, "gfx1030", 7) || prop.warpSize != wave)
        fail("Expected a wave32 gfx1030-compatible GPU");
    fprintf(stderr, "GPU %s (%s)\n", prop.name, prop.gcnArchName);
    HIP(hipStreamCreateWithFlags(&e->stream, hipStreamNonBlocking));
    bool detail_experts = getenv("INK_PROFILE_EXPERTS") != nullptr;
    bool detail_attention = getenv("INK_PROFILE_ATTENTION") != nullptr;
    if (getenv("INK_PROFILE") || detail_experts || detail_attention) {
        e->profile = allocate(1, sizeof *e->profile);
        e->profile->detail_experts = detail_experts;
        e->profile->detail_attention = detail_attention;
        reserve_profile_marks(e->profile, profile_marks);
    }
#ifdef INK_ROCBLAS
    if ((opt.blas_prefill && batch >= 128) || (opt.tuned_serve && batch >= blas_expert_min_batch)) {
        BLAS(rocblas_create_handle(&e->blas));
        BLAS(rocblas_set_stream(e->blas, e->stream));
        BLAS(rocblas_set_atomics_mode(e->blas, rocblas_atomics_not_allowed));
        size_t values = blas_attention_batch * heads * head_dim;
        bool expert_blas = batch >= blas_expert_min_batch;
        e->expert_transpose = expert_blas && (opt.tuned_serve || getenv("INK_EXPERT_TRANSPOSE"));
        e->compact_experts = expert_blas && (opt.tuned_serve || getenv("INK_EXPERT_COMPACT"));
        size_t unpack_values =
            expert_blas ? blas_expert_group * width * (2 * inner) : dense_unpack_limit;
        size_t expert_values = expert_blas ? blas_expert_group * blas_expert_tile * width : 0;
        e->blas_unpack_values = unpack_values;
        e->expand_q8_once = getenv("INK_Q8_EXPAND_ONCE") != nullptr;
        e->blas_attention_f16 = q8_kv && getenv("INK_Q8_ATTN_F16");
        e->dequant =
            GPU(float, unpack_values + 2 * values + blas_attention_batch * heads + 2 * expert_values);
        e->blas_query = e->dequant + unpack_values;
        e->blas_result = e->blas_query + values;
        e->blas_denominator = e->blas_result + values;
        if (expert_blas) {
            e->blas_inputs = e->blas_denominator + blas_attention_batch * heads;
            e->blas_outputs = e->blas_inputs + expert_values;
            HIP(hipHostMalloc((void **)&e->blas_counts, 2 * experts * sizeof(int),
                              hipHostMallocDefault));
            e->blas_order = e->blas_counts + experts;
            e->blas_order_gpu = GPU(int, experts);
        }
    }
#else
    if (opt.blas_prefill)
        fail("--blas-prefill requires a build with INK_ROCBLAS=1");
#endif
    prepare_kernels(e, opt.kernels);
    if (!opt.gpu_kv)
        upload_weights(e, false, nullptr);
    e->temporary.limit = (size_t)batch * temporary_per_token;
#ifdef INK_ROCBLAS
    if (e->blas_attention_f16 && !e->q8_flash_half)
        e->temporary.limit = (size_t)batch * 64000;
#endif
    e->persistent.limit = (size_t)batch * width * 12;
    e->temporary.base = GPU(float, e->temporary.limit);
    e->persistent.base = GPU(float, e->persistent.limit);
    e->partials =
        GPU(float, (size_t)min_i(batch, attention_batch) * heads * GRID(context, span) * part_size);
    int bias_batch = attention_batch;
#ifdef INK_ROCBLAS
    if (e->blas)
        bias_batch = blas_attention_batch;
#endif
    e->bias = GPU(float, (size_t)min_i(batch, bias_batch) * heads * extent);
    size_t embedding_bytes = batch * e->embeddings->row_bytes;
    e->embedding_stage = GPU(uint8_t, embedding_bytes);
    HIP(hipHostMalloc((void **)&e->embedding_data, embedding_bytes, hipHostMallocDefault));
    const char *graph = getenv("INK_GRAPH");
    e->enable_gqa_decode = !getenv("INK_NO_GQA_DECODE");
    e->tile_q8_decode = q8_kv && (opt.tuned_serve || getenv("INK_Q8_DECODE_TILE"));
    e->q8_decode_span = opt.tuned_serve && e->tile_q8_decode ? 384 : span;
    const char *decode_span = e->tile_q8_decode ? getenv("INK_Q8_DECODE_SPAN") : nullptr;
    if (decode_span) {
        char *end;
        long value = strtol(decode_span, &end, 10);
        if (end == decode_span || *end || value < span || value > 512 || value % 4)
            fail("INK_Q8_DECODE_SPAN must be a multiple of four between 128 and 512");
        e->q8_decode_span = value;
    }
    e->enable_graph = !e->profile && (!graph || strcmp(graph, "0"));
    e->position_gpu = GPU(int, 1);
    HIP(hipHostMalloc((void **)&e->position_host, sizeof(int), hipHostMallocDefault));
    HIP(hipHostMalloc((void **)&e->logits_host, e->vocab * sizeof(float), hipHostMallocDefault));
    e->logits_gpu = GPU(float, e->embeddings->shape[1]);
    e->ids = GPU(int, batch *selected);
    e->counts = GPU(int, experts);
    e->pairs = GPU(int, batch *experts);
    e->routing_weights = GPU(float, batch *selected);
    if (opt.record_experts || opt.adaptive_kv) {
        e->record_experts = opt.record_experts;
        e->expert_usage = GPU(unsigned, 48 * experts);
        HIP(hipMemset(e->expert_usage, 0, 48 * experts * sizeof(unsigned)));
    }
    allocate_sequence(e, opt.gpu_kv, q8_kv);
    if (opt.gpu_kv)
        upload_weights(e, true, opt.profile);
    prepare_layers(e);
    if (opt.tuned_serve) {
        const char *prefill = "native";
#ifdef INK_ROCBLAS
        if (e->blas)
            prefill = e->compact_experts ? "rocBLAS with transposed, compact experts" : "rocBLAS";
#endif
        fprintf(stderr, "Serve context %d, batch %d, %s prefill, packed-half global attention, "
                        "Q8_0 decode span %d\n", context, batch, prefill, e->q8_decode_span);
    }
    return e;
}

#ifdef INK_ROCBLAS
static void close_blas(Engine *e) {
    if (!e->blas)
        return;
    BLAS(rocblas_destroy_handle(e->blas));
    e->blas = nullptr;
    release_gpu(e, e->dequant);
    if (e->blas_counts)
        HIP(hipHostFree(e->blas_counts));
    release_gpu(e, e->blas_order_gpu);
}
#endif

bool engine_decode_needs_migration(const Engine *e, int tokens) {
    if (!e->adaptive_kv || !e->full_host || tokens <= 0)
        return false;
    int limit = e->next_pos + min_i(tokens, e->capacity - e->next_pos);
    return limit > e->sequence[5].cache.resident;
}

bool engine_prepare_decode(Engine *e, int tokens) {
#ifdef INK_ROCBLAS
    if (tokens > 0)
        close_blas(e);
#endif
    if (!engine_decode_needs_migration(e, tokens))
        return false;
    int resident = e->sequence[5].cache.resident;

    HIP(hipStreamSynchronize(e->stream));
    if (e->decode_graph) {
        HIP(hipGraphExecDestroy(e->decode_graph));
        e->decode_graph = nullptr;
    }

    // Prefill and decode share the same histories and packed weights, but
    // decode needs a fraction of the activation and attention workspace.
    release_gpu(e, e->temporary.base);
    release_gpu(e, e->persistent.base);
    release_gpu(e, e->partials);
    release_gpu(e, e->bias);
    e->temporary.limit = temporary_per_token;
    e->persistent.limit = width * 12;
    e->temporary.base = GPU(float, e->temporary.limit);
    e->persistent.base = GPU(float, e->persistent.limit);
    e->partials = GPU(float, (size_t)heads *GRID(e->capacity, span) * part_size);
    e->bias = GPU(float, (size_t)heads *extent);
    e->max_batch = 1;

    // Continue with the same packed K/V values and convolution history.
    // Releasing the packed weight pool makes room for the complete cache.
    release_gpu(e, e->weight_pool);
    bool q8 = e->sequence[5].cache.q8;
    const size_t head_row_bytes = cache_head_bytes(q8);
    const size_t limit_per_visit = (size_t)e->capacity * kv_heads * head_row_bytes;
    uint8_t *replacement = GPU(uint8_t, 8 * limit_per_visit);
    int device_rows = min_i(e->next_pos, resident);
    int host_rows = e->next_pos - device_rows;
    uint8_t *slot_storage = replacement;
    const size_t output_pitch = e->capacity * head_row_bytes;
    for (int slot = 0; slot < 48; ++slot) {
        if (physical_layer(slot) % 6 != 5)
            continue;
        SequenceLayer *s = &e->sequence[slot];
        if (device_rows)
            HIP(hipMemcpy2DAsync(slot_storage, output_pitch, s->cache.device, resident * head_row_bytes,
                                 device_rows * head_row_bytes, kv_heads, hipMemcpyDeviceToDevice,
                                 e->stream));
        if (host_rows)
            HIP(hipMemcpy2DAsync(slot_storage + device_rows * head_row_bytes, output_pitch,
                                 s->host_tail, s->cache.tail_capacity * head_row_bytes,
                                 host_rows * head_row_bytes, kv_heads, hipMemcpyHostToDevice,
                                 e->stream));
        s->cache = (Cache){slot_storage, nullptr, e->capacity, e->capacity, 0, q8};
        s->host_tail = nullptr;
        slot_storage += limit_per_visit;
    }
    HIP(hipStreamSynchronize(e->stream));
    if (e->full_device)
        release_gpu(e, e->full_device);
    release_gpu(e, e->full_host);
    e->full_host = nullptr;
    e->full_device = replacement;
    e->kv_stage = nullptr;
    free(e->device);
    free(e->placements);
    upload_weights(e, true, e->expert_profile);
    prepare_layers(e);
    fprintf(stderr, "%s cache moved to VRAM for decode\n", q8 ? "Q8_0" : "FP32");
    return true;
}

void engine_profile_window(Engine *e, const char *phase, int start, int count) {
    Profile *p = e->profile;
    if (!p)
        return;
    const char *labels[PROFILE_COUNT] = {
        "other", "qkvr", "sliding-attention", "global-attention", "attention-output", "router",
        "experts", "expert-unpack", "expert-gather", "expert-gemm", "expert-scatter",
        "global-kv-stage", "global-read", "global-merge"};
    fprintf(stderr, "GPU profile %s [%d,%d) ms", phase, start, start + count);
    for (int i = 0; i < PROFILE_COUNT; ++i) {
        if (!profile_category(p, i))
            continue;
        double total = p->total[0][i] + p->total[1][i];
        fprintf(stderr, " %s=%.3f", labels[i], total - p->reported[i]);
        p->reported[i] = total;
    }
    if (p->expert_rows_padded) {
        fprintf(stderr, " expert-rows=%zu/%zu", p->expert_rows, p->expert_rows_padded);
        p->expert_rows = p->expert_rows_padded = 0;
    }
    fputc('\n', stderr);
}

void engine_close(Engine *e) {
    HIP(hipStreamSynchronize(e->stream));
    if (e->q8_replay_kernels)
        fail("Q8_0 prefill replay did not reach a slice starting at %d", e->q8_replay_at);
    if (e->profile) {
        const char *labels[PROFILE_COUNT] = {"other",
                                             "QKVR projections/norms",
                                             "sliding attention scores",
                                             "global attention scores",
                                             "attention gate/output",
                                             "router",
                                             "expert projections/activation",
                                             "expert unpack",
                                             "expert gather",
                                             "expert GEMM",
                                             "expert scatter",
                                             "global KV staging",
                                             "global packed-half attention",
                                             "global partial merge"};
        for (int kind = 0; kind < 2; ++kind) {
            unsigned batches = e->profile->batches[kind];
            if (!batches)
                continue;
            for (int i = 0; i < PROFILE_COUNT; ++i)
                if (profile_category(e->profile, i))
                    fprintf(stderr, "GPU profile %s, %s %.3f ms/batch\n", kind ? "single" : "prefill",
                            labels[i], e->profile->total[kind][i] / batches);
        }
        for (unsigned i = 0; i < e->profile->capacity; ++i)
            HIP(hipEventDestroy(e->profile->marks[i].event));
        free(e->profile->marks);
        free(e->profile);
    }
    if (e->record_experts) {
        unsigned counts[48][experts];
        HIP(hipMemcpy(counts, e->expert_usage, sizeof counts, hipMemcpyDeviceToHost));
        FILE *file = fopen(e->record_experts, "w");
        if (!file)
            fail("Cannot write expert profile %s", e->record_experts);
        for (int slot = 0; slot < 48; ++slot)
            for (int k = 0; k < experts; ++k)
                if (counts[slot][k])
                    fprintf(file, "%d %d %u\n", slot, k, counts[slot][k]);
        if (ferror(file) || fclose(file))
            fail("Cannot write expert profile %s", e->record_experts);
    }
    if (e->decode_graph)
        HIP(hipGraphExecDestroy(e->decode_graph));
    HIP(hipHostFree(e->position_host));
    HIP(hipHostFree(e->logits_host));
#ifdef INK_ROCBLAS
    close_blas(e);
#endif
    HIP(hipModuleUnload(e->module));
    HIP(hipStreamDestroy(e->stream));
    HIP(hipHostFree(e->embedding_data));
    for (size_t i = e->allocation_count; i > 0; --i) {
        if (e->allocations[i - 1].mapped)
            HIP(hipHostFree(e->allocations[i - 1].ptr));
        else
            HIP(hipFree(e->allocations[i - 1].ptr));
    }
    free(e->placements);
    free(e->device);
    free(e);
}

int engine_position(const Engine *e) {
    return e->next_pos;
}
int engine_vocab(const Engine *e) {
    return e->vocab;
}
int engine_global_kv_device_tokens(const Engine *e) {
    return e->sequence[5].cache.resident;
}

void engine_reset(Engine *e) {
    if (!e->next_pos)
        return;
    // Attention bounds every read by the current position and overwrites each
    // KV row before reusing it. The convolution kernels also read prior taps.
    HIP(hipMemsetAsync(e->history, 0, history_floats * sizeof(float), e->stream));
    e->next_pos = 0;
}

static void enqueue(Engine *e, int count, int stride, bool produce_logits) {
    HIP(hipMemcpyAsync(e->embedding_stage, e->embedding_data, count * stride, hipMemcpyHostToDevice,
                       e->stream));
    float *raw = TEMP(count * width);
    LAUNCH(embedding, GRID(width, 128), count, 1, 128, 1, &e->embedding_stage, &raw, &stride);
    float *cur = PERSIST(count * width);
    normalize(e, cur, raw, e->embedding_norm, width, 1, 0, false);
    States blocks = {};
    for (int i = 0; i < 6; ++i)
        visit(e, i, cur, &blocks, nullptr);
    size_t activation_bytes = (size_t)count * width * sizeof(float);
    float *prelude = PERSIST(count * width);
    HIP(hipMemcpyAsync(prelude, cur, activation_bytes, hipMemcpyDeviceToDevice, e->stream));
    States prelude_blocks = blocks;
    for (int pass = 0; pass < 3; ++pass) {
        States bank = {};
        if (pass) {
            for (int i = prelude_blocks.size + 1; i < blocks.size; ++i)
                bank.pointers[bank.size++] = blocks.pointers[i];
            bank.pointers[bank.size++] = normalized_state(e, cur, true);
            HIP(hipMemcpyAsync(cur, prelude, activation_bytes, hipMemcpyDeviceToDevice, e->stream));
            blocks = prelude_blocks;
        }
        int start = pass ? 24 + (pass - 1) * 12 : 6;
        for (int i = 0; i < 12; ++i)
            visit(e, start + i, cur, &blocks, pass ? &bank : nullptr);
    }
    for (int i = 18; i < 24; ++i)
        visit(e, i, cur, &blocks, nullptr);
    if (produce_logits) {
        cur += (count - 1) * width;
        for (int i = 0; i < blocks.size; ++i)
            blocks.pointers[i] += (count - 1) * width;
        e->n = 1;
        e->temporary.used = 0;
        float *mixed = mix_states(e, blocks, normalized_state(e, cur, false), e->output_query, 1);
        project(e, e->output, rms(e, mixed, e->output_norm, width, 1), e->logits_gpu, 1, false, 1);
        HIP(hipMemcpyAsync(e->logits_host, e->logits_gpu, e->vocab * sizeof(float),
                           hipMemcpyDeviceToHost, e->stream));
    }
}

void engine_submit(Engine *e, const int *tokens, int count, float *logits) {
    if (count <= 0 || count > e->max_batch || count > e->capacity - e->next_pos)
        fail("Batch exceeds model context or microbatch capacity");
    e->n = count;
    e->persistent.used = 0;
    e->temporary.used = 0;
    int stride = e->embeddings->row_bytes;
    for (int i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= e->vocab)
            fail("Token outside model vocabulary");
        memcpy(e->embedding_data + i * stride, e->embeddings->data + tokens[i] * stride, stride);
    }
    mark(e, PROFILE_MISC);
    *e->position_host = e->next_pos;
    HIP(hipMemcpyAsync(e->position_gpu, e->position_host, sizeof(int), hipMemcpyHostToDevice,
                       e->stream));
    if (count == 1 && logits && e->enable_graph) {
        int new_splits = GRID(e->next_pos + 1, e->q8_decode_span);
        int sliding_splits = GRID(min_i(e->next_pos + 1, extent), span);
        if (!e->decode_graph || new_splits != e->graph_splits ||
            sliding_splits != e->graph_sliding_splits) {
            if (e->decode_graph)
                HIP(hipGraphExecDestroy(e->decode_graph));
            e->decode_graph = nullptr;
            hipGraph_t captured;
            HIP(hipStreamBeginCapture(e->stream, hipStreamCaptureModeThreadLocal));
            enqueue(e, count, stride, true);
            HIP(hipStreamEndCapture(e->stream, &captured));
            HIP(hipGraphInstantiate(&e->decode_graph, captured, nullptr, nullptr, 0));
            HIP(hipGraphDestroy(captured));
            e->graph_splits = new_splits;
            e->graph_sliding_splits = sliding_splits;
        }
        HIP(hipGraphLaunch(e->decode_graph, e->stream));
    } else {
        enqueue(e, count, stride, logits != nullptr);
    }
    mark(e, PROFILE_MISC);
    HIP(hipStreamSynchronize(e->stream));
    finish_profile_batch(e, count);
    if (logits)
        for (int i = 0; i < e->vocab; ++i)
            logits[i] = 30.f * tanhf(e->logits_host[i] / 30.f);
    e->next_pos += count;
}

#undef GPU
#undef TEMP
#undef PERSIST
#undef ELEMENTS
#undef LAUNCH
#undef GRID
#undef ARG
#undef HIP
