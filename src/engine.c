#include "engine.h"
#include "kernel_types.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float *base; size_t used, limit; } Arena;

enum {
    PROFILE_MISC, PROFILE_ATTN_PROJECTIONS, PROFILE_ATTN_SCORES,
    PROFILE_ATTN_OUTPUT, PROFILE_ROUTING, PROFILE_EXPERTS, PROFILE_COUNT
};
enum { profile_marks = 400, attention_batch = 32 };
typedef struct {
    hipEvent_t event[profile_marks];
    unsigned label[profile_marks], used, batches[2];
    double total[2][PROFILE_COUNT];
} Profile;
typedef struct { Matrix down, gain, forget; } Controller;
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
    const float *host_tail;
    float *k_history, *v_history, *attn_history, *ffn_history;
} SequenceLayer;

#define KERNELS(X) \
    X(stage_experts) X(embedding) X(norm) X(mix) X(control_input) X(control_single) X(control_output) X(convolve) X(save_history) \
    X(add) X(gate_attention) X(route) X(situ) X(combine) X(save_kv) X(relative_scores) \
    X(attention_parts) X(attention_decode_gqa) X(attention_prefill) X(attention_merge) X(attention_merge_long)
#define ENTRY(name) K_##name,
enum { KERNELS(ENTRY) kernel_count };
#undef ENTRY

struct Engine {
    const Gguf *model;
    const Tensor *embeddings;
    int capacity, max_batch, vocab, next_pos, n;
    hipStream_t stream;
    hipModule_t module;
    Profile *profile;
    hipGraphExec_t decode_graph;
    int graph_splits;
    bool enable_graph, enable_gqa_decode;
    int *position_gpu, *position_host;
    float *logits_host;
    hipFunction_t kernels[kernel_count], mat[4][43];
    struct { void *ptr; bool mapped; } allocations[80];
    size_t allocation_count;
    Arena temporary, persistent;
    const uint8_t **device;
    struct {
        const uint8_t *mapped, *host;
        unsigned hot;
    } *placements;
    uint8_t *weight_stage;
    size_t weight_stage_bytes;
    Layer layers[24];
    SequenceLayer sequence[48];
    const float *embedding_norm, *output_norm, *output_query;
    Matrix output;
    uint8_t *embedding_stage, *embedding_data;
    float *partials, *bias, *logits_gpu, *routing_weights, *kv_stage;
    size_t kv_stage_bytes;
    int *ids, *counts, *pairs;
};

static void hip_check(hipError_t error, const char *operation) {
    if (error != hipSuccess) fail("%s: %s", operation, hipGetErrorString(error));
}

#define HIP(call) hip_check((call), #call)
static void mark(Engine *e, unsigned label) {
    Profile *p = e->profile;
    if (!p) return;
    if (p->used == profile_marks) fail("GPU profile mark capacity exceeded");
    p->label[p->used] = label;
    HIP(hipEventRecord(p->event[p->used++], e->stream));
}

static void finish_profile_batch(Engine *e, int count) {
    Profile *p = e->profile;
    if (!p) return;
    unsigned single = count == 1;
    for (unsigned i = 1; i < p->used; ++i) {
        float ms;
        HIP(hipEventElapsedTime(&ms, p->event[i - 1], p->event[i]));
        p->total[single][p->label[i]] += ms;
    }
    ++p->batches[single];
    p->used = 0;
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
    if (!mapped) return raw;
    void *device;
    HIP(hipHostGetDevicePointer(&device, raw, 0));
    return device;
}

static void *gpu_memory(Engine *e, size_t bytes, bool mapped) {
    void *p = nullptr;
    if (mapped) HIP(hipHostMalloc(&p, bytes, hipHostMallocMapped));
    else HIP(hipMalloc(&p, bytes));
    return keep_gpu(e, p, mapped);
}

#define GPU(type, count) gpu_memory(e, sizeof(type) * (size_t)(count), false)

static float *arena_get(Arena *a, size_t count) {
    count = (count + 63) & ~(size_t)63;
    if (count > a->limit - a->used) fail("Scratch arena overflow");
    float *p = a->base + a->used;
    a->used += count;
    return p;
}
#define TEMP(count) arena_get(&e->temporary, (count))
#define PERSIST(count) arena_get(&e->persistent, (count))

static int min_i(int a, int b) { return a < b ? a : b; }
static int physical_layer(int slot) { return slot < 24 ? slot : 6 + (slot - 24) % 12; }

static void get_kernel(Engine *e, hipFunction_t *fn, const char *name) {
    hip_check(hipModuleGetFunction(fn, e->module, name), name);
}

static void prepare_kernels(Engine *e, const char *path) {
    HIP(hipModuleLoad(&e->module, path));
#define ENTRY(name) get_kernel(e, &e->kernels[K_##name], #name);
    KERNELS(ENTRY)
#undef ENTRY
    const int types[] = {0,8,12,13,14,16,17,18,19,22,23,30,39,40,42};
    const char *prefix[] = {"vector", "expert_vector", "tiled", "expert_tiled"};
    for (unsigned family = 0; family < 4; ++family) {
        for (unsigned i = 0; i < sizeof types / sizeof *types; ++i) {
            char name[32];
            snprintf(name, sizeof name, "%s_%d", prefix[family], types[i]);
            get_kernel(e, &e->mat[family][types[i]], name);
        }
    }
}

static void project(Engine *e, Matrix m, const float *in, float *out, int n, bool routed, int stride) {
    const int *ids = routed ? e->ids : nullptr;
    const int *counts = routed ? e->counts : nullptr;
    const int *pairs = routed ? e->pairs : nullptr;
    if (routed && e->weight_stage && m.mapped_weights) {
        size_t per_expert = (size_t)m.rows * m.stride;
        if (n == 1 && per_expert % 16 == 0 && selected * per_expert <= e->weight_stage_bytes) {
            LAUNCH(stage_experts, GRID(per_expert, 128 * 4 * 16), selected, 1, 128, 1,
                   &e->weight_stage, &m, &ids);
            m.staged = e->weight_stage;
            m.staged_by_slot = true;
        } else if (n > 1) {
            size_t bytes = (experts - m.hot_experts) * per_expert;
            if (bytes <= e->weight_stage_bytes) {
                HIP(hipMemcpyAsync(e->weight_stage, m.host_weights, bytes, hipMemcpyHostToDevice, e->stream));
                m.staged = e->weight_stage;
            }
        }
    }
    if (n == 1) {
        void *args[] = {&m, &in, &out, &ids, &stride};
        launch(e, e->mat[routed][m.type], "matvec", GRID(m.rows, 4), routed ? selected : 1, 1, 128, 1, args);
    } else {
        void *args[] = {&m, &in, &out, &n, &counts, &pairs, &stride};
        launch(e, e->mat[2 + routed][m.type], "matmul", GRID(m.rows, 32), routed ? 1 : GRID(n, 32),
               routed ? experts : 1, 64, 1, args);
    }
}

static const float *weights(Engine *e, const char *name, size_t count) {
    const Tensor *t = gguf_tensor(e->model, name);
    if (t->type != 0 || t->bytes != sizeof(float) * count) fail("Unexpected vector layout for %s", name);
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
        .data = e->device[ix], .cols = cols, .rows = rows, .type = t->type, .stride = t->row_bytes,
        .scales = gguf_find_tensor(e->model, scale) ? weights(e, scale, routed ? experts : 1) : nullptr,
        .mapped_weights = e->placements[ix].mapped, .host_weights = e->placements[ix].host,
        .hot_experts = e->placements[ix].hot
    };
}

static void check_model(Engine *e) {
    const Gguf *g = e->model;
    if (!text_equal(gguf_text(g, "general.architecture"), "inkling2_loop"))
        fail("This engine requires the Inkling 2 loop model");
    const struct { const char *name; unsigned value; } integers[] = {
        {"block_count",24}, {"embedding_length",width}, {"expert_count",experts}, {"expert_used_count",selected},
        {"attention.key_length",head_dim}, {"attention.value_length",head_dim}, {"attention.relative_length",relative},
        {"attention.relative_extent",extent}, {"attention.sliding_window",extent}, {"attention.log_scale_floor",8192},
        {"shortconv.l_cache",4}, {"attn_res.block_size",6}, {"loop.start",6}, {"loop.end",18},
        {"loop.count",3}, {"loop.gate_rank",64}, {"expert_feed_forward_length",inner}
    };
    const struct { const char *name; float value; } scalars[] = {
        {"attention.layer_norm_rms_epsilon",1e-6f}, {"attention.log_scale_alpha",0.1f},
        {"attention.qk_clip",22.627416610717773f}, {"attention.relative_clip",8.f},
        {"activation.situ_beta",4.f}, {"activation.situ_linear_beta",25.f},
        {"expert_weights_scale",8.f}, {"final_logit_softcapping",30.f}
    };
    char name[128];
    for (size_t i = 0; i < sizeof integers / sizeof *integers; ++i) {
        snprintf(name, sizeof name, "inkling2_loop.%s", integers[i].name);
        if (gguf_u32(g, name) != integers[i].value) fail("Unsupported model parameter %s", name);
    }
    for (size_t i = 0; i < sizeof scalars / sizeof *scalars; ++i) {
        snprintf(name, sizeof name, "inkling2_loop.%s", scalars[i].name);
        if (gguf_f32(g, name) != scalars[i].value) fail("Unsupported model parameter %s", name);
    }
    const Tensor *emb = e->embeddings;
    if (gguf_bool(g, "inkling2_loop.loop.varying") || e->vocab <= 0 || (unsigned)e->vocab > emb->shape[1] ||
        emb->rank != 2 || emb->shape[0] != width || emb->shape[1] != gguf_u32(g, "inkling2_loop.vocab_size") ||
        emb->type != 23 || (unsigned)e->capacity > gguf_u32(g, "inkling2_loop.context_length"))
        fail("Unsupported model embedding, context or loop layout");
    GgufArray pattern = gguf_array(g, "inkling2_loop.attention.sliding_window_pattern", 7);
    GgufArray qheads = gguf_array(g, "inkling2_loop.attention.head_count", 5);
    GgufArray kvheads = gguf_array(g, "inkling2_loop.attention.head_count_kv", 5);
    if (pattern.count != 24 || qheads.count != 24 || kvheads.count != 24)
        fail("Unsupported attention head configuration");
    for (int i = 0; i < 24; ++i)
        if (gguf_array_bool(&pattern) != (i % 6 != 5) || gguf_array_u32(&qheads) != heads ||
            gguf_array_u32(&kvheads) != kv_heads) fail("Unsupported attention configuration at layer %d", i);
}

static size_t aligned_weight(const Tensor *t) {
    return (t->bytes + 255) & ~(size_t)255;
}

static int spill_priority(const Tensor *t) {
    if (t->rank != 3 || t->shape[2] != experts || t->name.size < 7 ||
        memcmp(t->name.data, "blk.", 4)) return -1;
    const char *p = t->name.data + 4;
    if (p[0] < '0' || p[0] > '9') return -1;
    int layer = *p++ - '0';
    if (*p >= '0' && *p <= '9') layer = layer * 10 + *p - '0';
    return layer < 6 || layer >= 18 ? 0 : 1;
}

static void upload_weights(Engine *e, bool spill_experts) {
    const size_t count = e->model->tensor_count;
    uint8_t *host_counts = allocate(count, sizeof *host_counts);
    size_t bytes = 0, host_bytes = 0, max_spill = 0;
    for (size_t i = 0; i < count; ++i) {
        const Tensor *t = &e->model->tensors[i];
        if (t != e->embeddings) bytes += aligned_weight(t);
    }
    if (spill_experts) {
        size_t free, total;
        HIP(hipMemGetInfo(&free, &total));
        const size_t reserve = 448ul << 20;
        size_t available = free > reserve ? free - reserve : 0;
        for (int priority = 0; priority < 2 && bytes > available; ++priority) {
            for (size_t i = 0; i < count && bytes > available; ++i) {
                const Tensor *t = &e->model->tensors[i];
                if (spill_priority(t) != priority) continue;
                const size_t expert_bytes = t->bytes / experts;
                size_t needed = GRID(bytes - available, expert_bytes);
                if (needed > experts) needed = experts;
                host_counts[i] = needed;
                if (max_spill < expert_bytes * needed) max_spill = expert_bytes * needed;
                host_bytes += ((expert_bytes * needed + 255) & ~(size_t)255);
                bytes -= aligned_weight(t) - ((expert_bytes * (experts - needed) + 255) & ~(size_t)255);
            }
        }
        if (bytes > available) fail("Insufficient VRAM for dense weights with device KV");
    }

    uint8_t *pool = GPU(uint8_t, bytes);
    void *host_base = nullptr;
    if (host_bytes) HIP(hipHostMalloc(&host_base, host_bytes, hipHostMallocMapped));
    uint8_t *host_raw = host_base;
    uint8_t *host_device = host_base ? keep_gpu(e, host_base, true) : nullptr;
    e->device = allocate(count, sizeof *e->device);
    e->placements = allocate(count, sizeof *e->placements);

    for (size_t i = 0; i < count; ++i) {
        const Tensor *t = &e->model->tensors[i];
        if (t == e->embeddings) continue;
        e->device[i] = pool;
        size_t data_bytes = t->bytes;
        int cold = host_counts[i];
        if (cold) {
            size_t per_expert = t->bytes / experts;
            int hot = experts - cold;
            data_bytes = per_expert * hot;
            size_t cold_bytes = per_expert * cold;
            memcpy(host_raw, t->data + data_bytes, cold_bytes);
            e->placements[i].mapped = host_device;
            e->placements[i].host = host_raw;
            e->placements[i].hot = hot;
            size_t padded = (cold_bytes + 255) & ~(size_t)255;
            host_raw += padded;
            host_device += padded;
        }
        if (data_bytes) HIP(hipMemcpy(pool, t->data, data_bytes, hipMemcpyHostToDevice));
        pool += (data_bytes + 255) & ~(size_t)255;
    }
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
    free(host_counts);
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
        if (gguf_find_tensor(e->model, router_bias)) l->router_bias = weights(e, router_bias, experts);
        l->up = layer_matrix(e, i, "ffn_gate_up_exps", width, inner * 2, true);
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

static void allocate_sequence(Engine *e, bool require_full) {
    enum { row_floats = 2 * kv_width, histories = 3 * (2 * kv_width + 2 * width), full_count = 8 };
    float *history = GPU(float, 48 * histories);
    HIP(hipMemset(history, 0, 48 * histories * sizeof(float)));
    const int sliding_capacity = min_i(e->capacity, extent + e->max_batch - 1);
    float *sliding = GPU(float, (size_t)40 * sliding_capacity * row_floats);
    for (int slot = 0; slot < 48; ++slot) {
        SequenceLayer *s = &e->sequence[slot];
        s->k_history = history + slot * histories;
        s->v_history = s->k_history + 3 * kv_width;
        s->attn_history = s->v_history + 3 * kv_width;
        s->ffn_history = s->attn_history + 3 * width;
        if (physical_layer(slot) % 6 != 5) {
            s->cache = (Cache){sliding, nullptr, sliding_capacity, sliding_capacity};
            sliding += sliding_capacity * row_floats;
        }
    }

    // hipMemGetInfo is an estimate and other clients can consume VRAM.
    // Retry the contiguous allocation in smaller steps before mapping the tail.
    size_t available, total;
    HIP(hipMemGetInfo(&available, &total));
    const size_t row_bytes = row_floats * sizeof(float);
    const size_t reserve = 448ul << 20;
    const size_t usable = available > reserve ? available - reserve : 0;
    const int budget_rows = usable / row_bytes;
    const int stage_limit = (384ul << 20) / row_bytes;
    bool allow_stage = !require_full && e->max_batch >= 8 && !getenv("INK_NO_KV_STAGE");
    int resident = require_full ? e->capacity : min_i(e->capacity, budget_rows / full_count);
    if (allow_stage && resident < e->capacity && budget_rows > e->capacity) {
        int shared = (budget_rows - e->capacity) / (full_count - 1);
        resident = e->capacity - shared <= stage_limit ? shared : (budget_rows - stage_limit) / full_count;
    }
    const char *override = getenv("INK_KV_DEVICE_TOKENS");
    if (!require_full && override) {
        char *end;
        long value = strtol(override, &end, 10);
        if (end == override || *end || value < 1 || value > e->capacity) fail("Invalid INK_KV_DEVICE_TOKENS");
        resident = min_i(resident, value);
    }
    void *raw = nullptr;
    int stage_rows = 0;
    while (resident > 0) {
        stage_rows = allow_stage ? min_i(e->capacity - resident, stage_limit) : 0;
        size_t bytes = ((size_t)resident * full_count + stage_rows) * row_bytes;
        hipError_t error = hipMalloc(&raw, bytes);
        if (error == hipSuccess) break;
        if (require_full || error != hipErrorOutOfMemory) hip_check(error, "Full-attention KV allocation");
        (void)hipGetLastError();
        resident -= min_i(resident, 2048);
    }
    if (!resident) fail("No VRAM available for full-attention KV");
    float *device = keep_gpu(e, raw, false);
    if (stage_rows) {
        e->kv_stage = device + (size_t)resident * full_count * row_floats;
        e->kv_stage_bytes = (size_t)stage_rows * row_bytes;
        fprintf(stderr, "Prefill KV staging %zu MiB\n", e->kv_stage_bytes >> 20);
    }
    size_t tail_rows = (size_t)(e->capacity - resident) * row_floats;
    void *host_base = nullptr;
    if (tail_rows) HIP(hipHostMalloc(&host_base, tail_rows * full_count * sizeof(float), hipHostMallocMapped));
    float *host = host_base ? keep_gpu(e, host_base, true) : nullptr;
    float *host_raw = host_base;
    for (int slot = 0; slot < 48; ++slot) {
        if (physical_layer(slot) % 6 != 5) continue;
        e->sequence[slot].cache = (Cache){device, host, e->capacity, resident};
        e->sequence[slot].host_tail = host_raw;
        device += (size_t)resident * row_floats;
        if (host) {
            host += tail_rows;
            host_raw += tail_rows;
        }
    }
    fprintf(stderr, "FP32 full-attention cache per visit %d device tokens, %d mapped host tokens\n",
            resident, e->capacity - resident);
}

static void normalize(Engine *e, float *out, const float *in, const float *weight,
                      int dim, int groups, float clip, bool scale_position) {
    const int *position = scale_position ? e->position_gpu : nullptr;
    LAUNCH(norm, e->n * groups, 1, 1, dim >= 128 ? 128 : 32, 1,
           &out, &in, &weight, &dim, &groups, ARG(float, 1e-6f), &clip, &position);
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

static float *mix_states(Engine *e, States blocks, const float *current, const float *queries, int count) {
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

static float *convolution(Engine *e, const float *x, const float *coeff, const float *dynamic,
                          float *history, int dim) {
    float *out = TEMP(e->n * dim);
    LAUNCH(convolve, GRID(dim, 128), e->n, 1, 128, 1, &out, &x, &coeff, &dynamic, &history, &dim, &e->n);
    ELEMENTS(save_history, dim, &history, &x, &dim, &e->n);
    return out;
}

static void control(Engine *e, float *x, const float *message, Controller c) {
    size_t mark = e->temporary.used;
    int count = e->n * width;
    float *input = TEMP(2 * count);
    LAUNCH(control_input, e->n, 1, 1, 128, 1, &input, &x, &message);
    const float *latent = multiply(e, c.down, input);
    if (e->n == 1 && c.gain.type == 0 && c.forget.type == 0) {
        LAUNCH(control_single, width / 4, 1, 1, 128, 1, &x, &message, &latent, &c.gain, &c.forget);
    } else {
        const float *gain = multiply(e, c.gain, latent);
        const float *forget = multiply(e, c.forget, latent);
        ELEMENTS(control_output, count, &x, &message, &gain, &forget, &count);
    }
    e->temporary.used = mark;
}

static float *attention(Engine *e, const Layer *l, SequenceLayer *s, float *const input[3]) {
    mark(e, PROFILE_MISC);
    float *q = multiply(e, l->q, input[0]);
    const float *raw_k = multiply(e, l->k, input[1]);
    const float *k_taps = l->sliding ? nullptr : multiply(e, l->k_dynamic, input[1]);
    float *k = convolution(e, raw_k, l->k_conv, k_taps, s->k_history, kv_width);
    const float *raw_v = multiply(e, l->v, input[2]);
    const float *v_taps = l->sliding ? nullptr : multiply(e, l->v_dynamic, input[2]);
    float *v = convolution(e, raw_v, l->v_conv, v_taps, s->v_history, kv_width);
    float *r = multiply(e, l->rel, input[0]);
    const float *sink = multiply(e, l->sink, input[0]);

    bool scale_position = !l->sliding;
    normalize(e, q, q, l->q_clip, head_dim, heads, 22.62741661f, scale_position);
    normalize(e, k, k, nullptr, head_dim, kv_heads, 22.62741661f, false);
    normalize(e, r, r, l->rel_clip, relative, heads, 8.f, scale_position);
    v = rms(e, v, nullptr, head_dim, kv_heads);
    mark(e, PROFILE_ATTN_PROJECTIONS);
    LAUNCH(save_kv, kv_width / 128, e->n, 1, 128, 1, &s->cache, &k, &v, &e->position_gpu);
    Cache attention_cache = s->cache;
    int tail_positions = e->next_pos + e->n - attention_cache.resident;
    if (e->n >= 8 && s->host_tail && e->kv_stage && tail_positions > 0) {
        size_t bytes = (size_t)tail_positions * 2 * kv_width * sizeof(float);
        if (bytes <= e->kv_stage_bytes) {
            // The prior save_kv is ordered before this transfer. Reuse the
            // staging buffer across visits after all attention queries finish.
            HIP(hipMemcpyAsync(e->kv_stage, s->host_tail, bytes, hipMemcpyHostToDevice, e->stream));
            attention_cache.tail = e->kv_stage;
        }
    }
    int window = l->sliding ? extent : 0;
    int values = e->n * heads * head_dim;
    float *result = TEMP(values);
    for (int offset = 0; offset < e->n; offset += attention_batch) {
        int count = min_i(attention_batch, e->n - offset);
        int start = e->next_pos + offset;
        int limit = start + count;
        int keys = window ? min_i(window + min_i(query_tile, count) - 1, limit) : limit;
        int splits = GRID(keys, span);
        const float *rel_slice = r + offset * heads * relative;
        const float *query = q + offset * heads * head_dim;
        const float *sink_slice = sink + offset * heads;
        float *slice_result = result + offset * heads * head_dim;
        LAUNCH(relative_scores, extent / 128, heads, count, 128, 1,
               &e->bias, &rel_slice, (void *)&l->rel_bias);
        if (count == 1) {
            if (!window && splits >= 64 && e->enable_gqa_decode) {
                LAUNCH(attention_decode_gqa, kv_heads, 1, splits, wave, 1,
                       &e->partials, &attention_cache, &query, &e->bias, &sink_slice, &e->position_gpu, &offset, &window);
            } else {
                LAUNCH(attention_parts, heads, 1, splits, wave, 1,
                       &e->partials, &attention_cache, &query, &e->bias, &sink_slice, &e->position_gpu, &offset, &window);
            }
        } else {
            LAUNCH(attention_prefill, kv_heads, GRID(count, query_tile), splits, 128, 1,
                   &e->partials, &attention_cache, &query, &e->bias, &sink_slice, &e->position_gpu, &offset, &window, &count);
        }
        if (splits >= 64) {
            void *args[] = {&slice_result, &e->partials, &splits};
            HIP(hipModuleLaunchKernel(e->kernels[K_attention_merge_long], count * heads, 1, 1, head_dim, 1, 1,
                                      splits * sizeof(float), e->stream, args, nullptr));
        } else {
            LAUNCH(attention_merge, count * heads, 1, 1, head_dim, 1, &slice_result, &e->partials, &splits);
        }
    }
    mark(e, PROFILE_ATTN_SCORES);
    const float *gate = multiply(e, l->gate, input[0]);
    ELEMENTS(gate_attention, values, &result, &gate, &values);
    float *out = convolution(e, multiply(e, l->o, result), l->attn_conv, nullptr, s->attn_history, width);
    mark(e, PROFILE_ATTN_OUTPUT);
    return out;
}

static float *feed_forward(Engine *e, const Layer *l, SequenceLayer *s, float *x) {
    mark(e, PROFILE_MISC);
    const float *input = rms(e, x, l->ffn_norm, width, 1);
    const float *router = multiply(e, l->router, input);
    if (e->n > 1) HIP(hipMemsetAsync(e->counts, 0, experts * sizeof(int), e->stream));
    LAUNCH(route, e->n, 1, 1, experts, 1, &router, (void *)&l->router_bias,
           &e->ids, &e->routing_weights, &e->counts, &e->pairs, &e->n);
    mark(e, PROFILE_ROUTING);
    int hidden_size = e->n * selected * inner;
    float *gate_up = TEMP(2 * hidden_size);
    project(e, l->up, input, gate_up, e->n, true, selected);
    float *hidden = TEMP(hidden_size);
    ELEMENTS(situ, hidden_size, &hidden, &gate_up, &hidden_size);
    float *down = TEMP((size_t)e->n * selected * width);
    project(e, l->down, hidden, down, e->n, true, 1);
    int elements = e->n * width;
    float *out = TEMP(elements);
    ELEMENTS(combine, elements, &out, &down, &e->routing_weights, &elements);
    out = convolution(e, out, l->ffn_conv, nullptr, s->ffn_history, width);
    mark(e, PROFILE_EXPERTS);
    return out;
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
            for (int i = 1; i < 3; ++i) {
                input[i] = TEMP(elements);
                HIP(hipMemcpyAsync(input[i], mixed, elements * sizeof(float), hipMemcpyDeviceToDevice, e->stream));
            }
        } else {
            for (int i = 0; i < 3; ++i) input[i] = mixed + (l->sliding ? 0 : i * elements);
        }
    }
    if (message)
        for (int i = 0; i < 3; ++i) control(e, input[i], message + i * elements, l->controllers[i]);
    input[0] = rms(e, input[0], l->q_norm, width, 1);
    if (l->sliding && !message) {
        input[1] = input[2] = input[0];
    } else {
        input[1] = rms(e, input[1], l->k_norm, width, 1);
        input[2] = rms(e, input[2], l->v_norm, width, 1);
    }
    float *after_attention = attention(e, l, s, input);
    if (new_block) blocks->pointers[blocks->size++] = state;
    else ELEMENTS(add, elements, &after_attention, &after_attention, &cur, &elements);
    HIP(hipMemcpyAsync(retained, after_attention, elements * sizeof(float), hipMemcpyDeviceToDevice, e->stream));
    e->temporary.used = attention_mark;
    const float *ffn_state = normalized_state(e, retained, false);
    float *ffn = mix_states(e, *blocks, ffn_state, l->ffn_mix, 1);
    if (message) control(e, ffn, message + 3 * elements, l->controllers[3]);
    const float *after_ffn = feed_forward(e, l, s, ffn);
    ELEMENTS(add, elements, &cur, &retained, &after_ffn, &elements);
}

Engine *engine_open(const Gguf *model, const char *kernels, int context, int batch, bool gpu_kv) {
    if (context <= 0 || batch <= 0 || batch > 2048) fail("Invalid context or microbatch capacity");
    Engine *e = allocate(1, sizeof *e);
    e->model = model;
    e->embeddings = gguf_tensor(model, "token_embd.weight");
    e->capacity = context;
    e->max_batch = batch;
    e->vocab = gguf_u32(model, "inkling2_loop.vocab_size_unpadded");
    check_model(e);

    hipDeviceProp_t prop;
    HIP(hipGetDeviceProperties(&prop, 0));
    if (strncmp(prop.gcnArchName, "gfx1030", 7) || prop.warpSize != wave)
        fail("Expected a wave32 gfx1030-compatible GPU");
    fprintf(stderr, "GPU %s (%s)\n", prop.name, prop.gcnArchName);
    HIP(hipStreamCreateWithFlags(&e->stream, hipStreamNonBlocking));
    if (getenv("INK_PROFILE")) {
        e->profile = allocate(1, sizeof *e->profile);
        for (int i = 0; i < profile_marks; ++i) HIP(hipEventCreate(&e->profile->event[i]));
    }
    prepare_kernels(e, kernels);
    if (!gpu_kv) upload_weights(e, false);
    e->temporary.limit = (size_t)batch * 78000;
    e->persistent.limit = (size_t)batch * width * 12;
    e->temporary.base = GPU(float, e->temporary.limit);
    e->persistent.base = GPU(float, e->persistent.limit);
    e->partials = GPU(float, (size_t)min_i(batch, attention_batch) * heads * GRID(context, span) * part_size);
    e->bias = GPU(float, (size_t)min_i(batch, attention_batch) * heads * extent);
    size_t embedding_bytes = batch * e->embeddings->row_bytes;
    e->embedding_stage = GPU(uint8_t, embedding_bytes);
    HIP(hipHostMalloc((void **)&e->embedding_data, embedding_bytes, hipHostMallocDefault));
    const char *graph = getenv("INK_GRAPH");
    e->enable_gqa_decode = !getenv("INK_NO_GQA_DECODE");
    e->enable_graph = !e->profile && (!graph || strcmp(graph, "0"));
    e->position_gpu = GPU(int, 1);
    HIP(hipHostMalloc((void **)&e->position_host, sizeof(int), hipHostMallocDefault));
    HIP(hipHostMalloc((void **)&e->logits_host, e->vocab * sizeof(float), hipHostMallocDefault));
    e->logits_gpu = GPU(float, e->embeddings->shape[1]);
    e->ids = GPU(int, batch * selected);
    e->counts = GPU(int, experts);
    e->pairs = GPU(int, batch * experts);
    e->routing_weights = GPU(float, batch * selected);
    allocate_sequence(e, gpu_kv);
    if (gpu_kv) upload_weights(e, true);
    prepare_layers(e);
    return e;
}

void engine_close(Engine *e) {
    HIP(hipStreamSynchronize(e->stream));
    if (e->profile) {
        const char *labels[] = {"other", "QKVR projections/norms", "attention scores", "attention gate/output",
                                "router", "expert projections/activation"};
        for (int kind = 0; kind < 2; ++kind) {
            unsigned batches = e->profile->batches[kind];
            if (!batches) continue;
            for (int i = 0; i < PROFILE_COUNT; ++i)
                fprintf(stderr, "GPU profile %s, %s %.3f ms/batch\n", kind ? "single" : "prefill",
                        labels[i], e->profile->total[kind][i] / batches);
        }
        for (int i = 0; i < profile_marks; ++i) HIP(hipEventDestroy(e->profile->event[i]));
        free(e->profile);
    }
    if (e->decode_graph) HIP(hipGraphExecDestroy(e->decode_graph));
    HIP(hipHostFree(e->position_host));
    HIP(hipHostFree(e->logits_host));
    HIP(hipModuleUnload(e->module));
    HIP(hipStreamDestroy(e->stream));
    HIP(hipHostFree(e->embedding_data));
    for (size_t i = e->allocation_count; i > 0; --i) {
        if (e->allocations[i - 1].mapped) HIP(hipHostFree(e->allocations[i - 1].ptr));
        else HIP(hipFree(e->allocations[i - 1].ptr));
    }
    free(e->placements);
    free(e->device);
    free(e);
}

int engine_position(const Engine *e) { return e->next_pos; }
int engine_vocab(const Engine *e) { return e->vocab; }

static void enqueue(Engine *e, int count, int stride, bool produce_logits) {
    HIP(hipMemcpyAsync(e->embedding_stage, e->embedding_data, count * stride, hipMemcpyHostToDevice, e->stream));
    float *raw = TEMP(count * width);
    LAUNCH(embedding, GRID(width, 128), count, 1, 128, 1, &e->embedding_stage, &raw, &stride);
    float *cur = PERSIST(count * width);
    normalize(e, cur, raw, e->embedding_norm, width, 1, 0, false);
    States blocks = {};
    for (int i = 0; i < 6; ++i) visit(e, i, cur, &blocks, nullptr);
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
    for (int i = 18; i < 24; ++i) visit(e, i, cur, &blocks, nullptr);
    if (produce_logits) {
        cur += (count - 1) * width;
        for (int i = 0; i < blocks.size; ++i) blocks.pointers[i] += (count - 1) * width;
        e->n = 1;
        e->temporary.used = 0;
        float *mixed = mix_states(e, blocks, normalized_state(e, cur, false), e->output_query, 1);
        project(e, e->output, rms(e, mixed, e->output_norm, width, 1), e->logits_gpu, 1, false, 1);
        HIP(hipMemcpyAsync(e->logits_host, e->logits_gpu, e->vocab * sizeof(float), hipMemcpyDeviceToHost, e->stream));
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
        if (tokens[i] < 0 || tokens[i] >= e->vocab) fail("Token outside model vocabulary");
        memcpy(e->embedding_data + i * stride, e->embeddings->data + tokens[i] * stride, stride);
    }
    mark(e, PROFILE_MISC);
    *e->position_host = e->next_pos;
    HIP(hipMemcpyAsync(e->position_gpu, e->position_host, sizeof(int), hipMemcpyHostToDevice, e->stream));
    if (count == 1 && logits && e->enable_graph) {
        int new_splits = GRID(e->next_pos + 1, span);
        if (!e->decode_graph || new_splits != e->graph_splits) {
            if (e->decode_graph) HIP(hipGraphExecDestroy(e->decode_graph));
            e->decode_graph = nullptr;
            hipGraph_t captured;
            HIP(hipStreamBeginCapture(e->stream, hipStreamCaptureModeThreadLocal));
            enqueue(e, count, stride, true);
            HIP(hipStreamEndCapture(e->stream, &captured));
            HIP(hipGraphInstantiate(&e->decode_graph, captured, nullptr, nullptr, 0));
            HIP(hipGraphDestroy(captured));
            e->graph_splits = new_splits;
        }
        HIP(hipGraphLaunch(e->decode_graph, e->stream));
    } else {
        enqueue(e, count, stride, logits != nullptr);
    }
    mark(e, PROFILE_MISC);
    HIP(hipStreamSynchronize(e->stream));
    finish_profile_batch(e, count);
    if (logits)
        for (int i = 0; i < e->vocab; ++i) logits[i] = 30.f * tanhf(e->logits_host[i] / 30.f);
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
