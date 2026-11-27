#ifndef INK_KERNEL_TYPES_H
#define INK_KERNEL_TYPES_H

#include <stdint.h>

enum {
    bonsai_layers = 64, bonsai_width = 5120, bonsai_ffn = 17408, bonsai_vocab = 248320,
    bonsai_heads = 24, bonsai_kv_heads = 4, bonsai_head = 256, bonsai_rope = 64,
    bonsai_full_interval = 4, bonsai_conv = 4, bonsai_state = 128,
    bonsai_key_groups = 16, bonsai_value_heads = 48,
    bonsai_value = bonsai_state * bonsai_value_heads,
    bonsai_qkv = bonsai_value + 2 * bonsai_state * bonsai_key_groups
};

enum { bonsai_rotation_size = 1024, bonsai_rotation_threads = 256 };
enum { bonsai_attention_tile = 64, bonsai_attention_rows = 4, bonsai_attention_head_group = 3, bonsai_attention_record = bonsai_head + 2 };
enum { bonsai_patch = 16, bonsai_vision_width = 1152, bonsai_vision_pos_side = 48,
       bonsai_vision_heads = 16, bonsai_vision_head = 72 };

enum {
    wave = 32, quant_vector_lanes = 16, width = 2304, experts = 128, selected = 8, inner = 1152,
    heads = 24, kv_heads = 8, head_dim = 128, kv_width = 1024,
    relative = 16, extent = 1024, span = 128, query_tile = 8, part_size = head_dim + 2
};

typedef struct {
    const uint8_t *data;
    int cols, rows;
    unsigned type, stride;
    const float *scales;
    const uint8_t *mapped_weights, *host_weights, *staged;
    const int16_t *expert_map;
    int hot_experts;
    bool staged_by_slot, fused_situ;
} Matrix;

typedef struct {
    const float *pointers[8];
    int size;
} States;

typedef struct {
    float *device, *tail;
    int capacity, resident, tail_capacity;
} Cache;

#endif
