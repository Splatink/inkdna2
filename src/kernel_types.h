#ifndef INK_KERNEL_TYPES_H
#define INK_KERNEL_TYPES_H

#include <stdint.h>

enum { bonsai_rotation_size = 1024, bonsai_rotation_threads = 256 };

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
