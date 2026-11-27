#include <hip/hip_runtime.h>
#include "kernel_types.h"
#include "quant_device.h"

// One workgroup per 1024-feature block of each token row.
extern "C" __global__ void bonsai_rotate(float *out, const float *in, const float *signs,
                                          int columns, bool inverse, int head_width,
                                          int key_heads, int value_repeats) {
    __shared__ float values[bonsai_rotation_size];
    const int lane = threadIdx.x;
    const int start = blockIdx.x * bonsai_rotation_size;
    const size_t row = (size_t)blockIdx.y * columns;
    for (int i = lane; i < bonsai_rotation_size; i += bonsai_rotation_threads) {
        const int column = start + i;
        int source = column;
        if (value_repeats > 1) {
            // Read tiled [rep][key][feature] as grouped [key][rep][feature].
            const int head = column / head_width;
            source = (head % value_repeats * key_heads + head / value_repeats) *
                head_width + column % head_width;
        }
        values[i] = in[row + source] * (inverse ? 1.0f : signs[column]);
    }
    __syncthreads();

    for (int span = 1; span < bonsai_rotation_size; span *= 2) {
        for (int pair = lane; pair < bonsai_rotation_size / 2; pair += bonsai_rotation_threads) {
            const int a = 2 * pair - (pair & (span - 1));
            const int b = a + span;
            const float x = values[a], y = values[b];
            values[a] = x + y;
            values[b] = x - y;
        }
        __syncthreads();
    }
    for (int i = lane; i < bonsai_rotation_size; i += bonsai_rotation_threads) {
        const int column = start + i;
        out[row + column] = values[i] * (1.0f / 32.0f) * (inverse ? signs[column] : 1.0f);
    }
}

// RDNA data-parallel row shifts reduce the values within each 16-lane row.
__device__ inline float row_sum(float value) {
    value += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(value), 0x108, 0xf, 0xf, true));
    value += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(value), 0x104, 0xf, 0xf, true));
    value += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(value), 0x102, 0xf, 0xf, true));
    value += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(value), 0x101, 0xf, 0xf, true));
    return value;
}

__device__ inline float wave_sum(float value) {
    value = row_sum(value + __shfl_down(value, 16, wave));
    return __shfl(value, 0, wave);
}

__device__ static const uint8_t *matrix_row(Matrix m, int expert, int row, int slot) {
    const size_t expert_bytes = (size_t)m.rows * m.stride;
    const int storage = m.expert_map ? m.expert_map[expert] : expert;
    if (storage < 0) {
        const int cold = -storage - 1;
        const uint8_t *base = m.staged ? m.staged : m.mapped_weights;
        int item = m.staged_by_slot ? slot : cold;
        return base + item * expert_bytes + (size_t)row * m.stride;
    }
    return m.data + storage * expert_bytes + (size_t)row * m.stride;
}

extern "C" __global__ void stage_experts(uint8_t *stage, Matrix m, const int *ids) {
    const int slot = blockIdx.y;
    const int expert = ids[slot];
    if (m.expert_map[expert] >= 0) return;
    const int vectors = m.rows * m.stride / (int)sizeof(uint4);
    const uint4 *source = (const uint4 *)matrix_row(m, expert, 0, slot);
    uint4 *target = (uint4 *)stage + (size_t)slot * vectors;
    const int first = blockIdx.x * 4 * blockDim.x + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = first + i * blockDim.x;
        if (col < vectors) target[col] = source[col];
    }
}

// Run one thread per codeword and keep four independent accumulators
// while decoding and multiplying its eight consecutive weights.
__device__ __forceinline__ float quantized_dot(int type, const uint8_t *w, const float *x,
                                              int columns, int lane) {
    float sums[4] = {0};
    for (int i = lane * 8; i < columns; i += quant_vector_lanes * 8) {
        float decoded[8];
        decode_octet(type, w, i, decoded);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sums[j % 4] = fmaf(x[i + j], decoded[j], sums[j % 4]);
    }
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ inline float situ_pair(float gate, float up) {
    return (4.f * tanhf(gate * 0.25f) * sigmoid(gate)) * (25.f * tanhf(up * 0.04f));
}

__device__ __forceinline__ void matvec_impl(int T, bool Routed, Matrix matrix, const float *input, float *output, const int *ids, int input_stride) {
    const bool fused = Routed && matrix.fused_situ;
    const int lanes = T == 0 || T == 30 ? wave : quant_vector_lanes;
    const int groups = 128 / lanes;
    const int group = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int pairs = groups / 2;
    const int row = fused ? blockIdx.x * pairs + group % pairs + (group / pairs) * inner :
        blockIdx.x * groups + group;
    const int item = blockIdx.y;
    if (row >= matrix.rows) return;
    const int expert = Routed ? ids[item] : 0;
    const float *x = input + ((size_t)item / input_stride) * matrix.cols;
    const uint8_t *w = matrix_row(matrix, expert, row, item);
    float value = 0;
    if (T != 0 && T != 30) {
        value = quantized_dot(T, w, x, matrix.cols, lane);
    } else {
        float a = 0, b = 0;
        for (int i = lane; i < matrix.cols; i += 2 * wave) {
            a = fmaf(x[i], decode(T, w, i), a);
            if (i + wave < matrix.cols) b = fmaf(x[i + wave], decode(T, w, i + wave), b);
        }
        value = a + b;
    }
    float sum = lanes == wave ? wave_sum(value) : row_sum(value);
    float scaled = sum * (matrix.scales ? matrix.scales[expert] : 1.f);
    if (fused) {
        __shared__ float projections[128 / quant_vector_lanes];
        if (!lane) projections[group] = scaled;
        __syncthreads();
        if (!lane && group < pairs)
            output[(size_t)item * inner + row] = situ_pair(scaled, projections[group + pairs]);
    } else if (!lane) {
        output[(size_t)item * matrix.rows + row] = scaled;
    }
}

// Each lane accumulates a register tile. Decoded weights and inputs
// cross LDS once per K tile and are reused across output rows and tokens.
__device__ __forceinline__ void matmul_impl(int type, bool routed, Matrix matrix, const float *input,
                                           float *output, int batch, const int *counts, const int *pairs,
                                           int input_stride) {
    enum { output_tile = 32, dense_tile = 32, expert_tile = 32, depth = 32 };
    const int token_tile = routed ? expert_tile : dense_tile;
    const int token_regs = token_tile / 8;
    const int expert = routed ? blockIdx.z : 0;
    const bool fused = routed && matrix.fused_situ;
    const int population = routed ? counts[expert] : batch;
    const int start_token = blockIdx.y * token_tile;
    if (start_token >= population) return;
    const int row0 = blockIdx.x * output_tile;
    const int thread = threadIdx.x;
    const int col = thread % 8;
    const int line = thread / 8;
    __shared__ float w[output_tile][depth + 4];
    __shared__ float x[dense_tile][depth + 1];
    __shared__ int items[dense_tile];

    for (int n0 = start_token; n0 < population; n0 += routed ? token_tile : batch) {
        if (thread < token_tile) {
            const int n = n0 + thread;
            items[thread] = n >= population ? -1 : routed ? pairs[expert * batch + n] : n;
        }
        __syncthreads();
        float acc[4][4] = {{0}};
        for (int start = 0; start < matrix.cols; start += depth) {
            for (int i = thread * 8; i < output_tile * depth; i += 64 * 8) {
                const int local = i / depth;
                const int row = fused ? row0 / 2 + local % 16 + (local / 16) * inner : row0 + local;
                const int k = start + i % depth;
                float decoded[8] = {0};
                if (row < matrix.rows && k + 7 < matrix.cols)
                    decode_tiled_octet(type, matrix_row(matrix, expert, row, 0), k, decoded);
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    w[i / depth][i % depth + j] = decoded[j];
            }
            for (int i = thread; i < token_tile * depth; i += 64) {
                const int item = items[i / depth];
                const int k = start + i % depth;
                x[i / depth][i % depth] = item >= 0 && k < matrix.cols ?
                    input[(size_t)(item / input_stride) * matrix.cols + k] : 0;
            }
            __syncthreads();
            #pragma unroll 8
            for (int k = 0; k < depth; ++k) {
                float weight[4];
                #pragma unroll
                for (int m = 0; m < 4; ++m) weight[m] = w[col + m * 8][k];
                #pragma unroll
                for (int n = 0; n < token_regs; ++n) {
                    if (n0 + line + n * 8 < population) {
                        float value = x[line + n * 8][k];
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) acc[n][m] = fmaf(weight[m], value, acc[n][m]);
                    }
                }
            }
            __syncthreads();
        }
        const float scale = matrix.scales ? matrix.scales[expert] : 1.f;
        for (int n = 0; n < token_regs; ++n) {
            int item = items[line + n * 8];
            if (item < 0) continue;
            if (fused) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int row = row0 / 2 + col + m * 8;
                    output[(size_t)item * inner + row] = situ_pair(acc[n][m] * scale, acc[n][m + 2] * scale);
                }
            } else {
                for (int m = 0; m < 4; ++m) {
                    int row = row0 + col + m * 8;
                    if (row < matrix.rows)
                        output[(size_t)item * matrix.rows + row] = acc[n][m] * scale;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void embedding(const uint8_t *rows, float *out, int stride) {
    int token = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < width) out[token * width + col] = decode(23, rows + ((size_t)token) * stride, col);
}

// Norms cover a single token, head, or relative head, according to dim.
// An L2 limit takes its optional learned elementwise scale before reduction.
extern "C" __global__ void norm(float *out, const float *x, const float *weight, int dim, int groups,
                     float epsilon, float clip, const int *position) {
    const int group = blockIdx.x;
    const int j = threadIdx.x;
    const int h = group % groups;
    const float *in = x + group * dim;
    float sum = 0;
    for (int i = j; i < dim; i += blockDim.x) {
        float v = in[i];
        if (clip && weight) v *= weight[h * dim + i];
        sum = fmaf(v, v, sum);
    }
    sum = wave_sum(sum);
    __shared__ float sums[4];
    if (j % wave == 0) sums[j / wave] = sum;
    __syncthreads();
    sum = sums[0];
    if (blockDim.x == 128) sum += sums[1] + sums[2] + sums[3];
    float factor = clip ? clip / fmaxf(sqrtf(sum), clip) : rsqrtf(sum / dim + epsilon);
    if (position) factor *= 1.f + 0.1f * logf(fmaxf(1.f, (*position + group / groups + 1) / 8192.f));
    for (int i = j; i < dim; i += blockDim.x)
        out[group * dim + i] = in[i] * factor * (weight ? weight[h * dim + i] : 1.f);
}

// Inputs have already been normalized independently. Each block handles one
// token and one learned query over the current state and previous blocks.
extern "C" __global__ void mix(float *out, States states, const float *queries, int count, int batch) {
    int token = blockIdx.x;
    int query = blockIdx.y;
    int lane = threadIdx.x;
    __shared__ float scores[8];
    float score = 0;
    if (((int)threadIdx.y) < states.size) {
        const float *s = states.pointers[threadIdx.y] + token * width;
        for (int i = lane; i < width; i += wave) score = fmaf(s[i], queries[query * width + i], score);
        score = wave_sum(score);
        if (!lane) scores[threadIdx.y] = score * (1.f / 48.f);
    }
    __syncthreads();
    float max_score = -INFINITY;
    for (int i = 0; i < states.size; ++i) max_score = fmaxf(max_score, scores[i]);
    float factors[8], total = 0;
    for (int i = 0; i < states.size; ++i) {
        factors[i] = expf(scores[i] - max_score);
        total += factors[i];
    }
    int stride = blockDim.x * blockDim.y;
    for (int i = threadIdx.y * wave + lane; i < width; i += stride) {
        float value = 0;
        for (int j = 0; j < states.size; ++j)
            value = fmaf(states.pointers[j][token * width + i], factors[j] / total, value);
        out[(query * batch + token) * width + i] = value;
    }
}

extern "C" __global__ void control_input(float *out, const float *activation, const float *message) {
    const int token = blockIdx.x;
    const int thread = threadIdx.x;
    const float *a = activation + token * width;
    const float *b = message + token * width;
    float sum_a = 0, sum_b = 0;
    for (int i = thread; i < width; i += 128) {
        sum_a = fmaf(a[i], a[i], sum_a);
        sum_b = fmaf(b[i], b[i], sum_b);
    }
    sum_a = wave_sum(sum_a);
    sum_b = wave_sum(sum_b);
    __shared__ float local_a[4], local_b[4];
    if (thread % wave == 0) {
        local_a[thread / wave] = sum_a;
        local_b[thread / wave] = sum_b;
    }
    __syncthreads();
    sum_a = local_a[0] + (local_a[1] + local_a[2] + local_a[3]);
    sum_b = local_b[0] + (local_b[1] + local_b[2] + local_b[3]);
    const float scale_a = rsqrtf(sum_a / width + 1e-6f);
    const float scale_b = rsqrtf(sum_b / width + 1e-6f);
    float *destination = out + token * width * 2;
    for (int i = thread; i < width; i += 128) {
        destination[i] = a[i] * scale_a;
        destination[width + i] = b[i] * scale_b;
    }
}

extern "C" __global__ void control_single(float *out, const float *source, const float *message, const float *latent,
                                          Matrix gain, Matrix forget) {
    int row = blockIdx.x * 4 + threadIdx.x / wave;
    int lane = threadIdx.x % wave;
    const float *g = (const float *)matrix_row(gain, 0, row, 0);
    const float *f = (const float *)matrix_row(forget, 0, row, 0);
    float prediction = wave_sum(g[lane] * latent[lane] + g[lane + wave] * latent[lane + wave]);
    float retention = wave_sum(f[lane] * latent[lane] + f[lane + wave] * latent[lane + wave]);
    if (!lane) out[row] = (1.f - tanhf(retention)) * source[row] + tanhf(prediction) * message[row];
}

extern "C" __global__ void control_output(float *out, const float *source, const float *message, const float *gain, const float *forget, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) out[i] = (1.f - tanhf(forget[i])) * source[i] + tanhf(gain[i]) * message[i];
}

__device__ inline float conv_value(const float *in, const float *coeff, const float *dynamic,
                                   const float *history, int dim, int t, int c) {
    float sum = 0;
    for (int tap = 0; tap < 4; ++tap) {
        int from = t + tap - 3;
        float x = from < 0 ? history[(from + 3) * dim + c] : in[from * dim + c];
        sum = fmaf(x, coeff[c * 4 + tap], sum);
    }
    if (dynamic) {
        for (int lag = 0; lag < 4; ++lag) {
            int from = t - lag;
            float x = from < 0 ? history[(from + 3) * dim + c] : in[from * dim + c];
            sum = fmaf(x, dynamic[(t * kv_heads + c / head_dim) * 4 + lag], sum);
        }
    }
    return (sum + in[t * dim + c]) * (dynamic ? 1.f / 3.f : 0.4472135954999579f);
}

__device__ inline void roll_history(float *history, int dim, int col, float value) {
    history[col] = history[dim + col];
    history[dim + col] = history[2 * dim + col];
    history[2 * dim + col] = value;
}

extern "C" __global__ void convolve(float *out, const float *in, const float *coeff, const float *dynamic,
                                    float *history, int dim, int n) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= dim) return;
    out[t * dim + c] = conv_value(in, coeff, dynamic, history, dim, t, c);
    if (n == 1) roll_history(history, dim, c, in[c]);
}

extern "C" __global__ void save_history(float *history, const float *in, int dim, int n) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= dim) return;
    float previous[3] = {history[c], history[dim + c], history[2 * dim + c]};
    for (int i = 0; i < 3; ++i) {
        int from = n + i - 3;
        history[i * dim + c] = from < 0 ? previous[from + 3] : in[from * dim + c];
    }
}

extern "C" __global__ void add(float *out, const float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void gate_attention(float *out, const float *gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= sigmoid(gate[i]);
}

extern "C" __global__ void route(const float *logits, const float *bias, int *ids, float *weights,
                      int *counts, int *pairs, int n, unsigned *usage) {
    int token = blockIdx.x;
    int expert = threadIdx.x;
    __shared__ float candidates[experts];
    __shared__ int indices[experts];
    __shared__ float chosen[selected];
    float p = sigmoid(logits[token * experts + expert]);
    candidates[expert] = p + (bias ? bias[expert] : 0.f);
    indices[expert] = expert;
    __syncthreads();
    for (int rank = 0; rank < selected; ++rank) {
        // The sort order is stable on ties. Routing probabilities remain unbiased.
        if (expert == 0) {
            int best = 0;
            for (int i = 1; i < experts; ++i)
                if (candidates[i] > candidates[best]) best = i;
            indices[rank] = best;
            candidates[best] = -INFINITY;
        }
        __syncthreads();
        if (expert == indices[rank]) chosen[rank] = p;
        __syncthreads();
    }
    if (expert < selected) {
        int slot = token * selected + expert;
        int id = indices[expert];
        ids[slot] = id;
        float total = 1e-20f;
        for (int i = 0; i < selected; ++i) total += chosen[i];
        weights[slot] = 8.f * chosen[expert] / total;
        if (usage) atomicAdd(usage + id, 1);
        if (n > 1) pairs[id * n + atomicAdd(counts + id, 1)] = slot;
    }
}

extern "C" __global__ void combine(float *out, const float *expert_output, const float *weights, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    int start = i / width * selected;
    int col = i % width;
    float sum = 0;
    for (int j = 0; j < selected; ++j)
        sum += expert_output[(start + j) * width + col] * weights[start + j];
    out[i] = sum;
}


#if defined(INK_ROCBLAS)
extern "C" __global__ void blas_gather(float *out, const float *input, const int *experts_order,
                                      const int *counts, const int *pairs, int batch, int n, int width_in, int stride, int first) {
    int expert_slot = blockIdx.z, item = first + blockIdx.y;
    int expert = experts_order[expert_slot];
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width_in) return;
    float value = 0;
    if (item < counts[expert]) {
        int slot = pairs[expert * batch + item];
        value = input[(size_t)(slot / stride) * width_in + col];
    }
    out[((size_t)expert_slot * n + blockIdx.y) * width_in + col] = value;
}

extern "C" __global__ void blas_scatter(float *out, const float *in, Matrix m, const int *experts_order,
                                       const int *counts, const int *pairs, int batch, int n, int first) {
    int expert_slot = blockIdx.z, item = first + blockIdx.y;
    int expert = experts_order[expert_slot];
    if (item >= counts[expert]) return;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int dest_rows = m.fused_situ ? inner : m.rows;
    if (col >= dest_rows) return;
    const float *value = in + ((size_t)expert_slot * n + blockIdx.y) * m.rows + col;
    float scale = m.scales ? m.scales[expert] : 1.f;
    int slot = pairs[expert * batch + item];
    out[(size_t)slot * dest_rows + col] = m.fused_situ ?
        situ_pair(value[0] * scale, value[inner] * scale) : value[0] * scale;
}

__device__ __forceinline__ void unpack_matrix(int type, Matrix m, float *out, const int *order) {
    int row = blockIdx.x, item = blockIdx.y;
    const uint8_t *packed = matrix_row(m, order ? order[item] : 0, row, 0);
    float *result = out + ((size_t)item * m.rows + row) * m.cols;
    for (int i = threadIdx.x * 8; i < m.cols; i += blockDim.x * 8)
        decode_octet(type, packed, i, result + i);
}

#define UNPACK(T) \
extern "C" __global__ void unpack_##T(Matrix m, float *out, const int *order) { unpack_matrix(T, m, out, order); }
UNPACK(8)
UNPACK(12)
UNPACK(13)
UNPACK(14)
UNPACK(16)
UNPACK(17)
UNPACK(18)
UNPACK(19)
UNPACK(22)
UNPACK(23)
UNPACK(30)
UNPACK(39)
UNPACK(40)
UNPACK(42)
#undef UNPACK
#endif

#define MATRIX_KERNELS(T) \
extern "C" __global__ void vector_##T(Matrix m, const float *x, float *y, const int *ids, int stride) { \
    matvec_impl(T, false, m, x, y, ids, stride); \
} \
extern "C" __global__ void expert_vector_##T(Matrix m, const float *x, float *y, const int *ids, int stride) { \
    matvec_impl(T, true, m, x, y, ids, stride); \
} \
extern "C" __global__ void tiled_##T(Matrix m, const float *x, float *y, int n, const int *counts, const int *pairs, int stride) { \
    matmul_impl(T, false, m, x, y, n, counts, pairs, stride); \
} \
extern "C" __global__ void expert_tiled_##T(Matrix m, const float *x, float *y, int n, const int *counts, const int *pairs, int stride) { \
    matmul_impl(T, true, m, x, y, n, counts, pairs, stride); \
}

MATRIX_KERNELS(0)
MATRIX_KERNELS(1)
MATRIX_KERNELS(2)
MATRIX_KERNELS(8)
MATRIX_KERNELS(12)
MATRIX_KERNELS(13)
MATRIX_KERNELS(14)
MATRIX_KERNELS(16)
MATRIX_KERNELS(17)
MATRIX_KERNELS(18)
MATRIX_KERNELS(19)
MATRIX_KERNELS(22)
MATRIX_KERNELS(23)
MATRIX_KERNELS(30)
MATRIX_KERNELS(39)
MATRIX_KERNELS(40)
MATRIX_KERNELS(42)
MATRIX_KERNELS(143)

extern "C" __global__ void bonsai_embedding(Matrix table, const int *tokens, float *out) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= table.cols) return;
    const int item = blockIdx.y;
    const uint8_t *row = table.data + (size_t)tokens[item] * table.stride;
    out[(size_t)item * table.cols + column] = decode(143, row, column);
}

__device__ static float *cache_row(Cache cache, int position, int head) {
    int item = position % cache.capacity;
    float *base = item < cache.resident ? cache.device : cache.tail;
    bool in_vram = item < cache.resident;
    int row = in_vram ? item : item - cache.resident;
    int pitch = in_vram ? cache.resident : cache.tail_capacity;
    return base + ((size_t)head * pitch + row) * 2 * head_dim;
}

extern "C" __global__ void save_kv(Cache cache, const float *k, const float *v, const int *start, int offset) {
    int token = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < kv_width) {
        float *p = cache_row(cache, *start + offset + token, c / head_dim) + c % head_dim;
        p[0] = k[token * kv_width + c];
        p[head_dim] = v[token * kv_width + c];
    }
}

extern "C" __global__ void kv_single(Cache cache, const float *raw_k, const float *raw_v,
                                     const float *k_coeff, const float *v_coeff,
                                     const float *k_taps, const float *v_taps,
                                     float *k_history, float *v_history, const int *pos) {
    int head = blockIdx.x, lane = threadIdx.x, c = head * head_dim + lane;
    int w = lane / wave;
    float k = conv_value(raw_k, k_coeff, k_taps, k_history, kv_width, 0, c);
    float v = conv_value(raw_v, v_coeff, v_taps, v_history, kv_width, 0, c);
    roll_history(k_history, kv_width, c, raw_k[c]);
    roll_history(v_history, kv_width, c, raw_v[c]);
    float k_square = wave_sum(k * k), v_square = wave_sum(v * v);
    __shared__ float ks[4], vs[4];
    if (lane % wave == 0) {
        ks[w] = k_square;
        vs[w] = v_square;
    }
    __syncthreads();
    float k_sum = ks[0] + (ks[1] + ks[2] + ks[3]);
    float v_sum = vs[0] + (vs[1] + vs[2] + vs[3]);
    float *kv = cache_row(cache, *pos, head) + lane;
    kv[0] = k * (22.62741661f / fmaxf(sqrtf(k_sum), 22.62741661f));
    kv[head_dim] = v * rsqrtf(v_sum / head_dim + 1e-6f);
}

extern "C" __global__ void expert_output_single(float *cur, const float *residual, const float *output,
                                                const float *weights, const float *coeff, float *history) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float combined = 0;
    for (int slot = 0; slot < selected; ++slot)
        combined += output[slot * width + c] * weights[slot];
    float sum = 0;
    for (int tap = 0; tap < 3; ++tap)
        sum = fmaf(history[tap * width + c], coeff[c * 4 + tap], sum);
    sum = fmaf(combined, coeff[c * 4 + 3], sum);
    cur[c] = residual[c] + (sum + combined) * 0.4472135954999579f;
    roll_history(history, width, c, combined);
}

extern "C" __global__ void relative_scores(float *out, const float *r, const float *table) {
    int distance = blockIdx.x * blockDim.x + threadIdx.x;
    int head = blockIdx.y + blockIdx.z * heads;
    float score = 0;
    if (distance < extent) {
        for (int i = 0; i < relative; ++i)
            score = fmaf(r[head * relative + i], table[distance * relative + i], score);
        out[head * extent + distance] = score;
    }
}


// Split-K Flash Attention. The online softmax includes the sink as one
// extra entry whose value is zero. Merge normalizers before dividing.
extern "C" __global__ void attention_parts(float *partial, Cache cache, const float *q, const float *bias,
                                const float *sinks, const int *position, int offset, int window) {
    int start = *position + offset;
    int token = blockIdx.y, head = blockIdx.x, split = blockIdx.z, lane = threadIdx.x;
    int pos = start + token;
    int first = (window ? max(0, pos - window + 1) : 0) + split * span;
    int end = min(pos + 1, first + span);
    size_t head_row = token * heads + head;
    float *out = partial + (head_row * gridDim.z + split) * part_size;
    const float *query = q + head_row * head_dim + lane;
    float query_values[4];
    for (int i = 0; i < 4; ++i) query_values[i] = query[i * wave];
    float numerator[4] = {0};
    float high = split ? -INFINITY : sinks[head_row];
    float total = split ? 0.f : 1.f;
    for (int cursor = first; cursor < end; ++cursor) {
        const float *kv = cache_row(cache, cursor, head / (heads / kv_heads)) + lane;
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(query_values[i], kv[i * wave], dot);
        dot = wave_sum(dot) * 0.08838834764831845f;
        int distance = pos - cursor;
        if (distance < extent) dot += bias[head_row * extent + distance];
        const float new_high = fmaxf(high, dot);
        const float a = expf(high - new_high);
        const float b = expf(dot - new_high);
        #pragma unroll
        for (int i = 0; i < 4; ++i) numerator[i] = fmaf(b, kv[head_dim + i * wave], numerator[i] * a);
        total = fmaf(total, a, b);
        high = new_high;
    }
    for (int i = 0; i < 4; ++i) out[i * wave + lane] = numerator[i];
    if (!lane) {
        out[head_dim] = high;
        out[head_dim + 1] = total;
    }
}

extern "C" __global__ void attention_decode_gqa(float *partial, Cache cache, const float *q, const float *bias,
                                                const float *sinks, const int *position, int offset, int window) {
    enum { group_size = heads / kv_heads };
    const int kv_head = blockIdx.x, split = blockIdx.z, lane = threadIdx.x;
    const int pos = *position + offset;
    const int first = split * span, end = min(pos + 1, first + span);
    float query[group_size][4], numerator[group_size][4] = {{0}};
    float high[group_size], total[group_size];

    #pragma unroll
    for (int h = 0; h < group_size; ++h) {
        int head = kv_head * group_size + h;
        #pragma unroll
        for (int d = 0; d < 4; ++d) query[h][d] = q[head * head_dim + lane + d * wave];
        high[h] = split ? -INFINITY : sinks[head];
        total[h] = split ? 0.f : 1.f;
    }
    for (int key = first; key < end; ++key) {
        const float *p = cache_row(cache, key, kv_head) + lane;
        float k[4], v[4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            k[d] = p[d * wave];
            v[d] = p[head_dim + d * wave];
        }
        const int distance = pos - key;
        #pragma unroll
        for (int h = 0; h < group_size; ++h) {
            float dot = 0;
            #pragma unroll
            for (int d = 0; d < 4; ++d) dot = fmaf(query[h][d], k[d], dot);
            dot = wave_sum(dot) * 0.08838834764831845f;
            const int head = kv_head * group_size + h;
            if (distance < extent) dot += bias[head * extent + distance];
            const bool larger = dot > high[h];
            const float p = expf(-fabsf(dot - high[h]));
            const float a = larger ? p : 1.f;
            const float b = larger ? 1.f : p;
            #pragma unroll
            for (int d = 0; d < 4; ++d) numerator[h][d] = fmaf(b, v[d], numerator[h][d] * a);
            total[h] = fmaf(total[h], a, b);
            high[h] = fmaxf(high[h], dot);
        }
    }
    #pragma unroll
    for (int h = 0; h < group_size; ++h) {
        int head = kv_head * group_size + h;
        float *out = partial + ((size_t)head * gridDim.z + split) * part_size;
        #pragma unroll
        for (int d = 0; d < 4; ++d) out[d * wave + lane] = numerator[h][d];
        if (!lane) {
            out[head_dim] = high[h];
            out[head_dim + 1] = total[h];
        }
    }
}

__device__ static float wave_max(float value) {
    for (int offset = wave / 2; offset; offset /= 2)
        value = fmaxf(value, __shfl_down(value, offset, wave));
    return __shfl(value, 0, wave);
}

// Read each KV tile once for eight adjacent query positions and all three
// query heads sharing the same KV head. LDS changes the layout between QK
// (lanes are keys) and PV (lanes are value features).
extern "C" __global__ void attention_prefill(float *partial, Cache cache, const float *q, const float *bias,
                                             const float *sinks, const int *position, int offset, int window, int batch) {
    int start = *position + offset;
    enum { key_tile = 32, group_size = heads / kv_heads, queries = query_tile * group_size };
    const int kv_head = blockIdx.x;
    const int token0 = blockIdx.y * query_tile;
    const int split = blockIdx.z;
    const int lane = threadIdx.x % wave, wave_id = threadIdx.x / wave;
    const int oldest = window ? max(0, start + token0 - window + 1) : 0;
    const int lower = oldest + split * span;
    const int upper = min(start + min(batch, token0 + query_tile), lower + span);
    const int query0 = kv_head * group_size;
    __shared__ float kv_tile[head_dim * (key_tile + 1)];
    __shared__ float probability[queries][key_tile];
    __shared__ float query[queries][head_dim];
    for (int i = threadIdx.x; i < queries * head_dim; i += query_tile * wave) {
        const int slot = i / head_dim, feature = i % head_dim;
        const int token = token0 + slot / group_size;
        const int q_head = query0 + slot % group_size;
        query[slot][feature] = token < batch ? q[(token * heads + q_head) * head_dim + feature] : 0.f;
    }
    float high[3], total[3], numerator[3][4] = {{0}};
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int slot = wave_id + j * query_tile;
        const int token = token0 + slot / group_size;
        const int q_head = query0 + slot % group_size;
        const bool include_sink = split == 0 && token < batch;
        high[j] = include_sink ? sinks[token * heads + q_head] : -INFINITY;
        total[j] = include_sink ? 1.f : 0.f;
    }
    for (int base = lower; base < upper; base += key_tile) {
        for (int i = threadIdx.x; i < key_tile * head_dim; i += query_tile * wave) {
            const int key = i / head_dim, d = i % head_dim;
            kv_tile[d * (key_tile + 1) + key] =
                base + key < upper ? cache_row(cache, base + key, kv_head)[d] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int slot = wave_id + j * query_tile;
            const int token = token0 + slot / group_size;
            const int q_head = query0 + slot % group_size;
            const int distance = start + token - (base + lane);
            const bool valid = token < batch && base + lane < upper && distance >= 0 && (!window || distance < window);
            float score = 0;
            #pragma unroll 8
            for (int d = 0; d < head_dim; ++d)
                score = fmaf(query[slot][d], kv_tile[d * (key_tile + 1) + lane], score);
            score *= 0.08838834764831845f;
            if (valid && distance < extent) score += bias[(token * heads + q_head) * extent + distance];
            if (!valid) score = -INFINITY;
            float new_high = fmaxf(high[j], wave_max(score));
            float carry = isfinite(high[j]) ? expf(high[j] - new_high) : 0.f;
            float p = valid ? expf(score - new_high) : 0.f;
            total[j] = fmaf(total[j], carry, wave_sum(p));
            high[j] = new_high;
            probability[slot][lane] = p;
            #pragma unroll
            for (int f = 0; f < 4; ++f) numerator[j][f] *= carry;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < key_tile * head_dim; i += query_tile * wave) {
            const int key = i / head_dim, d = i % head_dim;
            kv_tile[i] = base + key < upper ? cache_row(cache, base + key, kv_head)[head_dim + d] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int slot = wave_id + j * query_tile;
            #pragma unroll 4
            for (int key = 0; key < key_tile; ++key) {
                const float p = probability[slot][key];
                #pragma unroll
                for (int f = 0; f < 4; ++f)
                    numerator[j][f] = fmaf(p, kv_tile[key * head_dim + lane + f * wave], numerator[j][f]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 3; ++j) {
        const int slot = wave_id + j * query_tile;
        const int token = token0 + slot / group_size;
        const int q_head = query0 + slot % group_size;
        if (token >= batch) continue;
        const size_t head_row = token * heads + q_head;
        float *out = partial + (head_row * gridDim.z + split) * part_size;
        for (int f = 0; f < 4; ++f) out[f * wave + lane] = numerator[j][f];
        if (!lane) {
            out[head_dim] = high[j];
            out[head_dim + 1] = total[j];
        }
    }
}

extern "C" __global__ void attention_merge(float *output, const float *partial, int splits) {
    int row = blockIdx.x, col = threadIdx.x;
    const float *parts = partial + ((size_t)row) * splits * part_size;
    __shared__ float high;
    __shared__ float total;
    if (!col) {
        high = -INFINITY;
        total = 0;
        for (int z = 0; z < splits; ++z) high = fmaxf(high, parts[z * part_size + head_dim]);
        for (int z = 0; z < splits; ++z) {
            const float *p = parts + z * part_size;
            total += expf(p[head_dim] - high) * p[head_dim + 1];
        }
    }
    __syncthreads();
    float sum = 0;
    for (int z = 0; z < splits; ++z) {
        const float *p = parts + z * part_size;
        sum = fmaf(p[col], expf(p[head_dim] - high), sum);
    }
    output[row * head_dim + col] = sum / total;
}


extern "C" __global__ void attention_merge_long(float *output, const float *partial, int splits) {
    int row = blockIdx.x, col = threadIdx.x;
    int wave_id = col / wave;
    const float *parts = partial + (size_t)row * splits * part_size;
    __shared__ float maximum[4], normalizer[4];
    extern __shared__ float factors[];
    float high = -INFINITY;
    for (int z = col; z < splits; z += head_dim) high = fmaxf(high, parts[z * part_size + head_dim]);
    high = wave_max(high);
    if (col % wave == 0) maximum[wave_id] = high;
    __syncthreads();
    high = fmaxf(fmaxf(maximum[0], maximum[1]), fmaxf(maximum[2], maximum[3]));
    float total = 0;
    for (int z = col; z < splits; z += head_dim) {
        const float *p = parts + z * part_size;
        float scale = expf(p[head_dim] - high);
        factors[z] = scale;
        total = fmaf(scale, p[head_dim + 1], total);
    }
    total = wave_sum(total);
    if (col % wave == 0) normalizer[wave_id] = total;
    __syncthreads();
    total = (normalizer[0] + normalizer[1]) + (normalizer[2] + normalizer[3]);
    float sum = 0;
    for (int z = 0; z < splits; ++z) sum = fmaf(parts[z * part_size + col], factors[z], sum);
    output[row * head_dim + col] = sum / total;
}

#ifdef INK_ROCBLAS
extern "C" __global__ void weight_rows(float *scores, float *denom, const float *bias,
                                       const float *sinks, int keys, int queries, int start,
                                       int first_kv, int oldest, int window) {
    enum { group = heads / kv_heads };
    int row = blockIdx.x, lane = threadIdx.x, wave_id = lane / wave;
    int token = row % (group * queries) / group;
    int head = (first_kv + row / (group * queries)) * group + row % group;
    int query_pos = start + token;
    const float *distance_bias = bias + (token * heads + head) * extent;
    float *s = scores + (size_t)row * keys;
    float sink = sinks[token * heads + head];
    float high = sink;
    __shared__ float peaks[8], totals[8];
    for (int k = lane; k < keys; k += 256) {
        int distance = query_pos - oldest - k;
        float value = s[k];
        if (distance >= 0 && (!window || distance < window)) {
            if (distance < extent) value += distance_bias[distance];
            high = fmaxf(high, value);
        }
    }
    high = wave_max(high);
    if (lane % wave == 0) peaks[wave_id] = high;
    __syncthreads();
    high = peaks[0];
    for (int w = 1; w < 8; ++w) high = fmaxf(high, peaks[w]);
    float sum = lane == 0 ? expf(sink - high) : 0;
    for (int k = lane; k < keys; k += 256) {
        int distance = query_pos - oldest - k;
        float p = 0;
        if (distance >= 0 && (!window || distance < window)) {
            float value = s[k];
            if (distance < extent) value += distance_bias[distance];
            p = expf(value - high);
        }
        s[k] = p;
        sum += p;
    }
    sum = wave_sum(sum);
    if (lane % wave == 0) totals[wave_id] = sum;
    __syncthreads();
    if (!lane) {
        sum = 0;
        for (int i = 0; i < 8; ++i) sum += totals[i];
        denom[row] = sum;
    }
}

extern "C" __global__ void reorder_q(float *packed, const float *q, int queries) {
    enum { group = heads / kv_heads };
    int head = blockIdx.x, token = blockIdx.y, feature = threadIdx.x;
    int row = head / group * queries * group + token * group + head % group;
    packed[row * head_dim + feature] = q[(token * heads + head) * head_dim + feature];
}

extern "C" __global__ void reorder_output(float *out, const float *packed, const float *denom, int queries) {
    enum { group = heads / kv_heads };
    int head = blockIdx.x, token = blockIdx.y, feature = threadIdx.x;
    int row = head / group * queries * group + token * group + head % group;
    out[(token * heads + head) * head_dim + feature] = packed[row * head_dim + feature] / denom[row];
}
#endif

__device__ static float bonsai_sum(float x, float *partials) {
    x = wave_sum(x);
    if (threadIdx.x % wave == 0) partials[threadIdx.x / wave] = x;
    __syncthreads();
    float total = 0;
    for (unsigned i = 0; i < blockDim.x / wave; ++i) total += partials[i];
    __syncthreads();
    return total;
}

extern "C" __global__ void bonsai_conv_step(float *x, float *history, const float *w, int count,
                                         float *saved, int keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bonsai_qkv) return;
    float prior[bonsai_conv - 1];
    for (int j = 0; j < bonsai_conv - 1; ++j) prior[j] = history[j * bonsai_qkv + i];
    for (int token = 0; token < count; ++token) {
        float *row = x + (size_t)token * bonsai_qkv;
        float current = row[i];
        float sum = current * w[i * bonsai_conv + bonsai_conv - 1];
        for (int j = 0; j < bonsai_conv - 1; ++j) {
            sum = fmaf(prior[j], w[i * bonsai_conv + j], sum);
            prior[j] = j == bonsai_conv - 2 ? current : prior[j + 1];
        }
        row[i] = sum * sigmoid(sum);
        if (token + 1 == keep)
            for (int j = 0; j < bonsai_conv - 1; ++j) saved[j * bonsai_qkv + i] = prior[j];
    }
    for (int j = 0; j < bonsai_conv - 1; ++j) history[j * bonsai_qkv + i] = prior[j];
}

extern "C" __global__ void bonsai_delta(float *out, const float *x, const float *z,
                                         const float *alpha, const float *beta, const float *a,
                                         const float *dt, const float *weight, float *state, float eps, int count,
                                         float *saved, int keep) {
    const int h = blockIdx.x, i = threadIdx.x;
    const int group = h % bonsai_key_groups;
    const int keys = bonsai_key_groups * bonsai_state;
    __shared__ float q[bonsai_state], k[bonsai_state], partials[8];
    float *s = state + h * bonsai_state * bonsai_state + i;
    for (int token = 0; token < count; ++token) {
        float qi = x[group * bonsai_state + i], ki = x[keys + group * bonsai_state + i];
        float qnorm = fmaxf(sqrtf(bonsai_sum(qi * qi, partials)), eps);
        float knorm = fmaxf(sqrtf(bonsai_sum(ki * ki, partials)), eps);
        q[i] = qi / qnorm;
        k[i] = ki / knorm;
        __syncthreads();

        const float rate = alpha[h] + dt[h];
        const float decay = expf(a[h] * (rate > 20.f ? rate : log1pf(expf(rate))));
        float prediction = 0;
        for (int j = 0; j < bonsai_state; ++j)
            prediction = fmaf(decay * s[j * bonsai_state], k[j], prediction);
        const int col = h * bonsai_state + i;
        const float correction = (x[2 * keys + col] - prediction) * sigmoid(beta[h]);
        float result = 0;
        for (int j = 0; j < bonsai_state; ++j) {
            float next = fmaf(k[j], correction, decay * s[j * bonsai_state]);
            s[j * bonsai_state] = next;
            result = fmaf(next, q[j], result);
        }
        if (token + 1 == keep) {
            float *snapshot = saved + h * bonsai_state * bonsai_state + i;
            for (int j = 0; j < bonsai_state; ++j) snapshot[j * bonsai_state] = s[j * bonsai_state];
        }
        result *= rsqrtf((float)bonsai_state);
        float rms = rsqrtf(bonsai_sum(result * result, partials) / bonsai_state + eps);
        out[col] = result * rms * weight[i] * (z[col] * sigmoid(z[col]));
        x += bonsai_qkv;
        z += bonsai_value;
        out += bonsai_value;
        alpha += bonsai_value_heads;
        beta += bonsai_value_heads;
    }
}

extern "C" __global__ void bonsai_split_q(float *q, float *gate, const float *packed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bonsai_heads * bonsai_head) return;
    const int width = bonsai_heads * bonsai_head;
    int source = blockIdx.y * 2 * width + i + i / bonsai_head * bonsai_head;
    q[blockIdx.y * width + i] = packed[source];
    gate[blockIdx.y * width + i] = packed[source + bonsai_head];
}

extern "C" __global__ void bonsai_rope_text(float *x, int position, float base) {
    int i = threadIdx.x;
    float *head = x + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * bonsai_head;
    float angle = (position + (int)blockIdx.y) * powf(base, -2.f * i / bonsai_rope);
    float s, c;
    sincosf(angle, &s, &c);
    float a = head[i], b = head[i + bonsai_rope / 2];
    head[i] = a * c - b * s;
    head[i + bonsai_rope / 2] = a * s + b * c;
}

extern "C" __global__ void bonsai_rope_image(float *x, int position, float base, int columns, int start) {
    int i = threadIdx.x;
    float *head = x + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * bonsai_head;
    int index = start + blockIdx.y;
    // The checkpoint has interleaved temporal, height and width sections 11/11/10.
    if (i % 3 == 1) position += index / columns;
    if (i % 3 == 2) position += index % columns;
    float angle = position * powf(base, -2.f * i / bonsai_rope);
    float s, c;
    sincosf(angle, &s, &c);
    float a = head[i], b = head[i + bonsai_rope / 2];
    head[i] = a * c - b * s;
    head[i + bonsai_rope / 2] = a * s + b * c;
}

extern "C" __global__ void bonsai_kv_store(__half *k_cache, __half *v_cache, const float *k,
                                           const float *v, int position) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int channels = bonsai_kv_heads * bonsai_head;
    if (i >= channels) return;
    size_t source = (size_t)blockIdx.y * channels + i;
    size_t offset = (size_t)position * channels + source;
    k_cache[offset] = __float2half_rn(k[source]);
    v_cache[offset] = __float2half_rn(v[source]);
}

// Q4_0 uses the sign of the first maximum-magnitude value for its scale.
__device__ static void bonsai_pack_q4(uint8_t *out, const float *in) {
    float maximum = 0;
    for (int i = 0; i < 32; ++i)
        if (fabsf(in[i]) > fabsf(maximum)) maximum = in[i];
    const float scale = maximum / -8.f;
    const float inv = scale ? 1.f / scale : 0.f;
    const unsigned half = __half_as_ushort(__float2half_rn(scale));
    out[0] = half & 255;
    out[1] = half >> 8;
    for (int i = 0; i < 16; ++i) {
        int lo = min(15, (int)(in[i] * inv + 8.5f));
        int hi = min(15, (int)(in[i + 16] * inv + 8.5f));
        out[i + 2] = lo | (hi << 4);
    }
}

extern "C" __global__ void bonsai_kv_store_q4(uint8_t *k_cache, uint8_t *v_cache, const float *k,
                                              const float *v, int position) {
    const int block = threadIdx.x;
    const int blocks = bonsai_kv_heads * bonsai_head / 32;
    size_t source = (size_t)blockIdx.y * blocks + block;
    size_t offset = ((size_t)position * blocks + source) * 18;
    bonsai_pack_q4(k_cache + offset, k + source * 32);
    bonsai_pack_q4(v_cache + offset, v + source * 32);
}

__device__ static float bonsai_cache_value(const uint8_t *cache, int position, int kv, int i, bool q4) {
    size_t row = (size_t)position * bonsai_kv_heads + kv;
    if (q4) return decode(2, cache + row * (bonsai_head / 32 * 18), i);
    return __half2float(((const __half *)cache)[row * bonsai_head + i]);
}

extern "C" __global__ void bonsai_attention(float *parts, const float *q,
                                             const uint8_t *k, const uint8_t *v, int position, int pitch, bool q4) {
    position += blockIdx.y;
    const int head = blockIdx.x / pitch;
    const int tile = blockIdx.x % pitch;
    if (tile > position / bonsai_attention_tile) return;
    q += (size_t)blockIdx.y * bonsai_value;
    const int i = threadIdx.x, lane = i % wave;
    const int kv = head / (bonsai_heads / bonsai_kv_heads);
    const int start = tile * bonsai_attention_tile;
    const int count = min(bonsai_attention_tile, position - start + 1);
    __shared__ float scores[bonsai_attention_tile];
    float query[bonsai_head / wave];
    for (int d = 0; d < bonsai_head / wave; ++d)
        query[d] = q[head * bonsai_head + d * wave + lane];
    for (int p = i / wave; p < count; p += bonsai_head / wave) {
        float score = 0;
        for (int d = 0; d < bonsai_head / wave; ++d)
            score = fmaf(query[d], bonsai_cache_value(k, start + p, kv, d * wave + lane, q4), score);
        score = wave_sum(score) / 16.f;
        if (!lane) scores[p] = score;
    }
    __syncthreads();
    // Each wave reduces the same tile scores so all output features see the same normalization.
    float maximum = i % wave < count ? scores[lane] : -INFINITY;
    if (lane + wave < count) maximum = fmaxf(maximum, scores[lane + wave]);
    for (int delta = wave / 2; delta; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, wave));
    __syncthreads();
    if (i < count) scores[i] = expf(scores[i] - maximum);
    __syncthreads();

    float result = 0;
    for (int p = 0; p < count; ++p)
        result = fmaf(scores[p], bonsai_cache_value(v, start + p, kv, i, q4), result);
    float sum = lane < count ? scores[lane] : 0.f;
    if (lane + wave < count) sum += scores[lane + wave];
    sum = wave_sum(sum);
    float *record = parts + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * bonsai_attention_record;
    record[i] = result;
    if (!i) {
        record[bonsai_head] = maximum;
        record[bonsai_head + 1] = sum;
    }
}

// Each group shares one KV head, either across prompt rows or query heads.
__device__ __forceinline__ void bonsai_attention_shared(float *parts, const float *q,
                                                         const uint8_t *k, const uint8_t *v,
                                                         int position, int pitch, bool q4, bool grouped_heads) {
    enum { head_group = bonsai_attention_head_group };
    static_assert((bonsai_heads / bonsai_kv_heads) % head_group == 0, "Query groups must share a KV head");
    const int queries = grouped_heads ? head_group : bonsai_attention_rows;
    const int head = blockIdx.x / pitch * (grouped_heads ? head_group : 1);
    const int query_stride = grouped_heads ? bonsai_head : bonsai_value;
    const int record_stride = grouped_heads ? pitch : gridDim.x;
    const int first_record = head * pitch + blockIdx.x % pitch;
    const int start = (blockIdx.x % pitch) * bonsai_attention_tile;
    const int i = threadIdx.x, lane = i % wave;
    const int kv = head / (bonsai_heads / bonsai_kv_heads);
    const int last = min(bonsai_attention_tile, position + (grouped_heads ? 1 : bonsai_attention_rows) - start);
    __shared__ float scores[bonsai_attention_rows][bonsai_attention_tile];
    float query[bonsai_attention_rows][bonsai_head / wave];
    #pragma unroll
    for (int r = 0; r < queries; ++r)
        for (int d = 0; d < bonsai_head / wave; ++d)
            query[r][d] = q[r * query_stride + head * bonsai_head + d * wave + lane];
    for (int p = i / wave; p < last; p += bonsai_head / wave) {
        float dot[bonsai_attention_rows] = {};
        for (int d = 0; d < bonsai_head / wave; ++d) {
            float key = bonsai_cache_value(k, start + p, kv, d * wave + lane, q4);
            #pragma unroll
            for (int r = 0; r < queries; ++r)
                dot[r] = fmaf(query[r][d], key, dot[r]);
        }
        #pragma unroll
        for (int r = 0; r < queries; ++r) {
            float score = wave_sum(dot[r]) / 16.f;
            if (!lane) scores[r][p] = score;
        }
    }
    __syncthreads();
    int counts[bonsai_attention_rows];
    float maxima[bonsai_attention_rows];
    #pragma unroll
    for (int r = 0; r < queries; ++r) {
        int count = min(bonsai_attention_tile, position + (grouped_heads ? 0 : r) - start + 1);
        counts[r] = count;
        float maximum = lane < count ? scores[r][lane] : -INFINITY;
        if (lane + wave < count) maximum = fmaxf(maximum, scores[r][lane + wave]);
        for (int delta = wave / 2; delta; delta /= 2)
            maximum = fmaxf(maximum, __shfl_xor(maximum, delta, wave));
        maxima[r] = maximum;
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < queries; ++r)
        if (i < counts[r]) scores[r][i] = expf(scores[r][i] - maxima[r]);
    __syncthreads();

    float result[bonsai_attention_rows] = {};
    for (int p = 0; p < last; ++p) {
        float value = bonsai_cache_value(v, start + p, kv, i, q4);
        #pragma unroll
        for (int r = 0; r < queries; ++r)
            if (p < counts[r]) result[r] = fmaf(scores[r][p], value, result[r]);
    }
    #pragma unroll
    for (int r = 0; r < queries; ++r) {
        int count = counts[r];
        float sum = lane < count ? scores[r][lane] : 0.f;
        if (lane + wave < count) sum += scores[r][lane + wave];
        sum = wave_sum(sum);
        if (count > 0) {
            float *record = parts + ((size_t)r * record_stride + first_record) * bonsai_attention_record;
            record[i] = result[r];
            if (!i) {
                record[bonsai_head] = maxima[r];
                record[bonsai_head + 1] = sum;
            }
        }
    }
}

extern "C" __global__ void bonsai_attention_four(float *parts, const float *q,
                                                 const uint8_t *k, const uint8_t *v,
                                                 int position, int pitch, bool q4) {
    bonsai_attention_shared(parts, q, k, v, position, pitch, q4, false);
}

extern "C" __global__ void bonsai_attention_heads(float *parts, const float *q,
                                                  const uint8_t *k, const uint8_t *v,
                                                  int position, int pitch, bool q4) {
    bonsai_attention_shared(parts, q, k, v, position, pitch, q4, true);
}

extern "C" __global__ void bonsai_attention_merge(float *out, const float *parts, const float *gate, int position, int pitch) {
    int head = blockIdx.x, i = threadIdx.x;
    int tiles = (position + (int)blockIdx.y) / bonsai_attention_tile + 1;
    const float *records = parts + ((size_t)blockIdx.y * bonsai_heads + head) * pitch * bonsai_attention_record;
    out += (size_t)blockIdx.y * bonsai_value;
    gate += (size_t)blockIdx.y * bonsai_value;
    __shared__ float partials[8];
    float maximum = -INFINITY;
    for (int tile = i; tile < tiles; tile += bonsai_head)
        maximum = fmaxf(maximum, records[(size_t)tile * bonsai_attention_record + bonsai_head]);
    for (int delta = wave / 2; delta; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, delta, wave));
    if (i % wave == 0) partials[i / wave] = maximum;
    __syncthreads();
    maximum = -INFINITY;
    for (int j = 0; j < bonsai_head / wave; ++j) maximum = fmaxf(maximum, partials[j]);

    float denom = 0, result = 0;
    for (int tile = 0; tile < tiles; ++tile) {
        const float *record = records + (size_t)tile * bonsai_attention_record;
        float scale = expf(record[bonsai_head] - maximum);
        denom = fmaf(scale, record[bonsai_head + 1], denom);
        result = fmaf(scale, record[i], result);
    }
    int col = head * bonsai_head + i;
    out[col] = result / denom * sigmoid(gate[col]);
}

extern "C" __global__ void bonsai_swiglu(float *gate, const float *up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * bonsai_ffn) gate[i] *= sigmoid(gate[i]) * up[i];
}

extern "C" __global__ void bonsai_residual(float *out, const float *update, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * bonsai_width) out[i] += update[i];
}

#ifdef INK_ROCBLAS
extern "C" __global__ void bonsai_unpack_half(Matrix m, __half *out) {
    const size_t octet = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int row = octet / (m.cols / 8);
    if (row >= m.rows) return;
    const int column = octet % (m.cols / 8) * 8;
    float values[8];
    decode_tiled_octet(143, m.data + (size_t)row * m.stride, column, values);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[octet * 8 + i] = __float2half_rn(values[i]);
}

extern "C" __global__ void bonsai_half_input(__half *out, const float *x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2half_rn(x[i]);
}
#endif

// One row per patch, in 2x2 merge order: TL, TR, BL, BR.
extern "C" __global__ void bonsai_vision_patch(float *out, const float *rgb, int width, int height,
                                                const float *temporal0, const float *temporal1,
                                                const float *bias, const float *position) {
    const int row = blockIdx.y, lane = threadIdx.x % wave;
    const int feature = blockIdx.x * 4 + threadIdx.x / wave;
    const int patches_x = width / bonsai_patch, patches_y = height / bonsai_patch;
    const int block = row / 4, sub = row % 4;
    const int px = 2 * (block % (patches_x / 2)) + sub % 2;
    const int py = 2 * (block / (patches_x / 2)) + sub / 2;
    enum { plane = bonsai_patch * bonsai_patch, kernel = 3 * plane };
    const float *w0 = temporal0 + feature * kernel, *w1 = temporal1 + feature * kernel;
    float sum0 = 0, sum1 = 0;
    for (int i = lane; i < kernel; i += wave) {
        const int x = px * bonsai_patch + i % bonsai_patch;
        const int y = py * bonsai_patch + i % plane / bonsai_patch;
        const float sample = rgb[((size_t)y * width + x) * 3 + i / plane];
        sum0 = fmaf(sample, w0[i], sum0);
        sum1 = fmaf(sample, w1[i], sum1);
    }
    sum0 = wave_sum(sum0);
    sum1 = wave_sum(sum1);
    if (lane != 0) return;

    const float gx = px * ((float)(bonsai_vision_pos_side - 1) / (patches_x - 1));
    const float gy = py * ((float)(bonsai_vision_pos_side - 1) / (patches_y - 1));
    const int x0 = min(bonsai_vision_pos_side - 1, (int)gx);
    const int y0 = min(bonsai_vision_pos_side - 1, (int)gy);
    const int x1 = min(bonsai_vision_pos_side - 1, x0 + 1);
    const int y1 = min(bonsai_vision_pos_side - 1, y0 + 1);
    const float fx = gx - x0, fy = gy - y0;
    const float *p = position + feature;
    const float a = p[(y0 * bonsai_vision_pos_side + x0) * bonsai_vision_width];
    const float b = p[(y0 * bonsai_vision_pos_side + x1) * bonsai_vision_width];
    const float c = p[(y1 * bonsai_vision_pos_side + x0) * bonsai_vision_width];
    const float d = p[(y1 * bonsai_vision_pos_side + x1) * bonsai_vision_width];
    const float top = a + fx * (b - a), bottom = c + fx * (d - c);
    out[(size_t)row * bonsai_vision_width + feature] =
        ((sum0 + sum1) + bias[feature]) + (top + fy * (bottom - top));
}

extern "C" __global__ void bonsai_vision_norm(float *out, const float *x, const float *w,
                                               const float *b, int cols, float eps) {
    size_t start = (size_t)blockIdx.x * cols;
    float sum = 0, squares = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += x[start + i];
    __shared__ float partials[8];
    const float mean = bonsai_sum(sum, partials) / cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = x[start + i] - mean;
        squares = fmaf(v, v, squares);
    }
    const float inv = rsqrtf(bonsai_sum(squares, partials) / cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        out[start + i] = (x[start + i] - mean) * inv * w[i] + b[i];
}

extern "C" __global__ void bonsai_vision_bias(float *x, const float *bias, const float *skip,
                                               int cols, int count, bool gelu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = x[i] + bias[i % cols];
    if (gelu) v *= 0.5f * (1.f + tanhf(0.7978845608f * v * (1.f + 0.044715f * v * v)));
    if (skip) v += skip[i];
    x[i] = v;
}

extern "C" __global__ void bonsai_vision_rope(float *qkv, int patches_x) {
    int patch = blockIdx.y, sub = patch % 4, merged = patch / 4;
    int x = 2 * (merged % (patches_x / 2)) + sub % 2;
    int y = 2 * (merged / (patches_x / 2)) + sub / 2;
    float *head = qkv + (size_t)patch * 3 * bonsai_vision_width + blockIdx.x * bonsai_vision_head;
    int i = threadIdx.x;
    int axis = i < bonsai_vision_head / 4 ? y : x;
    float angle = axis * powf(10000.f, -2.f * (i % (bonsai_vision_head / 4)) / (bonsai_vision_head / 2));
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    float a = head[i], b = head[i + bonsai_vision_head / 2];
    head[i] = a * cosine - b * sine;
    head[i + bonsai_vision_head / 2] = b * cosine + a * sine;
}

extern "C" __global__ void bonsai_vision_attention(float *out, const float *qkv, int count) {
    int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int channels = bonsai_vision_head;
    const float *q = qkv + (size_t)row * 3 * bonsai_vision_width + h * channels;
    float query[3] = {}, output[3] = {};
    for (int d = lane; d < channels; d += wave) query[d / wave] = q[d];
    float maximum = -INFINITY, denom = 0;
    for (int token = 0; token < count; ++token) {
        const float *key = qkv + (size_t)token * 3 * bonsai_vision_width + bonsai_vision_width + h * channels;
        const float *value = key + bonsai_vision_width;
        float score = 0;
        for (int d = lane; d < channels; d += wave) score = fmaf(query[d / wave], key[d], score);
        score = wave_sum(score) * rsqrtf((float)channels);
        const float next = fmaxf(maximum, score);
        const float prev_scale = expf(maximum - next), weight = expf(score - next);
        denom = denom * prev_scale + weight;
        for (int d = lane; d < channels; d += wave)
            output[d / wave] = fmaf(weight, value[d], prev_scale * output[d / wave]);
        maximum = next;
    }
    for (int d = lane; d < channels; d += wave)
        out[(size_t)row * bonsai_vision_width + h * channels + d] = output[d / wave] / denom;
}
