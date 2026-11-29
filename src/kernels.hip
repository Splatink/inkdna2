#include <hip/hip_runtime.h>
#include "kernel_types.h"
#include "quant_device.h"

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
    if (m.expert_map[expert] >= 0)
        return;
    const int vectors = m.rows * m.stride / (int)sizeof(uint4);
    const uint4 *source = (const uint4 *)matrix_row(m, expert, 0, slot);
    uint4 *target = (uint4 *)stage + (size_t)slot * vectors;
    const int first = blockIdx.x * 4 * blockDim.x + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int col = first + i * blockDim.x;
        if (col < vectors)
            target[col] = source[col];
    }
}

// Run one thread per codeword and keep four independent accumulators
// while decoding and multiplying its eight consecutive weights.
__device__ __forceinline__ float quantized_dot(int type, const uint8_t *w, const float *x, int columns,
                                               int lane) {
    float sums[4] = {0};
    for (int i = lane * 8; i < columns; i += quant_vector_lanes * 8) {
        float decoded[8];
        decode_octet(type, w, i, decoded);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            sums[j % 4] = fmaf(x[i + j], decoded[j], sums[j % 4]);
    }
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

__device__ inline float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ inline float situ_pair(float gate, float up) {
    return (4.f * tanhf(gate * 0.25f) * sigmoid(gate)) * (25.f * tanhf(up * 0.04f));
}

__device__ __forceinline__ void matvec_impl(int T, bool Routed, Matrix matrix, const float *input,
                                            float *output, const int *ids, int input_stride) {
    const bool fused = Routed && matrix.fused_situ;
    const int lanes = T == 0 || T == 30 ? wave : quant_vector_lanes;
    const int groups = 128 / lanes;
    const int group = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int pairs = groups / 2;
    const int row = fused ? blockIdx.x * pairs + group % pairs + (group / pairs) * inner
                          : blockIdx.x * groups + group;
    const int item = blockIdx.y;
    if (row >= matrix.rows)
        return;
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
            if (i + wave < matrix.cols)
                b = fmaf(x[i + wave], decode(T, w, i + wave), b);
        }
        value = a + b;
    }
    float sum = lanes == wave ? wave_sum(value) : row_sum(value);
    float scaled = sum * (matrix.scales ? matrix.scales[expert] : 1.f);
    if (fused) {
        __shared__ float projections[128 / quant_vector_lanes];
        if (!lane)
            projections[group] = scaled;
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
                                            float *output, int batch, const int *counts,
                                            const int *pairs, int input_stride) {
    enum {
        output_tile = 32,
        dense_tile = 32,
        expert_tile = 32,
        depth = 32
    };
    const int token_tile = routed ? expert_tile : dense_tile;
    const int token_regs = token_tile / 8;
    const int expert = routed ? blockIdx.z : 0;
    const bool fused = routed && matrix.fused_situ;
    const int population = routed ? counts[expert] : batch;
    const int start_token = blockIdx.y * token_tile;
    if (start_token >= population)
        return;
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
                    decode_octet(type, matrix_row(matrix, expert, row, 0), k, decoded);
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    w[i / depth][i % depth + j] = decoded[j];
            }
            for (int i = thread; i < token_tile * depth; i += 64) {
                const int item = items[i / depth];
                const int k = start + i % depth;
                x[i / depth][i % depth] = item >= 0 && k < matrix.cols
                                              ? input[(size_t)(item / input_stride) * matrix.cols + k]
                                              : 0;
            }
            __syncthreads();
            #pragma unroll 8
            for (int k = 0; k < depth; ++k) {
                float weight[4];
                #pragma unroll
                for (int m = 0; m < 4; ++m)
                    weight[m] = w[col + m * 8][k];
                #pragma unroll
                for (int n = 0; n < token_regs; ++n) {
                    if (n0 + line + n * 8 < population) {
                        float value = x[line + n * 8][k];
                        #pragma unroll
                        for (int m = 0; m < 4; ++m)
                            acc[n][m] = fmaf(weight[m], value, acc[n][m]);
                    }
                }
            }
            __syncthreads();
        }
        const float scale = matrix.scales ? matrix.scales[expert] : 1.f;
        for (int n = 0; n < token_regs; ++n) {
            int item = items[line + n * 8];
            if (item < 0)
                continue;
            if (fused) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int row = row0 / 2 + col + m * 8;
                    output[(size_t)item * inner + row] =
                        situ_pair(acc[n][m] * scale, acc[n][m + 2] * scale);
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
    if (col < width)
        out[token * width + col] = decode(30, rows + ((size_t)token) * stride, col);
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
        if (clip && weight)
            v *= weight[h * dim + i];
        sum = fmaf(v, v, sum);
    }
    sum = wave_sum(sum);
    __shared__ float sums[4];
    if (j % wave == 0)
        sums[j / wave] = sum;
    __syncthreads();
    sum = sums[0];
    if (blockDim.x == 128)
        sum += sums[1] + sums[2] + sums[3];
    float factor = clip ? clip / fmaxf(sqrtf(sum), clip) : rsqrtf(sum / dim + epsilon);
    if (position)
        factor *= 1.f + 0.1f * logf(fmaxf(1.f, (*position + group / groups + 1) / 8192.f));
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
        for (int i = lane; i < width; i += wave)
            score = fmaf(s[i], queries[query * width + i], score);
        score = wave_sum(score);
        if (!lane)
            scores[threadIdx.y] = score * (1.f / 48.f);
    }
    __syncthreads();
    float max_score = -INFINITY;
    for (int i = 0; i < states.size; ++i)
        max_score = fmaxf(max_score, scores[i]);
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

extern "C" __global__ void control_single(float *out, const float *source, const float *message,
                                          const float *latent, Matrix gain, Matrix forget) {
    int row = blockIdx.x * 4 + threadIdx.x / wave;
    int lane = threadIdx.x % wave;
    const float *g = (const float *)matrix_row(gain, 0, row, 0);
    const float *f = (const float *)matrix_row(forget, 0, row, 0);
    float prediction = wave_sum(g[lane] * latent[lane] + g[lane + wave] * latent[lane + wave]);
    float retention = wave_sum(f[lane] * latent[lane] + f[lane + wave] * latent[lane + wave]);
    if (!lane)
        out[row] = (1.f - tanhf(retention)) * source[row] + tanhf(prediction) * message[row];
}

extern "C" __global__ void control_output(float *out, const float *source, const float *message,
                                          const float *gain, const float *forget, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        out[i] = (1.f - tanhf(forget[i])) * source[i] + tanhf(gain[i]) * message[i];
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

extern "C" __global__ void convolve(float *out, const float *in, const float *coeff,
                                    const float *dynamic, float *history, int dim, int n) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= dim)
        return;
    out[t * dim + c] = conv_value(in, coeff, dynamic, history, dim, t, c);
    if (n == 1)
        roll_history(history, dim, c, in[c]);
}

extern "C" __global__ void save_history(float *history, const float *in, int dim, int n) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= dim)
        return;
    float previous[3] = {history[c], history[dim + c], history[2 * dim + c]};
    for (int i = 0; i < 3; ++i) {
        int from = n + i - 3;
        history[i * dim + c] = from < 0 ? previous[from + 3] : in[from * dim + c];
    }
}

extern "C" __global__ void add(float *out, const float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = a[i] + b[i];
}

extern "C" __global__ void gate_attention(float *out, const float *gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] *= sigmoid(gate[i]);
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
                if (candidates[i] > candidates[best])
                    best = i;
            indices[rank] = best;
            candidates[best] = -INFINITY;
        }
        __syncthreads();
        if (expert == indices[rank])
            chosen[rank] = p;
        __syncthreads();
    }
    if (expert < selected) {
        int slot = token * selected + expert;
        int id = indices[expert];
        ids[slot] = id;
        float total = 1e-20f;
        for (int i = 0; i < selected; ++i)
            total += chosen[i];
        weights[slot] = 8.f * chosen[expert] / total;
        if (usage)
            atomicAdd(usage + id, 1);
        if (n > 1)
            pairs[id * n + atomicAdd(counts + id, 1)] = slot;
    }
}

extern "C" __global__ void combine(float *out, const float *expert_output, const float *weights,
                                   int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements)
        return;
    int start = i / width * selected;
    int col = i % width;
    float sum = 0;
    for (int j = 0; j < selected; ++j)
        sum += expert_output[(start + j) * width + col] * weights[start + j];
    out[i] = sum;
}

#if defined(INK_ROCBLAS)
extern "C" __global__ void sort_expert_pairs(int *pairs, const int *counts, int batch) {
    int expert = blockIdx.x;
    int count = counts[expert];
    if (count < 2)
        return;
    __shared__ int rows[max_prefill_batch];
    // Pad a bitonic sorting network to the next power of two.
    int size = 1 << (32 - __clz((unsigned)count - 1));
    int *source = pairs + expert * batch;
    int thread = threadIdx.x;
    for (int i = thread; i < size; i += blockDim.x)
        rows[i] = i < count ? source[i] : batch * selected;
    __syncthreads();

    for (int block = 2; block <= size; block *= 2) {
        for (int step = block / 2; step; step /= 2) {
            for (int pair = thread; pair < size / 2; pair += blockDim.x) {
                int left = 2 * pair - (pair & (step - 1));
                int right = left + step;
                int a = rows[left], b = rows[right];
                bool ascending = (left & block) == 0;
                rows[left] = ascending ? min(a, b) : max(a, b);
                rows[right] = ascending ? max(a, b) : min(a, b);
            }
            __syncthreads();
        }
    }
    for (int i = thread; i < count; i += blockDim.x)
        source[i] = rows[i];
}

extern "C" __global__ void blas_gather(float *out, const float *input, const int *experts_order,
                                       const int *counts, const int *pairs, int batch, int n,
                                       int width_in, int stride, int first) {
    int expert_slot = blockIdx.z, item = first + blockIdx.y;
    int expert = experts_order[expert_slot];
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width_in)
        return;
    float value = 0;
    if (item < counts[expert]) {
        int slot = pairs[expert * batch + item];
        value = input[(size_t)(slot / stride) * width_in + col];
    }
    out[((size_t)expert_slot * n + blockIdx.y) * width_in + col] = value;
}

extern "C" __global__ void blas_scatter(float *out, const float *in, Matrix m, const int *experts_order,
                                        const int *counts, const int *pairs, int batch, int n,
                                        int first) {
    int expert_slot = blockIdx.z, item = first + blockIdx.y;
    int expert = experts_order[expert_slot];
    if (item >= counts[expert])
        return;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int dest_rows = m.fused_situ ? inner : m.rows;
    if (col >= dest_rows)
        return;
    const float *value = in + ((size_t)expert_slot * n + blockIdx.y) * m.rows + col;
    float scale = m.scales ? m.scales[expert] : 1.f;
    int slot = pairs[expert * batch + item];
    out[(size_t)slot * dest_rows + col] =
        m.fused_situ ? situ_pair(value[0] * scale, value[inner] * scale) : value[0] * scale;
}

__device__ __forceinline__ void unpack_matrix(int type, Matrix m, float *out, const int *order) {
    int row = blockIdx.x, item = blockIdx.y;
    const uint8_t *packed = matrix_row(m, order ? order[item] : 0, row, 0);
    float *result = out + ((size_t)item * m.rows + row) * m.cols;
    for (int i = threadIdx.x * 8; i < m.cols; i += blockDim.x * 8)
        decode_octet(type, packed, i, result + i);
}

// Decode each quantized row in octets, then store columns of the
// expanded tile contiguously for rocBLAS's non-transposed operand.
__device__ __forceinline__ void unpack_matrix_transpose(int type, Matrix m, float *out,
                                                        const int *order) {
    enum {
        tile = expert_unpack_tile,
        lanes_per_row = tile / 8
    };
    int first_row = blockIdx.x * tile, first_col = blockIdx.z * tile;
    int expert_slot = blockIdx.y, expert = order[expert_slot];
    int lane = threadIdx.x;
    int row = lane / lanes_per_row, column = (lane % lanes_per_row) * 8;
    __shared__ float expanded[tile][tile + 1];
    float decoded[8];
    decode_octet(type, matrix_row(m, expert, first_row + row, 0), first_col + column, decoded);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        expanded[row][column + i] = decoded[i];
    __syncthreads();
    float *result = out + (size_t)expert_slot * m.rows * m.cols;
    for (int i = lane; i < tile * tile; i += expert_unpack_threads) {
        int r = i % tile, c = i / tile;
        result[(size_t)(first_col + c) * m.rows + first_row + r] = expanded[r][c];
    }
}

#define UNPACK(T) \
    extern "C" __global__ void unpack_##T(Matrix m, float *out, const int *order) { \
        unpack_matrix(T, m, out, order); \
    } \
    extern "C" __global__ void unpack_transpose_##T(Matrix m, float *out, const int *order) { \
        unpack_matrix_transpose(T, m, out, order); \
    }
UNPACK(8)
UNPACK(12)
UNPACK(13)
UNPACK(14)
UNPACK(16)
UNPACK(17)
UNPACK(18)
UNPACK(19)
UNPACK(20)
UNPACK(21)
UNPACK(22)
UNPACK(23)
UNPACK(30)
UNPACK(42)
#undef UNPACK
#endif

#define MATRIX_KERNELS(T) \
    extern "C" __global__ void vector_##T(Matrix m, const float *x, float *y, const int *ids, \
                                          int stride) { \
        matvec_impl(T, false, m, x, y, ids, stride); \
    } \
    extern "C" __global__ void expert_vector_##T(Matrix m, const float *x, float *y, const int *ids, \
                                                 int stride) { \
        matvec_impl(T, true, m, x, y, ids, stride); \
    } \
    extern "C" __global__ void tiled_##T(Matrix m, const float *x, float *y, int n, const int *counts, \
                                         const int *pairs, int stride) { \
        matmul_impl(T, false, m, x, y, n, counts, pairs, stride); \
    } \
    extern "C" __global__ void expert_tiled_##T(Matrix m, const float *x, float *y, int n, \
                                                const int *counts, const int *pairs, int stride) { \
        matmul_impl(T, true, m, x, y, n, counts, pairs, stride); \
    }

MATRIX_KERNELS(0)
MATRIX_KERNELS(8)
MATRIX_KERNELS(12)
MATRIX_KERNELS(13)
MATRIX_KERNELS(14)
MATRIX_KERNELS(16)
MATRIX_KERNELS(17)
MATRIX_KERNELS(18)
MATRIX_KERNELS(19)
MATRIX_KERNELS(20)
MATRIX_KERNELS(21)
MATRIX_KERNELS(22)
MATRIX_KERNELS(23)
MATRIX_KERNELS(30)
MATRIX_KERNELS(42)

__device__ static void *cache_row(Cache cache, int position, int head) {
    int item = position % cache.capacity;
    uint8_t *base = (uint8_t *)(item < cache.resident ? cache.device : cache.tail);
    bool in_vram = item < cache.resident;
    int row = in_vram ? item : item - cache.resident;
    int pitch = in_vram ? cache.resident : cache.tail_capacity;
    return base +
           ((size_t)head * pitch + row) * (cache.q8 ? q8_head_bytes : 2 * head_dim * sizeof(float));
}

__device__ static float cache_value(const void *row, int column, bool q8) {
    if (!q8)
        return ((const float *)row)[column];
    const uint8_t *block = (const uint8_t *)row + column / wave * 34;
    return f16(block) * (int8_t)block[2 + column % wave];
}

__device__ static void cache_store(void *row, int column, float value, bool q8) {
    if (!q8) {
        ((float *)row)[column] = value;
        return;
    }

    float maximum = fabsf(value);
    for (int offset = wave / 2; offset; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, wave));
    float scale = maximum / 127.f;
    int code = scale ? (int)roundf(value * (1.f / scale)) : 0;
    uint8_t *block = (uint8_t *)row + column / wave * 34;
    if (column % wave == 0)
        *(uint16_t *)block = __half_as_ushort(__float2half_rn(scale));
    block[2 + column % wave] = (uint8_t)code;
}

extern "C" __global__ void expand_q8_kv(void *out, Cache cache, int keys, int first_head, bool half) {
    int key = blockIdx.x * 4 + threadIdx.x / wave;
    int lane = threadIdx.x % wave;
    if (key >= keys)
        return;
    const uint8_t *row = (const uint8_t *)cache_row(cache, key, first_head + blockIdx.y);
    size_t target = ((size_t)blockIdx.y * keys + key) * 2 * head_dim;
    #pragma unroll
    for (int column = lane; column < 2 * head_dim; column += wave) {
        float value = cache_value(row, column, true);
        if (half)
            ((__half *)out)[target + column] = __float2half_rn(value);
        else
            ((float *)out)[target + column] = value;
    }
}

extern "C" __global__ void save_kv(Cache cache, const float *k, const float *v, const int *start,
                                   int offset) {
    int token = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < kv_width) {
        void *row = cache_row(cache, *start + offset + token, c / head_dim);
        cache_store(row, c % head_dim, k[token * kv_width + c], cache.q8);
        cache_store(row, head_dim + c % head_dim, v[token * kv_width + c], cache.q8);
    }
}

extern "C" __global__ void kv_single(Cache cache, const float *raw_k, const float *raw_v,
                                     const float *k_coeff, const float *v_coeff, const float *k_taps,
                                     const float *v_taps, float *k_history, float *v_history,
                                     const int *pos) {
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
    void *row = cache_row(cache, *pos, head);
    cache_store(row, lane, k * (22.62741661f / fmaxf(sqrtf(k_sum), 22.62741661f)), cache.q8);
    cache_store(row, head_dim + lane, v * rsqrtf(v_sum / head_dim + 1e-6f), cache.q8);
}

extern "C" __global__ void expert_output_single(float *cur, const float *residual, const float *output,
                                                const float *weights, const float *coeff,
                                                float *history) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width)
        return;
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

extern "C" __global__ void relative_scores(float *out, const float *r, const float *table,
                                           int first_head) {
    int distance = blockIdx.x * blockDim.x + threadIdx.x;
    int head = first_head + blockIdx.y + blockIdx.z * heads;
    float score = 0;
    if (distance < extent) {
        for (int i = 0; i < relative; ++i)
            score = fmaf(r[head * relative + i], table[distance * relative + i], score);
        out[head * extent + distance] = score;
    }
}

// Split-K Flash Attention. The online softmax includes the sink as one
// extra entry whose value is zero. Merge normalizers before dividing.
extern "C" __global__ void attention_parts(float *partial, Cache cache, const float *q,
                                           const float *bias, const float *sinks, const int *position,
                                           int offset, int window) {
    int start = *position + offset;
    int token = blockIdx.y, head = blockIdx.x, split = blockIdx.z, lane = threadIdx.x;
    int pos = start + token;
    int first = (window ? max(0, pos - window + 1) : 0) + split * span;
    int end = min(pos + 1, first + span);
    size_t head_row = token * heads + head;
    float *out = partial + (head_row * gridDim.z + split) * part_size;
    const float *query = q + head_row * head_dim + lane;
    float query_values[4];
    for (int i = 0; i < 4; ++i)
        query_values[i] = query[i * wave];
    float numerator[4] = {0};
    float high = split ? -INFINITY : sinks[head_row];
    float total = split ? 0.f : 1.f;
    for (int cursor = first; cursor < end; ++cursor) {
        const void *kv = cache_row(cache, cursor, head / (heads / kv_heads));
        float dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            dot = fmaf(query_values[i], cache_value(kv, i * wave + lane, cache.q8), dot);
        dot = wave_sum(dot) * 0.08838834764831845f;
        int distance = pos - cursor;
        if (distance < extent)
            dot += bias[head_row * extent + distance];
        const float new_high = fmaxf(high, dot);
        const float a = expf(high - new_high);
        const float b = expf(dot - new_high);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            numerator[i] =
                fmaf(b, cache_value(kv, head_dim + i * wave + lane, cache.q8), numerator[i] * a);
        total = fmaf(total, a, b);
        high = new_high;
    }
    for (int i = 0; i < 4; ++i)
        out[i * wave + lane] = numerator[i];
    if (!lane) {
        out[head_dim] = high;
        out[head_dim + 1] = total;
    }
}

extern "C" __global__ void attention_decode_gqa(float *partial, Cache cache, const float *q,
                                                const float *bias, const float *sinks,
                                                const int *position, int offset, int window) {
    enum {
        group_size = heads / kv_heads
    };
    const int kv_head = blockIdx.x, split = blockIdx.z, lane = threadIdx.x;
    const int pos = *position + offset;
    const int first = split * span, end = min(pos + 1, first + span);
    float query[group_size][4], numerator[group_size][4] = {{0}};
    float high[group_size], total[group_size];

    #pragma unroll
    for (int h = 0; h < group_size; ++h) {
        int head = kv_head * group_size + h;
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            query[h][d] = q[head * head_dim + lane + d * wave];
        high[h] = split ? -INFINITY : sinks[head];
        total[h] = split ? 0.f : 1.f;
    }
    for (int key = first; key < end; ++key) {
        const void *p = cache_row(cache, key, kv_head);
        float k[4], v[4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            k[d] = cache_value(p, d * wave + lane, cache.q8);
            v[d] = cache_value(p, head_dim + d * wave + lane, cache.q8);
        }
        const int distance = pos - key;
        #pragma unroll
        for (int h = 0; h < group_size; ++h) {
            float dot = 0;
            #pragma unroll
            for (int d = 0; d < 4; ++d)
                dot = fmaf(query[h][d], k[d], dot);
            dot = wave_sum(dot) * 0.08838834764831845f;
            const int head = kv_head * group_size + h;
            if (distance < extent)
                dot += bias[head * extent + distance];
            const bool larger = dot > high[h];
            const float p = expf(-fabsf(dot - high[h]));
            const float a = larger ? p : 1.f;
            const float b = larger ? 1.f : p;
            #pragma unroll
            for (int d = 0; d < 4; ++d)
                numerator[h][d] = fmaf(b, v[d], numerator[h][d] * a);
            total[h] = fmaf(total[h], a, b);
            high[h] = fmaxf(high[h], dot);
        }
    }
    #pragma unroll
    for (int h = 0; h < group_size; ++h) {
        int head = kv_head * group_size + h;
        float *out = partial + ((size_t)head * gridDim.z + split) * part_size;
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            out[d * wave + lane] = numerator[h][d];
        if (!lane) {
            out[head_dim] = high[h];
            out[head_dim + 1] = total[h];
        }
    }
}

// Four groups of eight lanes read different keys. Each group reuses its
// key and value across all query heads sharing the KV head.
extern "C" __global__
__launch_bounds__(32) void attention_decode_q8(float *partial, Cache cache, const float *q,
                                               const float *r, const float *table, const float *sinks,
                                               const int *position, int split_span) {
    enum {
        group = heads / kv_heads,
        lanes_per_key = 8,
        keys_per_wave = wave / lanes_per_key,
        features = head_dim / lanes_per_key
    };
    int lane = threadIdx.x, feature = lane % lanes_per_key, key_lane = lane / lanes_per_key;
    int kv_head = blockIdx.x, split = blockIdx.z, pos = *position;
    int first = split * split_span, last = min(pos + 1, first + split_span);
    float query[group][features], numerators[group][features] = {{0}};
    float high[group], total[group];
    bool include_sink = split == 0 && key_lane == 0;
    #pragma unroll
    for (int h = 0; h < group; ++h) {
        int head = kv_head * group + h;
        #pragma unroll
        for (int d = 0; d < features; ++d)
            query[h][d] = q[head * head_dim + d * lanes_per_key + feature];
        high[h] = include_sink ? sinks[head] : -INFINITY;
        total[h] = include_sink ? 1.f : 0.f;
    }
    for (int base = first; base < last; base += keys_per_wave) {
        int key = base + key_lane;
        bool valid = key < last;
        int distance = pos - key;
        const void *row = cache_row(cache, valid ? key : base, kv_head);
        float k[features], v[features];
        #pragma unroll
        for (int d = 0; d < features; ++d) {
            int column = d * lanes_per_key + feature;
            k[d] = cache_value(row, column, true);
            v[d] = cache_value(row, head_dim + column, true);
        }
        float rel0 = 0.f, rel1 = 0.f;
        if (valid && distance < extent) {
            rel0 = table[distance * relative + feature];
            rel1 = table[distance * relative + lanes_per_key + feature];
        }
        #pragma unroll
        for (int h = 0; h < group; ++h) {
            float dot = 0.f;
            #pragma unroll
            for (int d = 0; d < features; ++d)
                dot = fmaf(query[h][d], k[d], dot);
            const float *rel = r + (kv_head * group + h) * relative;
            float bias = fmaf(rel[lanes_per_key + feature], rel1, rel[feature] * rel0);
            #pragma unroll
            for (int step = lanes_per_key / 2; step; step /= 2) {
                dot += __shfl_xor(dot, step, lanes_per_key);
                bias += __shfl_xor(bias, step, lanes_per_key);
            }
            if (valid) {
                float score = fmaf(dot, 0.08838834764831845f, bias);
                bool larger = score > high[h];
                float p = expf(-fabsf(score - high[h]));
                float a = larger ? p : 1.f, b = larger ? 1.f : p;
                #pragma unroll
                for (int d = 0; d < features; ++d)
                    numerators[h][d] = fmaf(b, v[d], numerators[h][d] * a);
                total[h] = fmaf(total[h], a, b);
                high[h] = fmaxf(high[h], score);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < group; ++h) {
        float peak = fmaxf(high[h], __shfl_xor(high[h], lanes_per_key, wave));
        peak = fmaxf(peak, __shfl_xor(peak, wave / 2, wave));
        float scale = total[h] ? expf(high[h] - peak) : 0.f;
        float sum = total[h] * scale;
        sum += __shfl_xor(sum, lanes_per_key, wave);
        sum += __shfl_xor(sum, wave / 2, wave);
        int head = kv_head * group + h;
        float *out = partial + ((size_t)head * gridDim.z + split) * part_size;
        #pragma unroll
        for (int d = 0; d < features; ++d) {
            float value = numerators[h][d] * scale;
            value += __shfl_xor(value, lanes_per_key, wave);
            value += __shfl_xor(value, wave / 2, wave);
            if (!key_lane)
                out[d * lanes_per_key + feature] = value;
        }
        if (!lane) {
            out[head_dim] = peak;
            out[head_dim + 1] = sum;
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
extern "C" __global__ void attention_prefill(float *partial, Cache cache, const float *q,
                                             const float *bias, const float *sinks, const int *position,
                                             int offset, int window, int batch) {
    int start = *position + offset;
    enum {
        key_tile = 32,
        group_size = heads / kv_heads,
        queries = query_tile * group_size
    };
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
                base + key < upper ? cache_value(cache_row(cache, base + key, kv_head), d, cache.q8)
                                   : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int slot = wave_id + j * query_tile;
            const int token = token0 + slot / group_size;
            const int q_head = query0 + slot % group_size;
            const int distance = start + token - (base + lane);
            const bool valid =
                token < batch && base + lane < upper && distance >= 0 && (!window || distance < window);
            float score = 0;
            #pragma unroll 8
            for (int d = 0; d < head_dim; ++d)
                score = fmaf(query[slot][d], kv_tile[d * (key_tile + 1) + lane], score);
            score *= 0.08838834764831845f;
            if (valid && distance < extent)
                score += bias[(token * heads + q_head) * extent + distance];
            if (!valid)
                score = -INFINITY;
            float new_high = fmaxf(high[j], wave_max(score));
            float carry = isfinite(high[j]) ? expf(high[j] - new_high) : 0.f;
            float p = valid ? expf(score - new_high) : 0.f;
            total[j] = fmaf(total[j], carry, wave_sum(p));
            high[j] = new_high;
            probability[slot][lane] = p;
            #pragma unroll
            for (int f = 0; f < 4; ++f)
                numerator[j][f] *= carry;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < key_tile * head_dim; i += query_tile * wave) {
            const int key = i / head_dim, d = i % head_dim;
            kv_tile[i] = base + key < upper ? cache_value(cache_row(cache, base + key, kv_head),
                                                          head_dim + d, cache.q8)
                                            : 0.f;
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
                    numerator[j][f] =
                        fmaf(p, kv_tile[key * head_dim + lane + f * wave], numerator[j][f]);
            }
        }
        __syncthreads();
    }
    for (int j = 0; j < 3; ++j) {
        const int slot = wave_id + j * query_tile;
        const int token = token0 + slot / group_size;
        const int q_head = query0 + slot % group_size;
        if (token >= batch)
            continue;
        const size_t head_row = token * heads + q_head;
        float *out = partial + (head_row * gridDim.z + split) * part_size;
        for (int f = 0; f < 4; ++f)
            out[f * wave + lane] = numerator[j][f];
        if (!lane) {
            out[head_dim] = high[j];
            out[head_dim + 1] = total[j];
        }
    }
}

typedef _Float16 HalfPair __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t pack_pair(float first, float second) {
    HalfPair values = {(_Float16)first, (_Float16)second};
    return __builtin_bit_cast(uint32_t, values);
}

__device__ __forceinline__ float dot_pair(uint32_t a, uint32_t b, float sum) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(HalfPair, a), __builtin_bit_cast(HalfPair, b), sum,
                                  false);
}

// Global attention positions are linear and never wrap around the cache.
__device__ __forceinline__ const uint8_t *q8_global_row(const uint8_t *prefix, const uint8_t *tail,
                                                        int resident, int key) {
    if (key < resident)
        return prefix + (size_t)key * q8_head_bytes;
    return tail + (size_t)(key - resident) * q8_head_bytes;
}

// The wave limit controls register allocation for the 512-thread gfx1030 tile.
extern "C" __global__
__launch_bounds__(q8_query_tile * wave, 14) void attention_prefill_q8_half(
    float *partial, Cache cache, const float *q, const float *relative_query, const float *table,
    const float *sinks, const int *position, int offset, int batch, int split_span) {
    enum {
        key_tile = wave,
        group_size = heads / kv_heads,
        queries = q8_query_tile * group_size,
        pairs = head_dim / 2
    };
    int start = *position + offset;
    int kv_head = blockIdx.x, token0 = blockIdx.y * q8_query_tile;
    int split = blockIdx.z, lane = threadIdx.x % wave, wave_id = threadIdx.x / wave;
    int lower = split * split_span;
    int upper = min(start + min(batch, token0 + q8_query_tile), lower + split_span);
    int query0 = kv_head * group_size;
    const uint8_t *prefix = (const uint8_t *)cache.device;
    const uint8_t *tail = (const uint8_t *)cache.tail;
    if (prefix)
        prefix += (size_t)kv_head * cache.resident * q8_head_bytes;
    if (tail)
        tail += (size_t)kv_head * cache.tail_capacity * q8_head_bytes;
    // Sixteen waves share each expanded K/V tile. Each wave uses its
    // fragments for three queries sharing the KV head.
    __shared__ uint32_t keys[pairs][key_tile + 1];
    __shared__ uint4 values[key_tile / 2][wave];
    __shared__ uint32_t query[queries][pairs];
    __shared__ uint32_t probability[queries][key_tile / 2];

    for (int i = threadIdx.x; i < queries * pairs; i += q8_query_tile * wave) {
        int slot = i / pairs, pair = i % pairs;
        int token = token0 + slot / group_size;
        int head = query0 + slot % group_size;
        const float *row = q + ((size_t)min(token, batch - 1) * heads + head) * head_dim;
        query[slot][pair] = pack_pair(row[2 * pair], row[2 * pair + 1]);
    }

    float high[group_size], total[group_size], numerator[group_size][head_dim / wave] = {{0}};
    #pragma unroll
    for (int j = 0; j < group_size; ++j) {
        int slot = wave_id + j * q8_query_tile;
        int token = token0 + slot / group_size;
        int head = query0 + slot % group_size;
        bool include_sink = split == 0 && token < batch;
        high[j] = include_sink ? sinks[token * heads + head] : -INFINITY;
        total[j] = include_sink ? 1.f : 0.f;
    }
    for (int base = lower; base < upper; base += key_tile) {
        for (int i = threadIdx.x; i < key_tile * pairs; i += q8_query_tile * wave) {
            int key = base + i / pairs, pair = i % pairs;
            const uint8_t *row = q8_global_row(prefix, tail, cache.resident, min(key, upper - 1));
            // Q8_0 rows and blocks are 2-byte aligned. A key pair shares
            // one scale and its two codes can be loaded together.
            const uint8_t *block = row + pair / (wave / 2) * 34;
            float scale = __half2float(__ushort_as_half(*(const uint16_t *)block));
            uint16_t codes = *(const uint16_t *)(block + 2 + pair % (wave / 2) * 2);
            keys[pair][i / pairs] =
                pack_pair(scale * (int8_t)(codes & 255), scale * (int8_t)(codes >> 8));
        }
        // Each lane loads its four value features for a key pair. The
        // vector layout keeps those features together for the value dot.
        for (int i = threadIdx.x; i < key_tile / 2 * wave; i += q8_query_tile * wave) {
            int pair = i / wave, feature = i % wave;
            int key = base + 2 * pair;
            const void *a = q8_global_row(prefix, tail, cache.resident, min(key, upper - 1));
            const void *b = q8_global_row(prefix, tail, cache.resident, min(key + 1, upper - 1));
            uint32_t packed[head_dim / wave];
            #pragma unroll
            for (int d = 0; d < head_dim / wave; ++d) {
                int col = head_dim + d * wave + feature;
                packed[d] = pack_pair(cache_value(a, col, true), cache_value(b, col, true));
            }
            values[pair][feature] = (uint4){packed[0], packed[1], packed[2], packed[3]};
        }
        __syncthreads();
        float scores[group_size] = {};
        #pragma unroll 4
        for (int d = 0; d < pairs; ++d) {
            uint32_t key = keys[d][lane];
            #pragma unroll
            for (int j = 0; j < group_size; ++j)
                scores[j] = dot_pair(query[wave_id + j * q8_query_tile][d], key, scores[j]);
        }
        #pragma unroll
        for (int j = 0; j < group_size; ++j) {
            int slot = wave_id + j * q8_query_tile;
            int token = token0 + slot / group_size;
            int head = query0 + slot % group_size;
            int distance = start + token - base - lane;
            bool valid = token < batch && base + lane < upper && distance >= 0;
            float score = scores[j] * 0.08838834764831845f;
            if (valid && distance < extent) {
                float rel_score = 0.f;
                const float *rel = relative_query + (token * heads + head) * relative;
                const float *weights = table + distance * relative;
                #pragma unroll
                for (int d = 0; d < relative; ++d)
                    rel_score = fmaf(rel[d], weights[d], rel_score);
                score += rel_score;
            }
            if (!valid)
                score = -INFINITY;
            float peak = fmaxf(high[j], wave_max(score));
            float carry = isfinite(high[j]) ? expf(high[j] - peak) : 0.f;
            float p = valid ? expf(score - peak) : 0.f;
            total[j] = fmaf(total[j], carry, wave_sum(p));
            high[j] = peak;
            // The value dot consumes a pair of probabilities per key pair.
            float even = __shfl(p, 2 * (lane % (wave / 2)), wave);
            float odd = __shfl(p, 2 * (lane % (wave / 2)) + 1, wave);
            if (lane < wave / 2)
                probability[slot][lane] = pack_pair(even, odd);
            #pragma unroll
            for (int d = 0; d < head_dim / wave; ++d)
                numerator[j][d] *= carry;
        }
        __syncthreads();
        #pragma unroll 2
        for (int key = 0; key < key_tile / 2; ++key) {
            uint32_t pair_probability[group_size];
            #pragma unroll
            for (int j = 0; j < group_size; ++j)
                pair_probability[j] = probability[wave_id + j * q8_query_tile][key];
            uint4 packed = values[key][lane];
            const uint32_t features[] = {packed.x, packed.y, packed.z, packed.w};
            #pragma unroll
            for (int d = 0; d < head_dim / wave; ++d) {
                #pragma unroll
                for (int j = 0; j < group_size; ++j)
                    numerator[j][d] = dot_pair(pair_probability[j], features[d], numerator[j][d]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < group_size; ++j) {
        int slot = wave_id + j * q8_query_tile;
        int token = token0 + slot / group_size;
        int head = query0 + slot % group_size;
        if (token >= batch)
            continue;
        size_t row = token * heads + head;
        float *out = partial + (row * gridDim.z + split) * part_size;
        #pragma unroll
        for (int d = 0; d < head_dim / wave; ++d)
            out[d * wave + lane] = numerator[j][d];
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
        for (int z = 0; z < splits; ++z)
            high = fmaxf(high, parts[z * part_size + head_dim]);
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
    for (int z = col; z < splits; z += head_dim)
        high = fmaxf(high, parts[z * part_size + head_dim]);
    high = wave_max(high);
    if (col % wave == 0)
        maximum[wave_id] = high;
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
    if (col % wave == 0)
        normalizer[wave_id] = total;
    __syncthreads();
    total = (normalizer[0] + normalizer[1]) + (normalizer[2] + normalizer[3]);
    float sum = 0;
    for (int z = 0; z < splits; ++z)
        sum = fmaf(parts[z * part_size + col], factors[z], sum);
    output[row * head_dim + col] = sum / total;
}

#ifdef INK_ROCBLAS
extern "C" __global__ void weight_rows(float *scores, float *denom, const float *bias,
                                       const float *sinks, int keys, int queries, int start,
                                       int first_kv, int oldest, int window, __half *probabilities) {
    enum {
        group = heads / kv_heads
    };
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
            if (distance < extent)
                value += distance_bias[distance];
            high = fmaxf(high, value);
        }
    }
    high = wave_max(high);
    if (lane % wave == 0)
        peaks[wave_id] = high;
    __syncthreads();
    high = peaks[0];
    for (int w = 1; w < 8; ++w)
        high = fmaxf(high, peaks[w]);
    float sum = lane == 0 ? expf(sink - high) : 0;
    for (int k = lane; k < keys; k += 256) {
        int distance = query_pos - oldest - k;
        float p = 0;
        if (distance >= 0 && (!window || distance < window)) {
            float value = s[k];
            if (distance < extent)
                value += distance_bias[distance];
            p = expf(value - high);
        }
        if (probabilities)
            probabilities[(size_t)row * keys + k] = __float2half_rn(p);
        else
            s[k] = p;
        sum += p;
    }
    sum = wave_sum(sum);
    if (lane % wave == 0)
        totals[wave_id] = sum;
    __syncthreads();
    if (!lane) {
        sum = 0;
        for (int i = 0; i < 8; ++i)
            sum += totals[i];
        denom[row] = sum;
    }
}

extern "C" __global__ void reorder_q(void *packed, const float *q, int queries, int first_head,
                                     bool half) {
    enum {
        group = heads / kv_heads
    };
    int head = first_head + blockIdx.x, token = blockIdx.y, feature = threadIdx.x;
    int row = head / group * queries * group + token * group + head % group;
    float value = q[(token * heads + head) * head_dim + feature];
    if (half)
        ((__half *)packed)[row * head_dim + feature] = __float2half_rn(value);
    else
        ((float *)packed)[row * head_dim + feature] = value;
}

extern "C" __global__ void reorder_output(float *out, const float *packed, const float *denom,
                                          int queries, int first_head) {
    enum {
        group = heads / kv_heads
    };
    int head = first_head + blockIdx.x, token = blockIdx.y, feature = threadIdx.x;
    int row = head / group * queries * group + token * group + head % group;
    out[(token * heads + head) * head_dim + feature] = packed[row * head_dim + feature] / denom[row];
}
#endif
extern "C" __global__ void quant_probe(const uint8_t *data, float *out, float *grouped, int type,
                                       int columns, int stride) {
    int row = blockIdx.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= columns)
        return;
    const uint8_t *packed = data + row * stride;
    float decoded[8];
    decode_octet(type, packed, col, decoded);
    for (int j = 0; j < 8; ++j) {
        out[row * columns + col + j] = decode(type, packed, col + j);
        grouped[row * columns + col + j] = decoded[j];
    }
}
