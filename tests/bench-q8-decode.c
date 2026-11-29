#include "kernel_types.h"
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP(call) \
    do { \
        hipError_t status = (call); \
        if (status != hipSuccess) { \
            fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status)); \
            exit(1); \
        } \
    } while (0)

static unsigned state = 123;
static unsigned next(void) {
    state = state * 1664525u + 1013904223u;
    return state >> 16;
}

static void *upload(const void *src, size_t size) {
    void *out;
    HIP(hipMalloc(&out, size));
    HIP(hipMemcpy(out, src, size, hipMemcpyHostToDevice));
    return out;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s KERNEL_CODE_OBJECT\n", argv[0]);
        return 1;
    }
    const int positions = 65536;
    size_t bytes = (size_t)positions * kv_heads * q8_head_bytes;
    uint8_t *packed = malloc(bytes);
    if (!packed)
        return 1;
    for (size_t i = 0; i < bytes; i += 34) {
        packed[i] = 0;
        packed[i + 1] = 0x24;
        // Each Q8_0 block uses an exact FP16 scale and deterministic signed codes.
        for (int j = 2; j < 34; ++j)
            packed[i + j] = (uint8_t)(next() % 255 - 127);
    }
    float q[heads * head_dim], r[heads * relative], table[extent * relative], sink[heads] = {};
    for (int i = 0; i < heads * head_dim; ++i)
        q[i] = ((int)(next() % 255) - 127) / 127.f;
    for (int i = 0; i < heads * relative; ++i)
        r[i] = ((int)(next() % 255) - 127) / 127.f;
    for (int i = 0; i < extent * relative; ++i)
        table[i] = ((int)(next() % 255) - 127) / 255.f;
    HIP(hipInit(0));
    Cache cache = {upload(packed, bytes), nullptr, positions, positions, 0, true};
    free(packed);
    float *query = upload(q, sizeof q), *rel = upload(r, sizeof r);
    float *bias = upload(table, sizeof table), *sinks = upload(sink, sizeof sink);
    int pos = positions - 1, *position = upload(&pos, sizeof pos);
    size_t count = (size_t)heads * head_dim;
    float *out[2], *partial;
    HIP(hipMalloc((void **)&partial, heads * (positions / span) * part_size * sizeof(float)));
    HIP(hipMalloc((void **)&out[0], count * sizeof(float)));
    HIP(hipMalloc((void **)&out[1], count * sizeof(float)));
    hipModule_t module;
    hipFunction_t read, merge;
    HIP(hipModuleLoad(&module, argv[1]));
    HIP(hipModuleGetFunction(&read, module, "attention_decode_q8"));
    HIP(hipModuleGetFunction(&merge, module, "attention_merge_long"));
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    float *a = malloc(count * sizeof(float)), *b = malloc(count * sizeof(float));
    if (!a || !b)
        return 1;
    int spans[] = {128, 160, 192, 224, 256, 320, 384, 512};
    // Each candidate sees the same packed KV and query. The first trial
    // includes startup effects, so report each trial separately.
    for (int trial = 0; trial < 3; ++trial) {
        for (size_t j = 0; j < sizeof spans / sizeof *spans; ++j) {
            int chunk = spans[j];
            int splits = (positions + chunk - 1) / chunk;
            bool baseline = chunk == span;
            float *target = out[baseline ? 0 : 1];
            void *args[] = {&partial, &cache, &query, &rel, &bias, &sinks, &position, &chunk};
            void *finish[] = {&target, &partial, &splits};
            HIP(hipEventRecord(start, nullptr));
            for (int i = 0; i < 32; ++i) {
                HIP(hipModuleLaunchKernel(read, kv_heads, 1, splits, wave, 1, 1, 0, nullptr, args,
                                          nullptr));
                HIP(hipModuleLaunchKernel(merge, heads, 1, 1, head_dim, 1, 1, splits * sizeof(float),
                                          nullptr, finish, nullptr));
            }
            HIP(hipEventRecord(stop, nullptr));
            HIP(hipEventSynchronize(stop));
            float elapsed;
            HIP(hipEventElapsedTime(&elapsed, start, stop));
            printf("trial %d, %3d keys per split, %.6f ms", trial + 1, chunk, elapsed / 32);
            HIP(hipMemcpy(baseline ? a : b, target, count * sizeof(float), hipMemcpyDeviceToHost));
            double max = 0, sse = 0;
            for (size_t i = 0; i < count; ++i) {
                double diff = baseline ? 0 : a[i] - b[i];
                if (!isfinite(a[i]) || (!baseline && !isfinite(b[i])))
                    return 2;
                max = fmax(max, fabs(diff));
                sse += diff * diff;
            }
            printf(", max delta %.9g, RMSE %.9g\n", max, sqrt(sse / count));
        }
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    HIP(hipModuleUnload(module));
    void *buffers[] = {cache.device, query, rel, bias, sinks, position, out[0], out[1], partial};
    for (size_t i = 0; i < sizeof buffers / sizeof *buffers; ++i)
        HIP(hipFree(buffers[i]));
    free(a);
    free(b);
}
