#include "kernel_types.h"
#include <errno.h>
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
    bool same_tile = argc >= 4 && !strcmp(argv[3], "--same-tile");
    if (argc != 3 && (!same_tile || argc > 5)) {
        fprintf(stderr, "Usage: %s BASELINE_CODE_OBJECT CANDIDATE_CODE_OBJECT "
                        "[--same-tile [CANDIDATE_SPAN]]\n",
                argv[0]);
        return 1;
    }
    const int tile[] = {same_tile ? q8_query_tile : query_tile, q8_query_tile};
    enum {
        positions = 65536,
        queries = 128,
        default_split = 1024,
        trials = 3,
        prefix_rows = 275
    };
    int spans[] = {default_split, default_split};
    if (argc == 5) {
        char *end;
        errno = 0;
        long value = strtol(argv[4], &end, 10);
        if (errno || end == argv[4] || *end || value < 128 || value > 4096 || value % wave) {
            fprintf(stderr, "Candidate span must be a multiple of %d between 128 and 4096\n", wave);
            return 1;
        }
        spans[1] = value;
    }
    int shortest = spans[0] < spans[1] ? spans[0] : spans[1];
    int max_splits = (positions + shortest - 1) / shortest;
    size_t bytes = (size_t)positions * kv_heads * q8_head_bytes;
    uint8_t *packed = malloc(bytes);
    if (!packed)
        return 1;
    for (size_t i = 0; i < bytes; i += 34) {
        packed[i] = (uint8_t)next();
        packed[i + 1] = 0x22 + next() % 6;
        for (int j = 2; j < 34; ++j)
            packed[i + j] = (uint8_t)(next() % 255 - 127);
    }
    HIP(hipInit(0));
    Cache cache = {upload(packed, bytes), nullptr, positions, positions, 0, true};
    free(packed);
    size_t cache_pitch = (size_t)positions * q8_head_bytes;
    size_t prefix_pitch = (size_t)prefix_rows * q8_head_bytes;
    void *prefix;
    HIP(hipMalloc(&prefix, kv_heads * prefix_pitch));
    HIP(hipMemcpy2D(prefix, prefix_pitch, cache.device, cache_pitch, prefix_pitch, kv_heads,
                    hipMemcpyDeviceToDevice));
    // Keep the staged tail pitched like the full device allocation. Its
    // physical pitch intentionally differs from its logical row count.
    Cache split_cache = {
        prefix, (uint8_t *)cache.device + prefix_pitch, positions, prefix_rows, positions, true};
    enum {
        elements = queries * heads * head_dim
    };
    float *q = malloc(elements * sizeof(float));
    float *a = malloc(elements * sizeof(float)), *b = malloc(elements * sizeof(float));
    if (!q || !a || !b)
        return 1;
    float r[queries * heads * relative], table[extent * relative], sink[queries * heads];
    for (int i = 0; i < elements; ++i)
        q[i] = ((int)(next() % 255) - 127) / 127.f;
    for (int i = 0; i < queries * heads * relative; ++i)
        r[i] = ((int)(next() % 255) - 127) / 127.f;
    for (int i = 0; i < extent * relative; ++i)
        table[i] = ((int)(next() % 255) - 127) / 255.f;
    for (int i = 0; i < queries * heads; ++i)
        sink[i] = ((int)(next() % 255) - 127) / 43.f;
    float *query = upload(q, elements * sizeof(float)), *rel = upload(r, sizeof r);
    float *bias = upload(table, sizeof table), *sinks = upload(sink, sizeof sink);
    int initial = 0, *position = upload(&initial, sizeof initial), offset = 0;
    float *out, *partial;
    HIP(hipMalloc((void **)&partial,
                  (size_t)queries * heads * max_splits * part_size * sizeof(float)));
    HIP(hipMalloc((void **)&out, elements * sizeof(float)));
    hipModule_t module[2];
    hipFunction_t read[2], merge[2][2];
    for (int i = 0; i < 2; ++i) {
        HIP(hipModuleLoad(&module[i], argv[i + 1]));
        HIP(hipModuleGetFunction(&read[i], module[i], "attention_prefill_q8_half"));
        HIP(hipModuleGetFunction(&merge[i][0], module[i], "attention_merge"));
        HIP(hipModuleGetFunction(&merge[i][1], module[i], "attention_merge_long"));
    }
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    const struct {
        int previous, batch;
        bool split;
    } setups[] = {{251, 71, true},      {1019, 9, false},    {1919, 128, false}, {16256, 128, true},
                  {32768, 128, false}, {65408, 128, false}, {65408, 128, true}};
    for (size_t s = 0; s < sizeof setups / sizeof *setups; ++s) {
        int pos = setups[s].previous, batch = setups[s].batch;
        Cache active = setups[s].split ? split_cache : cache;
        size_t output_count = (size_t)batch * heads * head_dim;
        HIP(hipMemcpy(position, &pos, sizeof pos, hipMemcpyHostToDevice));
        float *host[2] = {a, b};
        printf("prior %5d, batch %3d, %s cache, spans %d/%d\n", pos, batch,
               setups[s].split ? "split" : "resident", spans[0], spans[1]);
        for (int trial = 0; trial < trials; ++trial) {
            float ms[2];
            for (int j = 0; j < 2; ++j) {
                int i = (trial + j) % 2;
                int splits = (pos + batch + spans[i] - 1) / spans[i];
                bool long_merge = splits >= 64;
                unsigned shared = long_merge ? splits * sizeof(float) : 0;
                void *args[] = {&partial, &active, &query, &rel, &bias,
                                &sinks, &position, &offset, &batch, &spans[i]};
                void *finish[] = {&out, &partial, &splits};
                HIP(hipEventRecord(start, nullptr));
                for (int rep = 0; rep < 5; ++rep) {
                    HIP(hipModuleLaunchKernel(read[i], kv_heads, (batch + tile[i] - 1) / tile[i],
                                              splits, tile[i] * wave, 1, 1, 0, nullptr, args, nullptr));
                    HIP(hipModuleLaunchKernel(merge[i][long_merge], batch * heads, 1, 1, head_dim,
                                              1, 1, shared, nullptr, finish, nullptr));
                }
                HIP(hipEventRecord(stop, nullptr));
                HIP(hipEventSynchronize(stop));
                HIP(hipEventElapsedTime(&ms[i], start, stop));
                HIP(hipMemcpy(host[i], out, output_count * sizeof(float), hipMemcpyDeviceToHost));
            }
            double max = 0;
            size_t different = 0;
            for (size_t i = 0; i < output_count; ++i) {
                if (!isfinite(a[i]) || !isfinite(b[i]))
                    return 2;
                max = fmax(max, fabs((double)a[i] - b[i]));
                different += memcmp(a + i, b + i, sizeof *a) != 0;
            }
            printf("trial %d: baseline %.3f ms, candidate %.3f ms, different %zu/%zu, max delta %.9g\n",
                   trial + 1, ms[0] / 5, ms[1] / 5, different, output_count, max);
            if (spans[0] == spans[1] && different)
                return 3;
        }
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    for (int i = 0; i < 2; ++i)
        HIP(hipModuleUnload(module[i]));
    void *buffers[] = {cache.device, prefix, query, rel, bias, sinks, position, out, partial};
    for (size_t i = 0; i < sizeof buffers / sizeof *buffers; ++i)
        HIP(hipFree(buffers[i]));
    free(q);
    free(a);
    free(b);
}
