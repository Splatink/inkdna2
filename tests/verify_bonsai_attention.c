#include "kernel_types.h"
#include "common.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

static void launch(hipFunction_t fn, int x, int y, int threads, void **args) {
    HIP(hipModuleLaunchKernel(fn, x, y, 1, threads, 1, 1, 0, nullptr, args, nullptr));
}

static void *device(size_t bytes) {
    void *p;
    HIP(hipMalloc(&p, bytes));
    return p;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "--timing")))
        fail("Usage: verify_bonsai_attention CODE_OBJECT [--timing]");
    enum { context = 8192, channels = bonsai_kv_heads * bonsai_head,
           rows = bonsai_attention_rows, query_values = rows * bonsai_value };
    HIP(hipInit(0));
    hipModule_t module;
    hipFunction_t single, four, grouped, merge, pack_q4, pack_f16;
    HIP(hipModuleLoad(&module, argv[1]));
    HIP(hipModuleGetFunction(&single, module, "bonsai_attention"));
    HIP(hipModuleGetFunction(&four, module, "bonsai_attention_four"));
    HIP(hipModuleGetFunction(&grouped, module, "bonsai_attention_heads"));
    HIP(hipModuleGetFunction(&merge, module, "bonsai_attention_merge"));
    HIP(hipModuleGetFunction(&pack_q4, module, "bonsai_kv_store_q4"));
    HIP(hipModuleGetFunction(&pack_f16, module, "bonsai_kv_store"));

    size_t length = (size_t)context * channels;
    float *host = allocate(length, sizeof *host);
    float *input_k = device(length * sizeof *host), *input_v = device(length * sizeof *host);
    for (size_t i = 0; i < length; ++i) host[i] = sinf(i * 0.013f);
    HIP(hipMemcpy(input_k, host, length * sizeof *host, hipMemcpyHostToDevice));
    for (size_t i = 0; i < length; ++i) host[i] = cosf(i * 0.007f) * 0.7f;
    HIP(hipMemcpy(input_v, host, length * sizeof *host, hipMemcpyHostToDevice));
    free(host);
    float *query = device(query_values * sizeof(float)), *gate = device(query_values * sizeof(float));
    float *row = allocate(query_values, sizeof *row);
    for (int i = 0; i < query_values; ++i) row[i] = sinf(i * 0.011f);
    HIP(hipMemcpy(query, row, query_values * sizeof(float), hipMemcpyHostToDevice));
    for (int i = 0; i < query_values; ++i) row[i] = cosf(i * 0.017f);
    HIP(hipMemcpy(gate, row, query_values * sizeof(float), hipMemcpyHostToDevice));

    size_t parts_bytes = (size_t)context / bonsai_attention_tile * rows * bonsai_heads *
        bonsai_attention_record * sizeof(float);
    float *parts = device(parts_bytes), *out = device(query_values * sizeof(float));
    float *expected = allocate(query_values, sizeof *expected);
    const int starts[] = {62, 511, context - rows};
    for (int precision = 0; precision < 2; ++precision) {
        bool q4 = precision != 0;
        size_t cache_bytes = q4 ? length / 32 * 18 : length * 2;
        void *k = device(cache_bytes), *v = device(cache_bytes);
        int zero = 0;
        void *pack_args[] = {&k, &v, &input_k, &input_v, &zero};
        launch(q4 ? pack_q4 : pack_f16, q4 ? 1 : channels / 128, context,
               q4 ? channels / 32 : 128, pack_args);
        for (unsigned j = 0; j < sizeof starts / sizeof *starts; ++j) {
            int position = starts[j], pitch = (position + rows - 1) / bonsai_attention_tile + 1;
            void *work_args[] = {&parts, &query, &k, &v, &position, &pitch, &q4};
            void *merge_args[] = {&out, &parts, &gate, &position, &pitch};
            launch(single, bonsai_heads * pitch, rows, bonsai_head, work_args);
            launch(merge, bonsai_heads, rows, bonsai_head, merge_args);
            HIP(hipMemcpy(expected, out, query_values * sizeof(float), hipMemcpyDeviceToHost));
            launch(four, bonsai_heads * pitch, 1, bonsai_head, work_args);
            launch(merge, bonsai_heads, rows, bonsai_head, merge_args);
            HIP(hipMemcpy(row, out, query_values * sizeof(float), hipMemcpyDeviceToHost));
            for (int i = 0; i < query_values; ++i)
                if (!isfinite(row[i]) || !isfinite(expected[i])) fail("Non-finite attention output");
            if (memcmp(expected, row, query_values * sizeof(float)))
                fail("Grouped attention differs from single-row attention at position %d", position);
            printf("%s at position %d: %d byte-identical output rows\n", q4 ? "Q4_0" : "FP16", position, rows);
        }
        for (unsigned j = 0; j < sizeof starts / sizeof *starts; ++j) {
            int position = starts[j], pitch = position / bonsai_attention_tile + 1;
            void *work_args[] = {&parts, &query, &k, &v, &position, &pitch, &q4};
            void *merge_args[] = {&out, &parts, &gate, &position, &pitch};
            launch(single, bonsai_heads * pitch, 1, bonsai_head, work_args);
            launch(merge, bonsai_heads, 1, bonsai_head, merge_args);
            HIP(hipMemcpy(expected, out, bonsai_value * sizeof(float), hipMemcpyDeviceToHost));
            launch(grouped, bonsai_heads / bonsai_attention_head_group * pitch, 1, bonsai_head, work_args);
            launch(merge, bonsai_heads, 1, bonsai_head, merge_args);
            HIP(hipMemcpy(row, out, bonsai_value * sizeof(float), hipMemcpyDeviceToHost));
            if (memcmp(expected, row, bonsai_value * sizeof(float)))
                fail("Grouped query heads differ from individual heads at position %d", position);
            printf("%s at position %d: %d byte-identical query heads\n", q4 ? "Q4_0" : "FP16", position, bonsai_heads);
        }
        if (argc == 3) {
            hipEvent_t start, end;
            HIP(hipEventCreate(&start));
            HIP(hipEventCreate(&end));
            int position = context - rows, pitch = context / bonsai_attention_tile;
            void *args[] = {&parts, &query, &k, &v, &position, &pitch, &q4};
            for (int pass = 0; pass < 2; ++pass) {
                HIP(hipEventRecord(start, nullptr));
                for (int n = 0; n < 10; ++n)
                    launch(pass ? four : single, bonsai_heads * pitch, pass ? 1 : rows, bonsai_head, args);
                HIP(hipEventRecord(end, nullptr));
                HIP(hipEventSynchronize(end));
                float ms;
                HIP(hipEventElapsedTime(&ms, start, end));
                printf("%s %s %.4f ms per launch\n", q4 ? "Q4_0" : "FP16", pass ? "shared" : "baseline", ms / 10);
            }
            pitch = position / bonsai_attention_tile + 1;
            for (int pass = 0; pass < 2; ++pass) {
                int heads = pass ? bonsai_heads / bonsai_attention_head_group : bonsai_heads;
                HIP(hipEventRecord(start, nullptr));
                for (int n = 0; n < 10; ++n)
                    launch(pass ? grouped : single, heads * pitch, 1, bonsai_head, args);
                HIP(hipEventRecord(end, nullptr));
                HIP(hipEventSynchronize(end));
                float ms;
                HIP(hipEventElapsedTime(&ms, start, end));
                printf("%s %s query heads %.4f ms per launch\n", q4 ? "Q4_0" : "FP16",
                       pass ? "grouped" : "individual", ms / 10);
            }
            HIP(hipEventDestroy(end));
            HIP(hipEventDestroy(start));
        }
        HIP(hipFree(v));
        HIP(hipFree(k));
    }
    HIP(hipFree(out));
    HIP(hipFree(parts));
    HIP(hipFree(gate));
    HIP(hipFree(query));
    HIP(hipFree(input_v));
    HIP(hipFree(input_k));
    HIP(hipModuleUnload(module));
    free(expected);
    free(row);
}
