#include "gguf.h"
#include "kernel_types.h"

#include <ggml.h>
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

static void verify_projections(hipModule_t module, const uint8_t *packed, const float *weights,
                               int type, int rows, int cols, int stride) {
    enum { batch = 3 };
    Matrix matrix = {.data = packed, .cols = cols, .rows = rows, .type = type, .stride = stride};
    size_t input_bytes = (size_t)batch * cols * sizeof(float);
    size_t output_bytes = (size_t)batch * rows * sizeof(float);
    float *input = allocate(input_bytes, 1);
    float *output = allocate(output_bytes, 1);
    for (int i = 0; i < batch * cols; ++i)
        input[i] = sinf(i * 0.03125f);
    float *x, *y;
    HIP(hipMalloc((void **)&x, input_bytes));
    HIP(hipMalloc((void **)&y, input_bytes > output_bytes ? input_bytes : output_bytes));
    HIP(hipMemcpy(x, input, input_bytes, hipMemcpyHostToDevice));
    const int *ids = nullptr;
    int input_stride = 1, count = batch;
    for (int tiled = 0; tiled <= 1; ++tiled) {
        char name[32];
        snprintf(name, sizeof name, "%s_%d", tiled ? "tiled" : "vector", type);
        hipFunction_t kernel;
        HIP(hipModuleGetFunction(&kernel, module, name));
        void *vector_args[] = {&matrix, &x, &y, &ids, &input_stride};
        void *tiled_args[] = {&matrix, &x, &y, &count, &ids, &ids, &input_stride};
        HIP(hipModuleLaunchKernel(kernel, tiled ? (rows + 31) / 32 : (rows + 7) / 8,
                                  tiled ? 1 : batch, 1, tiled ? 64 : 128, 1, 1, 0,
                                  nullptr, tiled ? tiled_args : vector_args, nullptr));
        HIP(hipMemcpy(output, y, output_bytes, hipMemcpyDeviceToHost));
        double max_error = 0;
        for (int token = 0; token < batch; ++token)
            for (int row = 0; row < rows; ++row) {
                double expected = 0;
                for (int i = 0; i < cols; ++i)
                    expected += (double)input[token * cols + i] * weights[row * cols + i];
                float actual = output[token * rows + row];
                double error = fabs(expected - actual);
                if (!isfinite(actual) || error > 5e-5 + fabs(expected) * 5e-5)
                    fail("%s token %d row %d: expected %.9g, got %.9g", name, token, row, expected, actual);
                max_error = fmax(max_error, error);
            }
        printf("%-8s %8d values  max absolute error %.9g\n", name, batch * rows, max_error);
    }
    if (type == 143) {
        hipFunction_t kernel;
        int tokens[] = {rows - 1, 0, rows / 2};
        HIP(hipModuleGetFunction(&kernel, module, "bonsai_embedding"));
        HIP(hipMemcpy(x, tokens, sizeof tokens, hipMemcpyHostToDevice));
        void *args[] = {&matrix, &x, &y};
        HIP(hipModuleLaunchKernel(kernel, (cols + 127) / 128, batch, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        HIP(hipMemcpy(input, y, input_bytes, hipMemcpyDeviceToHost));
        for (int i = 0; i < batch; ++i)
            if (memcmp(input + i * cols, weights + tokens[i] * cols, cols * sizeof(float)))
                fail("PTQ1_0 embedding lookup differs from reference");
        printf("bonsai_embedding %d values  exact match\n", batch * cols);
    }
    HIP(hipFree(y));
    HIP(hipFree(x));
    free(output);
    free(input);
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) fail("Usage: verify_quant MODEL PROBE_CODE_OBJECT [ENGINE_CODE_OBJECT]");
    Gguf g = gguf_open(argv[1]);
    HIP(hipInit(0));
    hipModule_t module;
    HIP(hipModuleLoad(&module, argv[2]));
    hipModule_t engine_module = nullptr;
    if (argc == 4) HIP(hipModuleLoad(&engine_module, argv[3]));
    hipFunction_t fn;
    HIP(hipModuleGetFunction(&fn, module, "quant_probe"));
    bool checked[GGML_TYPE_COUNT] = {};
    for (size_t i = 0; i < g.tensor_count; ++i) {
        const Tensor *t = &g.tensors[i];
        if (t->rank < 2 || t->shape[0] % 8) continue;
        if (t->type >= GGML_TYPE_COUNT) fail("Reference lacks GGUF type %u", t->type);
        if (checked[t->type]) continue;
        checked[t->type] = true;
        const struct ggml_type_traits *traits = ggml_get_type_traits(t->type);
        if (!traits || (!traits->to_float && t->type != 0)) fail("Reference lacks GGUF type %u", t->type);
        size_t available = t->bytes / t->row_bytes;
        int rows = available < 128 ? (int)available : 128;
        int cols = t->shape[0], stride = t->row_bytes;
        size_t elements = (size_t)rows * cols;
        size_t input_bytes = (size_t)rows * stride, output_bytes = elements * sizeof(float);
        uint8_t *packed = allocate(input_bytes, 1);
        float *ref = allocate(elements, sizeof(float));
        float *scalar = allocate(elements, sizeof(float));
        float *grouped = allocate(elements, sizeof(float));
        for (int row = 0; row < rows; ++row) {
            size_t source = row * available / rows;
            memcpy(packed + row * stride, t->data + source * stride, stride);
            float *out = ref + row * cols;
            if (t->type == 0) memcpy(out, packed + row * stride, stride);
            else traits->to_float(packed + row * stride, out, cols);
        }
        uint8_t *dev;
        float *scalar_dev, *grouped_dev;
        HIP(hipMalloc((void **)&dev, input_bytes));
        HIP(hipMalloc((void **)&scalar_dev, output_bytes));
        HIP(hipMalloc((void **)&grouped_dev, output_bytes));
        HIP(hipMemcpy(dev, packed, input_bytes, hipMemcpyHostToDevice));
        int type = t->type;
        void *args[] = {&dev, &scalar_dev, &grouped_dev, &type, &cols, &stride};
        HIP(hipModuleLaunchKernel(fn, (cols + 1023) / 1024, rows, 1, 128, 1, 1, 0, nullptr, args, nullptr));
        HIP(hipMemcpy(scalar, scalar_dev, output_bytes, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(grouped, grouped_dev, output_bytes, hipMemcpyDeviceToHost));
        double max_error = 0;
        for (size_t k = 0; k < elements; ++k) {
            double delta = fmax(fabs(ref[k] - scalar[k]), fabs(ref[k] - grouped[k]));
            if (!isfinite(scalar[k]) || !isfinite(grouped[k]) || delta > 1e-7 + 2e-6 * fabs(ref[k]))
                fail("%s mismatch at %zu: ref %.9g scalar %.9g grouped %.9g",
                     traits->type_name, k, ref[k], scalar[k], grouped[k]);
            max_error = fmax(max_error, delta);
        }
        printf("%-8s %8zu values  max absolute error %.9g\n", traits->type_name, elements, max_error);
        if (engine_module && (type == 143 || type == 2))
            verify_projections(engine_module, dev, ref, type, rows, cols, stride);
        HIP(hipFree(dev));
        HIP(hipFree(scalar_dev));
        HIP(hipFree(grouped_dev));
        free(packed);
        free(ref);
        free(scalar);
        free(grouped);
    }
    if (engine_module) HIP(hipModuleUnload(engine_module));
    HIP(hipModuleUnload(module));
    gguf_close(&g);
}
