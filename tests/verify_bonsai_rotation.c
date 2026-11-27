#include "gguf.h"
#include "kernel_types.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdbit.h>
#include <stdio.h>
#include <stdlib.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

static void verify(hipFunction_t kernel, float *signs, int columns, bool inverse,
                   int head_width, int key_heads, int repeats) {
    enum { rows = 2 };
    size_t count = (size_t)columns * rows, bytes = count * sizeof(float);
    float *in = allocate(count, sizeof(float));
    float *out = allocate(count, sizeof(float));
    float *ordered = allocate(columns, sizeof(float));
    for (size_t i = 0; i < count; ++i)
        in[i] = sinf((float)i * 0.131f) + cosf((float)i * 0.047f);

    float *dev_in, *dev_out, *dev_signs;
    HIP(hipMalloc((void **)&dev_in, bytes));
    HIP(hipMalloc((void **)&dev_out, bytes));
    HIP(hipMalloc((void **)&dev_signs, columns * sizeof(float)));
    HIP(hipMemcpy(dev_in, in, bytes, hipMemcpyHostToDevice));
    HIP(hipMemcpy(dev_signs, signs, columns * sizeof(float), hipMemcpyHostToDevice));
    void *args[] = {&dev_out, &dev_in, &dev_signs, &columns, &inverse,
                    &head_width, &key_heads, &repeats};
    HIP(hipModuleLaunchKernel(kernel, columns / bonsai_rotation_size, rows, 1,
                              bonsai_rotation_threads, 1, 1, 0, nullptr, args, nullptr));
    HIP(hipMemcpy(out, dev_out, bytes, hipMemcpyDeviceToHost));

    double max_error = 0;
    for (int row = 0; row < rows; ++row) {
        const float *source = in + (size_t)row * columns;
        int at = 0;
        for (int key = 0; key < key_heads; ++key)
            for (int repeat = 0; repeat < repeats; ++repeat)
                for (int feature = 0; feature < head_width; ++feature)
                    ordered[at++] = source[(repeat * key_heads + key) * head_width + feature];

        for (int col = 0; col < columns; ++col) {
            int block = col / bonsai_rotation_size * bonsai_rotation_size;
            unsigned basis = col % bonsai_rotation_size;
            double sum = 0;
            for (unsigned i = 0; i < bonsai_rotation_size; ++i) {
                float value = ordered[block + i] * (inverse ? 1 : signs[block + i]);
                sum += stdc_count_ones(i & basis) % 2 ? -value : value;
            }
            double expected = sum / 32 * (inverse ? signs[col] : 1);
            float actual = out[(size_t)row * columns + col];
            double error = fabs(expected - actual);
            if (!isfinite(actual) || error > 5e-6)
                fail("Hadamard mismatch at row %d column %d: expected %.9g, got %.9g",
                     row, col, expected, actual);
            max_error = fmax(max_error, error);
        }
    }
    printf("%d features, %s, %d value repeats: max absolute error %.9g\n",
           columns, inverse ? "inverse" : "forward", repeats, max_error);
    HIP(hipFree(dev_signs));
    HIP(hipFree(dev_out));
    HIP(hipFree(dev_in));
    free(ordered);
    free(out);
    free(in);
}

int main(int argc, char **argv) {
    if (argc != 3) fail("Usage: verify_bonsai_rotation MODEL CODE_OBJECT");
    Gguf g = gguf_open(argv[1]);
    if (gguf_u32(&g, "prism.hadamard.block_size") != bonsai_rotation_size ||
        !text_equal(gguf_text(&g, "prism.hadamard.transform"), "normalized-sylvester-walsh-hadamard") ||
        !text_equal(gguf_text(&g, "prism.hadamard.sign_mode"), "explicit") ||
        !gguf_bool(&g, "prism.hadamard.gdn_v_grouped"))
        fail("Expected the Bonsai 2.5 Hadamard layout");

    HIP(hipInit(0));
    hipModule_t module;
    hipFunction_t kernel;
    HIP(hipModuleLoad(&module, argv[2]));
    HIP(hipModuleGetFunction(&kernel, module, "bonsai_rotate"));

    GgufArray widths = gguf_array(&g, "prism.hadamard.sign_widths", 5);
    GgufArray values = gguf_array(&g, "prism.hadamard.sign_values", 5);
    int inner = gguf_u32(&g, "qwen35.ssm.inner_size");
    int key_heads = gguf_u32(&g, "qwen35.ssm.group_count");
    int value_heads = gguf_u32(&g, "qwen35.ssm.time_step_rank");
    if (key_heads <= 0 || value_heads <= 0 || inner <= 0 ||
        value_heads % key_heads || inner % value_heads)
        fail("Invalid Gated DeltaNet head dimensions");
    size_t embedding_width = gguf_tensor(&g, "token_embd.weight")->shape[0];
    while (widths.count) {
        uint32_t columns = gguf_array_u32(&widths);
        if (!columns || columns % bonsai_rotation_size || columns > values.count)
            fail("Invalid Hadamard sign width");
        float *signs = allocate(columns, sizeof(float));
        for (uint32_t i = 0; i < columns; ++i) {
            uint32_t sign = gguf_array_u32(&values);
            if (sign != 1 && sign != UINT32_MAX) fail("Invalid Hadamard sign");
            signs[i] = sign == 1 ? 1 : -1;
        }
        verify(kernel, signs, columns, false, columns, 1, 1);
        if (columns == embedding_width) verify(kernel, signs, columns, true, columns, 1, 1);
        if (columns == (uint32_t)inner)
            verify(kernel, signs, columns, false, inner / value_heads, key_heads, value_heads / key_heads);
        free(signs);
    }
    if (values.count) fail("Unused Hadamard signs");
    HIP(hipModuleUnload(module));
    gguf_close(&g);
}
