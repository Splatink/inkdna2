#include "verify.h"

#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP(call) \
    do { \
        hipError_t status = (call); \
        if (status != hipSuccess) \
            fail("%s: %s", #call, hipGetErrorString(status)); \
    } while (0)

static void *open_reference(void) {
    const char *root = getenv("INK_REF");
    char *path;
    if (root && *root) {
        if (asprintf(&path, "%s/build/bin/libggml-base.so", root) < 0)
            fail("Cannot build reference library path");
    } else {
        const char *home = getenv("HOME");
        if (!home || !*home ||
            asprintf(&path, "%s/Projects/inkdna/engine/build/bin/libggml-base.so", home) < 0)
            fail("Set INK_REF to the built original InkDNA engine directory");
    }
    void *reference = dlopen(path, RTLD_LOCAL | RTLD_NOW);
    if (!reference)
        fail("Cannot load original InkDNA reference. Set INK_REF to its built engine directory. %s",
             dlerror());
    free(path);
    return reference;
}

void verify_quant(const Gguf *model, const char *kernels) {
    static const char *const names[] = {
        [0] = "f32",        [8] = "q8_0",    [12] = "q4_K",   [13] = "q5_K",
        [14] = "q6_K",     [16] = "iq2_xxs", [17] = "iq2_xs", [18] = "iq3_xxs",
        [19] = "iq1_s",    [20] = "iq4_nl", [21] = "iq3_s",  [22] = "iq2_s",
        [23] = "iq4_xs",   [30] = "bf16",   [42] = "q2_0",
    };
    typedef void (*DecodeRow)(const void *, float *, int64_t);
    void *reference = open_reference();
    HIP(hipInit(0));
    hipModule_t module;
    extern const unsigned char ink_kernels[];
    if (kernels && *kernels)
        HIP(hipModuleLoad(&module, kernels));
    else
        HIP(hipModuleLoadData(&module, ink_kernels));
    hipFunction_t fn;
    HIP(hipModuleGetFunction(&fn, module, "quant_probe"));
    bool checked[64] = {};
    for (size_t i = 0; i < model->tensor_count; ++i) {
        const Tensor *t = &model->tensors[i];
        if (t->rank < 2 || t->shape[0] % 8 || checked[t->type])
            continue;
        checked[t->type] = true;
        const char *name = t->type < sizeof names / sizeof *names ? names[t->type] : nullptr;
        if (!name)
            fail("Reference lacks GGUF type %u", t->type);
        DecodeRow decode_row = nullptr;
        if (t->type != 0) {
            char symbol[64];
            if (t->type == 30)
                snprintf(symbol, sizeof symbol, "ggml_bf16_to_fp32_row");
            else
                snprintf(symbol, sizeof symbol, "dequantize_row_%s", name);
            decode_row = (DecodeRow)dlsym(reference, symbol);
            if (!decode_row)
                fail("Reference lacks %s", symbol);
        }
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
            if (t->type == 0)
                memcpy(out, packed + row * stride, stride);
            else
                decode_row(packed + row * stride, out, cols);
        }
        uint8_t *dev;
        float *scalar_dev, *grouped_dev;
        HIP(hipMalloc((void **)&dev, input_bytes));
        HIP(hipMalloc((void **)&scalar_dev, output_bytes));
        HIP(hipMalloc((void **)&grouped_dev, output_bytes));
        HIP(hipMemcpy(dev, packed, input_bytes, hipMemcpyHostToDevice));
        int type = t->type;
        void *args[] = {&dev, &scalar_dev, &grouped_dev, &type, &cols, &stride};
        HIP(hipModuleLaunchKernel(fn, (cols + 1023) / 1024, rows, 1, 128, 1, 1, 0, nullptr, args,
                                  nullptr));
        HIP(hipMemcpy(scalar, scalar_dev, output_bytes, hipMemcpyDeviceToHost));
        HIP(hipMemcpy(grouped, grouped_dev, output_bytes, hipMemcpyDeviceToHost));
        double max_error = 0;
        for (size_t k = 0; k < elements; ++k) {
            double delta = fmax(fabs(ref[k] - scalar[k]), fabs(ref[k] - grouped[k]));
            if (!isfinite(scalar[k]) || !isfinite(grouped[k]) || delta > 1e-7 + 2e-6 * fabs(ref[k]))
                fail("%s mismatch at %zu: ref %.9g scalar %.9g grouped %.9g", name, k,
                     ref[k], scalar[k], grouped[k]);
            max_error = fmax(max_error, delta);
        }
        printf("%-8s %8zu values  max absolute error %.9g\n", name, elements, max_error);
        HIP(hipFree(dev));
        HIP(hipFree(scalar_dev));
        HIP(hipFree(grouped_dev));
        free(packed);
        free(ref);
        free(scalar);
        free(grouped);
    }
    HIP(hipModuleUnload(module));
    dlclose(reference);
}
