#include "gguf.h"

#include <ggml.h>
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

int main(int argc, char **argv) {
    if (argc != 3)
        fail("Usage: verify_quant MODEL PROBE_CODE_OBJECT");
    Gguf g = gguf_open(argv[1]);
    HIP(hipInit(0));
    hipModule_t module;
    HIP(hipModuleLoad(&module, argv[2]));
    hipFunction_t fn;
    HIP(hipModuleGetFunction(&fn, module, "quant_probe"));
    bool checked[64] = {};
    for (size_t i = 0; i < g.tensor_count; ++i) {
        const Tensor *t = &g.tensors[i];
        if (t->rank < 2 || t->shape[0] % 8 || checked[t->type])
            continue;
        checked[t->type] = true;
        const struct ggml_type_traits *traits = ggml_get_type_traits(t->type);
        if (!traits || (!traits->to_float && t->type != 0))
            fail("Reference lacks GGUF type %u", t->type);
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
                traits->to_float(packed + row * stride, out, cols);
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
                fail("%s mismatch at %zu: ref %.9g scalar %.9g grouped %.9g", traits->type_name, k,
                     ref[k], scalar[k], grouped[k]);
            max_error = fmax(max_error, delta);
        }
        printf("%-8s %8zu values  max absolute error %.9g\n", traits->type_name, elements, max_error);
        HIP(hipFree(dev));
        HIP(hipFree(scalar_dev));
        HIP(hipFree(grouped_dev));
        free(packed);
        free(ref);
        free(scalar);
        free(grouped);
    }
    HIP(hipModuleUnload(module));
    gguf_close(&g);
}
