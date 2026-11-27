#include "bonsai_image.h"
#include "kernel_types.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

int main(int argc, char **argv) {
    if (argc != 2) fail("Usage: verify_bonsai_image_rope CODE_OBJECT");
    enum { rows = 4, heads = 2, values = rows * heads * bonsai_head };
    BonsaiImage image = {.merged_width = 6, .merged_height = 4};
    int base = 5, image_at = 4;
    float frequency = 10000000.f;
    float input[values], output[values];
    for (int i = 0; i < values; ++i) input[i] = sinf(i * 0.12f);
    HIP(hipInit(0));
    hipModule_t module;
    hipFunction_t kernel;
    HIP(hipModuleLoad(&module, argv[1]));
    HIP(hipModuleGetFunction(&kernel, module, "bonsai_rope_image"));
    float *device;
    HIP(hipMalloc((void **)&device, sizeof input));
    HIP(hipMemcpy(device, input, sizeof input, hipMemcpyHostToDevice));
    void *args[] = {&device, &base, &frequency, &image.merged_width, &image_at};
    HIP(hipModuleLaunchKernel(kernel, heads, rows, 1, bonsai_rope / 2, 1, 1, 0, nullptr, args, nullptr));
    HIP(hipMemcpy(output, device, sizeof output, hipMemcpyDeviceToHost));

    double max_error = 0;
    for (int row = 0; row < rows; ++row) {
        BonsaiImagePosition p = bonsai_image_position(&image, base, image_at + row);
        const int coordinates[] = {p.temporal, p.y, p.x};
        for (int head = 0; head < heads; ++head) {
            int offset = (row * heads + head) * bonsai_head;
            for (int i = 0; i < bonsai_rope / 2; ++i) {
                const double angle = coordinates[i % 3] * pow(frequency, -2.0 * i / bonsai_rope);
                int a = offset + i, b = a + bonsai_rope / 2;
                const double x = input[a] * cos(angle) - input[b] * sin(angle);
                const double y = input[a] * sin(angle) + input[b] * cos(angle);
                if (!isfinite(output[a]) || !isfinite(output[b])) fail("Non-finite rotated feature");
                max_error = fmax(max_error, fmax(fabs(x - output[a]), fabs(y - output[b])));
            }
            for (int i = bonsai_rope; i < bonsai_head; ++i)
                if (input[offset + i] != output[offset + i]) fail("Unrotated feature changed");
        }
    }
    if (max_error > 2e-6) fail("Image RoPE mismatch: %.9g", max_error);
    printf("Image RoPE matches the FP64 reference, maximum error %.9g\n", max_error);
    HIP(hipFree(device));
    HIP(hipModuleUnload(module));
}
