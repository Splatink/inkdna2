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

static void *upload(const void *src, size_t bytes) {
    void *p;
    HIP(hipMalloc(&p, bytes));
    HIP(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice));
    return p;
}

static double position(const float *table, int x, int y, int nx, int ny, int feature) {
    const int side = bonsai_vision_pos_side;
    const double fx = (double)x * (side - 1) / (nx - 1);
    const double fy = (double)y * (side - 1) / (ny - 1);
    int x0 = (int)fx, y0 = (int)fy;
    int x1 = x0 < side - 1 ? x0 + 1 : x0;
    int y1 = y0 < side - 1 ? y0 + 1 : y0;
    double u = fx - x0, v = fy - y0;
    return (1 - u) * (1 - v) * table[(y0 * side + x0) * bonsai_vision_width + feature]
         + u * (1 - v) * table[(y0 * side + x1) * bonsai_vision_width + feature]
         + (1 - u) * v * table[(y1 * side + x0) * bonsai_vision_width + feature]
         + u * v * table[(y1 * side + x1) * bonsai_vision_width + feature];
}

int main(int argc, char **argv) {
    if (argc != 3) fail("Usage: verify_bonsai_patch PROJECTOR CODE_OBJECT");
    enum { width = 192, height = 128, nx = width / bonsai_patch, ny = height / bonsai_patch };
    uint8_t *rgb = allocate(width * height * 3, 1);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            int i = 3 * (y * width + x);
            rgb[i] = x * 3 + y;
            rgb[i + 1] = x + y * 5;
            rgb[i + 2] = x ^ y;
        }
    Gguf g = gguf_open(argv[1]);
    BonsaiImage image = bonsai_image_prepare(&g, rgb, width, height);
    if (image.width != width || image.height != height) fail("Unexpected fixture resize");
    const Tensor *w0 = gguf_tensor(&g, "v.patch_embd.weight");
    const Tensor *w1 = gguf_tensor(&g, "v.patch_embd.weight.1");
    const Tensor *bias = gguf_tensor(&g, "v.patch_embd.bias");
    const Tensor *pos = gguf_tensor(&g, "v.position_embd.weight");

    HIP(hipInit(0));
    hipModule_t module;
    hipFunction_t kernel;
    HIP(hipModuleLoad(&module, argv[2]));
    HIP(hipModuleGetFunction(&kernel, module, "bonsai_vision_patch"));
    void *drgb = upload(image.rgb, width * height * 3 * sizeof(float));
    void *d0 = upload(w0->data, w0->bytes), *d1 = upload(w1->data, w1->bytes);
    void *db = upload(bias->data, bias->bytes), *dp = upload(pos->data, pos->bytes);
    size_t bytes = nx * ny * bonsai_vision_width * sizeof(float);
    void *dout;
    HIP(hipMalloc(&dout, bytes));
    int w = width, h = height;
    void *args[] = {&dout, &drgb, &w, &h, &d0, &d1, &db, &dp};
    HIP(hipModuleLaunchKernel(kernel, bonsai_vision_width / 4, nx * ny, 1,
                              128, 1, 1, 0, nullptr, args, nullptr));
    float *out = allocate(bytes, 1);
    HIP(hipMemcpy(out, dout, bytes, hipMemcpyDeviceToHost));

    const float *a = (const float *)w0->data, *b = (const float *)w1->data;
    const float *offset = (const float *)bias->data, *positions = (const float *)pos->data;
    double max_error = 0;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            int row = ((y / 2) * (nx / 2) + x / 2) * 4 + (y % 2) * 2 + x % 2;
            for (int f = 0; f < bonsai_vision_width; ++f) {
                double sum = 0;
                int at = f * 3 * bonsai_patch * bonsai_patch;
                for (int c = 0; c < 3; ++c)
                    for (int dy = 0; dy < bonsai_patch; ++dy)
                        for (int dx = 0; dx < bonsai_patch; ++dx, ++at) {
                            int pixel = ((y * bonsai_patch + dy) * width + x * bonsai_patch + dx) * 3 + c;
                            sum += (double)image.rgb[pixel] * ((double)a[at] + b[at]);
                        }
                double expected = sum + offset[f] + position(positions, x, y, nx, ny, f);
                double error = fabs(out[row * bonsai_vision_width + f] - expected);
                if (!isfinite(error) || error > 2e-5)
                    fail("Bonsai patch mismatch at row %d feature %d (%.9g)", row, f, error);
                max_error = fmax(max_error, error);
            }
        }
    printf("%d patch rows, maximum absolute error %.9g\n", nx * ny, max_error);
    free(out);
    HIP(hipFree(dout));
    HIP(hipFree(dp));
    HIP(hipFree(db));
    HIP(hipFree(d1));
    HIP(hipFree(d0));
    HIP(hipFree(drgb));
    HIP(hipModuleUnload(module));
    free(image.rgb);
    free(rgb);
    gguf_close(&g);
}
