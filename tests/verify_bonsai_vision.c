#include "bonsai_vision.h"
#include "kernel_types.h"
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3) fail("Usage: vision PROJECTOR KERNELS");
    enum { w = 192, h = 128 };
    uint8_t *pixels = allocate(w * h * 3, 1);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = 3 * (y * w + x);
            pixels[i] = x * 3 + y;
            pixels[i + 1] = x + y * 5;
            pixels[i + 2] = x ^ y;
        }
    Gguf g = gguf_open(argv[1]);
    BonsaiImage image = bonsai_image_prepare(&g, pixels, w, h);
    float *device = bonsai_vision_encode(&g, &image, argv[2]);
    int32_t header[] = {image.merged_width * image.merged_height, bonsai_width};
    size_t values = (size_t)header[0] * header[1];
    float *out = allocate(values, sizeof *out);
    if (hipMemcpy(out, device, values * sizeof *out, hipMemcpyDeviceToHost) != hipSuccess)
        fail("Could not read vision embeddings");
    if (fwrite(header, sizeof header, 1, stdout) != 1 || fwrite(out, sizeof *out, values, stdout) != values)
        fail("Could not write vision embeddings");
    if (hipFree(device) != hipSuccess) fail("Could not free vision embeddings");
    free(out);
    free(image.rgb);
    free(pixels);
    gguf_close(&g);
}
