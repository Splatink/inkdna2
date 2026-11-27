#include "bonsai_image.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 4) fail("Usage: vision-probe PROJECTOR WIDTH HEIGHT");
    int w = atoi(argv[2]), h = atoi(argv[3]);
    size_t samples = (size_t)w * h * 3;
    uint8_t *rgb = allocate(samples, 1);
    if (fread(rgb, 1, samples, stdin) != samples) fail("Incomplete RGB fixture");
    Gguf g = gguf_open(argv[1]);
    BonsaiImage image = bonsai_image_prepare(&g, rgb, w, h);
    GgufArray mean = gguf_array(&g, "clip.vision.image_mean", 6);
    GgufArray std = gguf_array(&g, "clip.vision.image_std", 6);
    printf("%d %d %d %d %d\n", image.width, image.height,
           image.merged_width, image.merged_height, bonsai_image_position_span(&image));
    for (int c = 0; c < 3; ++c) {
        float m = gguf_array_f32(&mean), s = gguf_array_f32(&std);
        printf("%.9g %.9g\n", m, s);
    }
    for (int row = 0; row < image.merged_height * image.merged_width; ++row) {
        BonsaiImagePosition position = bonsai_image_position(&image, 4, row);
        printf("%d %d %d %d\n", position.temporal, position.y, position.x, position.extra);
    }
    if (fwrite(image.rgb, sizeof(float), (size_t)image.width * image.height * 3, stdout) !=
        (size_t)image.width * image.height * 3) fail("Could not write normalized RGB fixture");
    gguf_close(&g);
    free(image.rgb);
    free(rgb);
}
