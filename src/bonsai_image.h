#ifndef INK_BONSAI_IMAGE_H
#define INK_BONSAI_IMAGE_H

#include "gguf.h"

typedef struct {
    float *rgb;
    int width, height;
    int merged_width, merged_height;
} BonsaiImage;

typedef struct { int temporal, y, x, extra; } BonsaiImagePosition;

// Input and output pixels are interleaved RGB in scanline order.
BonsaiImage bonsai_image_prepare(const Gguf *projector, const uint8_t *rgb, int width, int height);
BonsaiImage bonsai_image_read_png(const Gguf *projector, const char *path);
BonsaiImagePosition bonsai_image_position(const BonsaiImage *image, int base, int index);
int bonsai_image_position_span(const BonsaiImage *image);

#endif
