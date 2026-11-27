#include "bonsai_image.h"

#include <limits.h>
#include <png.h>
#include <stdlib.h>

BonsaiImage bonsai_image_read_png(const Gguf *projector, const char *path) {
    png_image png = {.version = PNG_IMAGE_VERSION};
    if (!png_image_begin_read_from_file(&png, path)) fail("Cannot open PNG %s: %s", path, png.message);
    if (png.width > INT_MAX || png.height > INT_MAX) fail("PNG dimensions exceed supported range");
    png.format = PNG_FORMAT_RGB;
    uint8_t *pixels = allocate((size_t)png.width * png.height, 3);
    const png_color background = {0, 0, 0};
    if (!png_image_finish_read(&png, &background, pixels, 0, nullptr))
        fail("Cannot read PNG %s: %s", path, png.message);
    BonsaiImage image = bonsai_image_prepare(projector, pixels, png.width, png.height);
    png_image_free(&png);
    free(pixels);
    return image;
}
