#include "bonsai_image.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>

enum { merge_pixels = 32, min_pixels = 8 * merge_pixels * merge_pixels,
       max_pixels = 4096 * merge_pixels * merge_pixels, fixed_one = 1 << 22 };

static int aligned(float pixels, float (*rounder)(float)) {
    float units = rounder(pixels / merge_pixels);
    if ((double)units > INT_MAX / merge_pixels) fail("Bonsai image dimension is too large");
    return units < 1 ? merge_pixels : (int)units * merge_pixels;
}

static void image_dimensions(int width, int height, int *out_width, int *out_height) {
    *out_width = aligned(width, nearbyintf);
    *out_height = aligned(height, nearbyintf);
    const float area = (float)width * height;
    const size_t resized = (size_t)*out_width * *out_height;
    if (resized > max_pixels) {
        float scale = sqrtf(area / max_pixels);
        *out_width = aligned(width / scale, floorf);
        *out_height = aligned(height / scale, floorf);
    } else if (resized < min_pixels) {
        float scale = sqrtf(min_pixels / area);
        *out_width = aligned(width * scale, ceilf);
        *out_height = aligned(height * scale, ceilf);
    }
    if ((size_t)*out_width * *out_height > max_pixels)
        fail("Bonsai image aspect ratio exceeds the projector token limit");
}

static double cubic(double distance) {
    double x = fabs(distance);
    if (x < 1) return 1 + x * x * (1.5 * x - 2.5);
    if (x < 2) return -0.5 * (((x - 5) * x + 8) * x - 4);
    return 0;
}

static void resize_axis(const uint8_t *source, uint8_t *target, int in, int out, int lines,
                        size_t src_step, size_t dst_step, size_t src_line, size_t dst_line) {
    double scale = (double)in / out, filter_scale = fmax(1, scale);
    double support = 2 * filter_scale;
    size_t capacity = (size_t)fmin(in, 2 * ceil(support) + 1);
    double *weights = allocate(capacity, sizeof *weights);
    int32_t *fixed = allocate(capacity, sizeof *fixed);
    for (int i = 0; i < out; ++i) {
        double center = (i + 0.5) * scale;
        int first = (int)fmax(0, center - support + 0.5);
        int last = (int)fmin(in, center + support + 0.5);
        int count = last - first;
        double total = 0;
        for (int j = 0; j < count; ++j) {
            weights[j] = cubic((first + j + 0.5 - center) / filter_scale);
            total += weights[j];
        }
        for (int j = 0; j < count; ++j) fixed[j] = (int32_t)round(weights[j] / total * fixed_one);
        for (int line = 0; line < lines; ++line) {
            const uint8_t *row = source + (size_t)line * src_line + (size_t)first * src_step;
            uint8_t *pixel = target + (size_t)line * dst_line + (size_t)i * dst_step;
            for (int channel = 0; channel < 3; ++channel) {
                int64_t sum = fixed_one / 2;
                for (int j = 0; j < count; ++j) sum += row[(size_t)j * src_step + channel] * (int64_t)fixed[j];
                int64_t value = sum / fixed_one;
                pixel[channel] = value < 0 ? 0 : value > 255 ? 255 : (uint8_t)value;
            }
        }
    }
    free(fixed);
    free(weights);
}

BonsaiImage bonsai_image_prepare(const Gguf *g, const uint8_t *rgb, int width, int height) {
    if (!rgb || width < 1 || height < 1) fail("Invalid Bonsai image pixels");
    if (!text_equal(gguf_text(g, "general.architecture"), "clip") ||
        !text_equal(gguf_text(g, "clip.projector_type"), "qwen3vl_merger") ||
        gguf_u32(g, "clip.vision.patch_size") != 16 ||
        gguf_u32(g, "clip.vision.spatial_merge_size") != 2)
        fail("Expected the Bonsai Qwen vision projector");

    GgufArray means = gguf_array(g, "clip.vision.image_mean", 6);
    GgufArray deviations = gguf_array(g, "clip.vision.image_std", 6);
    if (means.count != 3 || deviations.count != 3) fail("Invalid Bonsai image normalization");
    float mean[3], std[3];
    for (int i = 0; i < 3; ++i) {
        mean[i] = gguf_array_f32(&means);
        std[i] = gguf_array_f32(&deviations);
        if (!isfinite(mean[i]) || !isfinite(std[i]) || std[i] <= 0) fail("Invalid Bonsai image normalization");
    }

    BonsaiImage image = {};
    image_dimensions(width, height, &image.width, &image.height);
    image.merged_width = image.width / merge_pixels;
    image.merged_height = image.height / merge_pixels;
    const size_t src_stride = (size_t)width * 3, dst_stride = (size_t)image.width * 3;
    uint8_t *horizontal = nullptr, *vertical = nullptr;
    if (image.width != width) {
        horizontal = allocate(height, dst_stride);
        resize_axis(rgb, horizontal, width, image.width, height, 3, 3, src_stride, dst_stride);
        rgb = horizontal;
    }
    if (image.height != height) {
        vertical = allocate(image.height, dst_stride);
        resize_axis(rgb, vertical, height, image.height, image.width, dst_stride, dst_stride, 3, 3);
        rgb = vertical;
    }
    size_t samples = dst_stride * image.height;
    image.rgb = allocate(samples, sizeof(float));
    for (size_t i = 0; i < samples; ++i) image.rgb[i] = (rgb[i] / 255.f - mean[i % 3]) / std[i % 3];
    free(vertical);
    free(horizontal);
    return image;
}

BonsaiImagePosition bonsai_image_position(const BonsaiImage *image, int base, int index) {
    if (index < 0 || index >= image->merged_width * image->merged_height)
        fail("Invalid Bonsai visual token index");
    return (BonsaiImagePosition){base, base + index / image->merged_width, base + index % image->merged_width, 0};
}

int bonsai_image_position_span(const BonsaiImage *image) {
    return image->merged_width > image->merged_height ? image->merged_width : image->merged_height;
}
