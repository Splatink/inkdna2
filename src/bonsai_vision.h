#ifndef INK_BONSAI_VISION_H
#define INK_BONSAI_VISION_H

#include "bonsai_image.h"

// Returns a HIP device allocation of merged_width * merged_height rows of
// bonsai_width floats. The caller owns the allocation.
float *bonsai_vision_encode(const Gguf *projector, const BonsaiImage *image, const char *kernels);

void bonsai_image_release(float *device);

#endif
