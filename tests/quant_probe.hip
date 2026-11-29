#include <hip/hip_runtime.h>
#include "../src/quant_device.h"

extern "C" __global__ void quant_probe(const uint8_t *data, float *out, float *grouped, int type,
                                       int columns, int stride) {
    int row = blockIdx.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= columns)
        return;
    const uint8_t *packed = data + row * stride;
    float decoded[8];
    decode_octet(type, packed, col, decoded);
    for (int j = 0; j < 8; ++j) {
        out[row * columns + col + j] = decode(type, packed, col + j);
        grouped[row * columns + col + j] = decoded[j];
    }
}
