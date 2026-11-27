#include "bonsai.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

int main(int argc, char **argv) {
    if (argc != 3) fail("Usage: verify_bonsai_mtp MODEL CODE_OBJECT");
    Gguf model = gguf_open(argv[1]);
    float host_embedding[bonsai_width], host_hidden[bonsai_width];
    float pristine[bonsai_width], replay[bonsai_width], rejected[bonsai_width];
    for (int i = 0; i < bonsai_width; ++i) {
        host_embedding[i] = sinf(i * 0.017f);
        host_hidden[i] = cosf(i * 0.013f);
    }
    float *embedding, *hidden;
    HIP(hipMalloc((void **)&embedding, sizeof host_embedding));
    HIP(hipMalloc((void **)&hidden, sizeof host_hidden));
    HIP(hipMemcpy(embedding, host_embedding, sizeof host_embedding, hipMemcpyHostToDevice));
    HIP(hipMemcpy(hidden, host_hidden, sizeof host_hidden, hipMemcpyHostToDevice));

    for (int q4 = 0; q4 < 2; ++q4) {
        BonsaiMtp *draft = bonsai_mtp_open(&model, argv[2], 4, q4 != 0);
        const float *first = bonsai_mtp_step(draft, embedding, hidden, 0);
        const float *second = bonsai_mtp_step(draft, embedding, first, 1);
        HIP(hipMemcpy(pristine, second, sizeof pristine, hipMemcpyDeviceToHost));
        for (int i = 0; i < bonsai_width; ++i)
            if (!isfinite(pristine[i])) fail("Non-finite draft feature");
        const float *third = bonsai_mtp_step(draft, embedding, second, 2);
        HIP(hipMemcpy(rejected, third, sizeof rejected, hipMemcpyDeviceToHost));
        if (!memcmp(pristine, rejected, sizeof pristine)) fail("Draft state did not advance");

        bonsai_mtp_rewind(draft, 0);
        first = bonsai_mtp_step(draft, embedding, hidden, 0);
        second = bonsai_mtp_step(draft, embedding, first, 1);
        HIP(hipMemcpy(replay, second, sizeof replay, hipMemcpyDeviceToHost));
        if (memcmp(pristine, replay, sizeof pristine)) fail("Draft replay differs after rewinding");

        // The first speculative input can be retained from the real trunk instead of the draft output.
        bonsai_mtp_rewind(draft, 0);
        bonsai_mtp_step(draft, embedding, hidden, 0);
        second = bonsai_mtp_step(draft, embedding, hidden, 1);
        HIP(hipMemcpy(pristine, second, sizeof pristine, hipMemcpyDeviceToHost));
        bonsai_mtp_rewind(draft, 0);
        bonsai_mtp_append(draft, embedding, hidden, 0);
        second = bonsai_mtp_step(draft, embedding, hidden, 1);
        HIP(hipMemcpy(replay, second, sizeof replay, hipMemcpyDeviceToHost));
        if (memcmp(pristine, replay, sizeof pristine)) fail("KV-only catch-up differs from a full draft step");
        printf("%s draft KV replay reproduced %d normalized features exactly\n", q4 ? "Q4_0" : "FP16", bonsai_width);
        bonsai_mtp_close(draft);
    }
    HIP(hipFree(hidden));
    HIP(hipFree(embedding));
    gguf_close(&model);
}
