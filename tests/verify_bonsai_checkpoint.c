#include "common.h"
#include "kernel_types.h"

#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP(call) do { \
    hipError_t status = (call); \
    if (status != hipSuccess) fail("%s: %s", #call, hipGetErrorString(status)); \
} while (0)

static float *buffer(size_t count, float scale) {
    size_t bytes = count * sizeof(float);
    float *device;
    HIP(hipMalloc((void **)&device, bytes));
    if (scale == 0) HIP(hipMemset(device, 0, bytes));
    else {
        float *host = allocate(count, sizeof *host);
        for (size_t i = 0; i < count; ++i) host[i] = scale * sinf(i * 0.013f + 0.1f);
        HIP(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice));
        free(host);
    }
    return device;
}

static void compare(float *a, float *b, size_t count, const char *label) {
    float *x = allocate(count, sizeof *x), *y = allocate(count, sizeof *y);
    HIP(hipMemcpy(x, a, count * sizeof *x, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(y, b, count * sizeof *y, hipMemcpyDeviceToHost));
    if (memcmp(x, y, count * sizeof *x)) fail("%s mismatch at saved prefix", label);
    printf("%s: %zu byte-identical FP32 values\n", label, count);
    free(y);
    free(x);
}

int main(int argc, char **argv) {
    if (argc != 2) fail("Usage: verify_bonsai_checkpoint CODE_OBJECT");
    enum { history_size = (bonsai_conv - 1) * bonsai_qkv,
           state_size = bonsai_value_heads * bonsai_state * bonsai_state };
    HIP(hipInit(0));
    hipModule_t module;
    hipFunction_t conv, delta;
    HIP(hipModuleLoad(&module, argv[1]));
    HIP(hipModuleGetFunction(&conv, module, "bonsai_conv_step"));
    HIP(hipModuleGetFunction(&delta, module, "bonsai_delta"));

    float *x = buffer(2 * bonsai_qkv, 0.8f), *prefix_x = buffer(bonsai_qkv, 0.8f);
    float *history = buffer(history_size, 0.05f), *prefix_history = buffer(history_size, 0.05f);
    float *saved_history = buffer(history_size, 0);
    float *conv_weight = buffer(bonsai_qkv * bonsai_conv, 0.1f);
    float *z = buffer(2 * bonsai_value, 0.4f), *out = buffer(2 * bonsai_value, 0);
    float *alpha = buffer(2 * bonsai_value_heads, 0.3f), *beta = buffer(2 * bonsai_value_heads, 0.2f);
    float *a = buffer(bonsai_value_heads, -0.1f), *dt = buffer(bonsai_value_heads, 0.2f);
    float *norm = buffer(bonsai_state, 0.7f);
    float *state = buffer(state_size, 0.02f), *prefix_state = buffer(state_size, 0.02f);
    float *saved_state = buffer(state_size, 0);
    float *unused = nullptr;
    int count = 2, keep = 1, one = 1, none = 0;
    float epsilon = 1e-6f;
    void *conv_args[] = {&x, &history, &conv_weight, &count, &saved_history, &keep};
    void *prefix_conv_args[] = {&prefix_x, &prefix_history, &conv_weight, &one, &unused, &none};
    void *delta_args[] = {&out, &x, &z, &alpha, &beta, &a, &dt, &norm, &state, &epsilon, &count, &saved_state, &keep};
    void *prefix_delta_args[] = {&out, &prefix_x, &z, &alpha, &beta, &a, &dt, &norm,
                                 &prefix_state, &epsilon, &one, &unused, &none};
    HIP(hipModuleLaunchKernel(conv, bonsai_qkv / 128, 1, 1, 128, 1, 1, 0, nullptr, conv_args, nullptr));
    HIP(hipModuleLaunchKernel(conv, bonsai_qkv / 128, 1, 1, 128, 1, 1, 0, nullptr, prefix_conv_args, nullptr));
    HIP(hipModuleLaunchKernel(delta, bonsai_value_heads, 1, 1, bonsai_state, 1, 1, 0, nullptr, delta_args, nullptr));
    HIP(hipModuleLaunchKernel(delta, bonsai_value_heads, 1, 1, bonsai_state, 1, 1, 0, nullptr, prefix_delta_args, nullptr));
    compare(prefix_history, saved_history, history_size, "Convolution checkpoint");
    compare(prefix_state, saved_state, state_size, "DeltaNet checkpoint");
    float *buffers[] = {x, prefix_x, history, prefix_history, saved_history, conv_weight, z, out,
                        alpha, beta, a, dt, norm, state, prefix_state, saved_state};
    for (size_t i = 0; i < sizeof buffers / sizeof *buffers; ++i) HIP(hipFree(buffers[i]));
    HIP(hipModuleUnload(module));
}
