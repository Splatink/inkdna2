#include "engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 5) fail("Usage: inkdna2 MODEL [CONTEXT [BATCH [TOKENS]]]");
    int context = argc > 2 ? atoi(argv[2]) : 65536;
    int batch = argc > 3 ? atoi(argv[3]) : 16;
    int count = argc > 4 ? atoi(argv[4]) : 1;
    if (count < 1 || count > context) fail("Invalid test token count");
    Gguf g = gguf_open(argv[1]);
    Engine *e = engine_open(&g, "build/kernels.co", context, batch);
    int *tokens = allocate(count, sizeof *tokens);
    for (int i = 0; i < count; ++i) tokens[i] = 100;
    int vocab = engine_vocab(e);
    float *logits = allocate(vocab, sizeof *logits);
    double start = seconds();
    for (int i = 0; i < count;) {
        int n = count - i < batch ? count - i : batch;
        engine_submit(e, tokens + i, n, i + n == count ? logits : nullptr);
        i += n;
    }
    double elapsed = seconds() - start;
    int best = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!isfinite(logits[i])) fail("Nonfinite inference output at %d", i);
        if (logits[i] > logits[best]) best = i;
    }
    printf("Context %d batch %d tokens %d in %.3fs (%.2f tok/s), greedy %d logit %.5f\n",
           context, batch, count, elapsed, count / elapsed, best, logits[best]);
    engine_close(e);
    gguf_close(&g);
    free(logits);
    free(tokens);
}
