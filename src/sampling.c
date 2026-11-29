#include "sampling.h"
#include "common.h"

#include <math.h>
#include <stdlib.h>

typedef struct {
    int token;
    float weight;
} Candidate;

static double uniform(unsigned *rng) {
    unsigned x = *rng ? *rng : 1;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *rng = x;
    return x / 4294967296.0;
}

static int heavier(const void *a, const void *b) {
    const Candidate *left = a, *right = b;
    if (left->weight == right->weight)
        return left->token - right->token;
    return left->weight > right->weight ? -1 : 1;
}

int sample_token(float *logits, int vocab, float temperature, float top_p, unsigned *rng) {
    int best = 0;
    float peak = logits[0];
    for (int i = 0; i < vocab; ++i) {
        float value = logits[i];
        if (!isfinite(value))
            return -1;
        if (value > peak) {
            best = i;
            peak = value;
        }
    }
    if (temperature == 0)
        return best;
    double sum = 0;
    for (int i = 0; i < vocab; ++i)
        sum += logits[i] = expf((logits[i] - peak) / temperature);
    double point = uniform(rng);
    if (top_p < 1) {
        Candidate *candidates = allocate(vocab, sizeof *candidates);
        int count = 0;
        for (int i = 0; i < vocab; ++i)
            if (logits[i] > 0)
                candidates[count++] = (Candidate){i, logits[i]};
        qsort(candidates, count, sizeof *candidates, heavier);
        double mass = 0;
        int limit = 0;
        do {
            mass += candidates[limit++].weight;
        } while (limit < count && mass < top_p * sum);
        point *= mass;
        for (int i = 0; i < limit; ++i) {
            if ((point -= candidates[i].weight) < 0) {
                best = candidates[i].token;
                break;
            }
        }
        free(candidates);
        return best;
    }
    point *= sum;
    for (int i = 0; i < vocab; ++i)
        if ((point -= logits[i]) < 0)
            return i;
    return best;
}
