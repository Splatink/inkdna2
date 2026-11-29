#ifndef INK_SAMPLING_H
#define INK_SAMPLING_H

int sample_token(float *logits, int vocab, float temperature, float top_p, unsigned *rng);

#endif
