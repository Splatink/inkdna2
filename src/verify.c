#include "verify.h"
#include "engine.h"
#include "tokenizer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { context = 4096, batch = 32, generation = 8, visits = 48 };

static const char prompt[] = "The quick brown fox jumps over the lazy dog. Καλημέρα — café 日本語 🚀";
static const int expected_ids[] = {
    371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13,
    163631, 71848, 70700, 69246, 150220, 162389, 220, 90626, 22912, 220, 108185,
};

static int greedy(const float *logits, int vocab) {
    int best = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!isfinite(logits[i]))
            fail("Nonfinite logit at token %d", i);
        if (logits[i] > logits[best])
            best = i;
    }
    return best;
}

static void prefill(Engine *engine, const Tokens *tokens, int step, float *logits) {
    for (int i = 0; i < (int)tokens->count;) {
        int remaining = (int)tokens->count - i;
        int count = step < remaining ? step : remaining;
        engine_submit(engine, tokens->data + i, count, count == remaining ? logits : nullptr);
        i += count;
    }
}

static void probe(const Gguf *model, const char *kernels, const Tokens *tokens, int step,
                  bool q8, bool adaptive, const char *record, float *prompt_logits, int *ids) {
    Engine *engine = engine_open(model, (EngineOptions){.kernels = kernels, .context = context,
                                 .batch = step, .adaptive_kv = adaptive, .q8_kv = q8,
                                 .record_experts = record});
    int vocab = engine_vocab(engine);
    prefill(engine, tokens, step, prompt_logits);
    if (ids) {
        float *logits = allocate(vocab, sizeof *logits);
        memcpy(logits, prompt_logits, vocab * sizeof *logits);
        engine_prepare_decode(engine, generation);
        for (int i = 0; i < generation; ++i) {
            ids[i] = greedy(logits, vocab);
            if (i + 1 < generation)
                engine_submit(engine, &ids[i], 1, logits);
        }
        if (!adaptive && !record) {
            engine_reset(engine);
            prefill(engine, tokens, step, logits);
            if (memcmp(logits, prompt_logits, vocab * sizeof *logits))
                fail("Reused engine changed prompt logits after reset");
        }
        free(logits);
    }
    engine_close(engine);
}

#ifdef INK_ROCBLAS
static void check_tuned_reset(const Gguf *model, const char *kernels, const Tokens *pattern) {
    enum { wide_batch = 1024 };
    Tokens tokens = {};
    for (size_t i = 0; i < 2 * wide_batch; ++i)
        tokens_push(&tokens, pattern->data[i % pattern->count]);

    Engine *engine = engine_open(model, (EngineOptions){.kernels = kernels, .context = context,
                                 .batch = wide_batch, .q8_kv = true, .tuned_serve = true});
    int vocab = engine_vocab(engine);
    float *logits = allocate(vocab, sizeof *logits);
    float *reference = allocate(vocab, sizeof *reference);
    size_t bytes = (size_t)vocab * sizeof *logits;
    int ids[generation];
    for (int trial = 0; trial < 3; ++trial) {
        engine_reset(engine);
        prefill(engine, &tokens, wide_batch, logits);
        if (!trial)
            memcpy(reference, logits, bytes);
        else if (memcmp(reference, logits, bytes))
            fail("Repeated tuned prefill changed prompt logits");
        for (int i = 0; i < generation; ++i) {
            int id = greedy(logits, vocab);
            if (!trial)
                ids[i] = id;
            else if (ids[i] != id)
                fail("Repeated tuned generation changed greedy token %d", i);
            if (i + 1 < generation)
                engine_submit(engine, &id, 1, logits);
        }
    }
    free(reference);
    free(logits);
    free(tokens.data);
    engine_close(engine);
    puts("Repeated tuned Q8_0 inference matched prompt logits and greedy tokens.");
}
#endif

static void check_experts(const char *path, size_t steps) {
    FILE *file = fopen(path, "r");
    if (!file)
        fail("Cannot read recorded expert counts");
    unsigned counts[visits] = {};
    unsigned visit, expert, count;
    int fields;
    while ((fields = fscanf(file, "%u %u %u", &visit, &expert, &count)) == 3) {
        if (visit >= visits)
            fail("Unexpected expert visit %u", visit);
        counts[visit] += count;
    }
    if (fields != EOF || ferror(file) || fclose(file))
        fail("Cannot parse recorded expert counts");
    for (int i = 0; i < visits; ++i)
        if (counts[i] != steps * 8)
            fail("Visit %d recorded %u expert selections, expected %zu", i, counts[i], steps * 8);
}

static void check_completion(Tokenizer *tokenizer, const int ids[generation]) {
    const char *expected = "\n\nThe quick brown fox jumps";
    for (int i = 0; i < generation; ++i) {
        Text piece = tokenizer_piece(tokenizer, ids[i], true);
        if (tokenizer_stop(tokenizer, ids[i]) || piece.size > strlen(expected) ||
            memcmp(expected, piece.data, piece.size))
            fail("Greedy completion diverged from original InkDNA at token %d", i);
        expected += piece.size;
    }
    if (*expected)
        fail("Greedy completion is shorter than the reference");
}

void verify_inference(const Gguf *model, const char *kernels) {
    Tokenizer *tokenizer = tokenizer_open(model);
    Tokens tokens = {};
    tokenizer_encode(tokenizer, (Text){prompt, sizeof prompt - 1}, &tokens);
    if (tokens.count != sizeof expected_ids / sizeof *expected_ids ||
        memcmp(tokens.data, expected_ids, sizeof expected_ids))
        fail("Tokenizer IDs diverged from the DASLab regression fixture");

    unsigned vocab = gguf_u32(model, "inkling2_loop.vocab_size_unpadded");
    if (vocab != 200058)
        fail("Unexpected DASLab regression vocabulary size %u", vocab);
    size_t bytes = vocab * sizeof(float);
    float *single = allocate(vocab, sizeof *single);
    float *batched = allocate(vocab, sizeof *batched);
    float *other = allocate(vocab, sizeof *other);
    int ids[generation], check_ids[generation];

    if (setenv("INK_GRAPH", "1", 1))
        fail("Cannot configure graph regression");
    probe(model, kernels, &tokens, 1, false, false, nullptr, single, nullptr);
    probe(model, kernels, &tokens, batch, false, false, nullptr, batched, ids);
    if (setenv("INK_GRAPH", "0", 1))
        fail("Cannot configure direct regression");
    probe(model, kernels, &tokens, 1, false, false, nullptr, other, nullptr);
    if (memcmp(single, other, bytes))
        fail("Graph and direct logits differ");
    if (setenv("INK_GRAPH", "1", 1))
        fail("Cannot restore graph regression");

    double max_diff = 0;
    if (greedy(single, vocab) != 68014 || greedy(batched, vocab) != 68014)
        fail("Unexpected first greedy token");
    for (unsigned i = 0; i < vocab; ++i)
        max_diff = fmax(max_diff, fabs(single[i] - batched[i]));
    if (max_diff >= 0.001)
        fail("Batch logits diverged by %.9g", max_diff);
    printf("Tokenizer, graph replay and batch consistency passed. Maximum logit difference %.9g\n",
           max_diff);
    check_completion(tokenizer, ids);
    puts("Greedy completion matched original InkDNA on DASLab IQ3_S.");
    puts("Reused engine matched fresh prompt logits after resetting the sequence.");
#ifdef INK_ROCBLAS
    check_tuned_reset(model, kernels, &tokens);
#endif

    char record[] = "/tmp/inkdna-experts.XXXXXX";
    int fd = mkstemp(record);
    if (fd < 0 || close(fd))
        fail("Cannot create expert regression record");
    if (setenv("INK_KV_DEVICE_TOKENS", "8", 1))
        fail("Cannot configure adaptive KV regression");
    probe(model, kernels, &tokens, batch, false, true, record, other, check_ids);
    check_experts(record, tokens.count + generation - 1);
    unlink(record);
    if (memcmp(ids, check_ids, sizeof ids))
        fail("Adaptive FP32 KV migration changed greedy tokens");
    if (setenv("INK_KV_DEVICE_TOKENS", "0", 1))
        fail("Cannot configure mapped KV regression");
    probe(model, kernels, &tokens, batch, false, true, nullptr, other, check_ids);
    if (memcmp(ids, check_ids, sizeof ids))
        fail("Fully mapped FP32 KV migration changed greedy tokens");
    puts("Adaptive KV migration preserved generated tokens and all expert visits.");

    if (setenv("INK_KV_DEVICE_TOKENS", "8", 1))
        fail("Cannot configure staged Q8_0 regression");
    probe(model, kernels, &tokens, batch, true, true, nullptr, batched, ids);
    if (setenv("INK_KV_DEVICE_TOKENS", "4096", 1))
        fail("Cannot configure resident Q8_0 regression");
    probe(model, kernels, &tokens, batch, true, true, nullptr, other, check_ids);
    if (memcmp(batched, other, bytes) || memcmp(ids, check_ids, sizeof ids))
        fail("Q8_0 staging or adaptive migration changed logits or greedy tokens");
    puts("Q8_0 staging and adaptive migration preserved logits and generated tokens.");

    free(other);
    free(batched);
    free(single);
    free(tokens.data);
    tokenizer_close(tokenizer);
}
