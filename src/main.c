#include "engine.h"
#include "model.h"
#include "tokenizer.h"
#include "tui.h"
#include "verify.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const char *model, *kernels, *file, *prompt, *effort, *dump, *profile, *record_experts;
    const char *prompt_ids, *decode_ids;
    const char *test;
    int context, batch, generate, bench_prompt, report, decode_report;
    unsigned seed;
    float temperature;
    bool explicit_prompt_count, explicit_decode_count;
    bool raw, benchmark, tokenize, special, gpu_kv, adaptive_kv, blas_prefill, q8_kv;
} Options;

static void usage(FILE *out) {
    fputs(
        "InkDNA2 · Inkling 2 Mini on Radeon RX 6750 XT\n"
        "Usage: inkdna [serve] [64k|64k-low-scratch|64k-long|64k-fast] [options]\n"
        "       inkdna bench --prompt-tokens COUNT [options]\n"
        "       inkdna tokenize --raw -p TEXT\n"
        "       inkdna test [inference|quant] [--model PATH]\n\n"
        "  serve                  Open the terminal UI when stdin and stdout are terminals\n"
        "  -p, --prompt TEXT       Text prompt\n"
        "  -f, --file PATH        Read prompt from file (use - for stdin)\n"
        "  -n, --generate N       Maximum generated tokens (default 256, bench 128)\n"
        "  --raw                  Base completion without the chat template\n"
        "  --effort LEVEL         none, minimal, low, medium, high, xhigh, or max (default high)\n"
        "  --temperature N        Sampling temperature (default 1, bench 0)\n"
        "  --seed N               Set the sampling seed\n"
        "  --model PATH           Override the DASLab IQ3_S model path\n"
        "  --context N            Override preset context length\n"
        "  --batch N              Override prompt microbatch (1–4096)\n"
        "  --blas-prefill         Use optional FP32 rocBLAS for prefill\n"
        "  --q8-kv                Store global attention KV in Q8_0\n"
        "  --gpu-kv               Keep KV in VRAM and spill expert weights if needed\n"
        "  --adaptive-kv          Rebalance exact KV and expert weights before long decode\n"
        "  --expert-profile PATH  Use routing frequencies for expert residency with --gpu-kv\n"
        "  --record-experts PATH   Save the routing frequencies from this run\n"
        "  --show-special         Print control tokens along with generated text\n"
        "  --report-every N       Prefill benchmark window (default 1024)\n"
        "  --decode-report-every N  Decode benchmark window (default 32)\n"
        "  --prompt-ids PATH      Benchmark exact prompt IDs (comma or whitespace separated)\n"
        "  --decode-ids PATH      Benchmark forced decode IDs in the same format\n"
        "  --prompt-tokens N      Benchmark prompt size (repeat or truncate input)\n"
        "  --dump-logits PATH     Save last prompt logits as little-endian FP32\n",
        out);
}

static int number(const char *text, int min, int max) {
    errno = 0;
    char *end;
    long value = strtol(text, &end, 10);
    if (errno || *end || end == text || value < min || value > max)
        fail("Invalid numeric argument %s", text);
    return value;
}

static float real_number(const char *text) {
    errno = 0;
    char *end;
    float value = strtof(text, &end);
    if (errno || *end || end == text || !isfinite(value) || value < 0)
        fail("Invalid temperature %s", text);
    return value;
}

static const char *argument(int argc, char **argv, int *i) {
    if (*i + 1 >= argc)
        fail("Missing value for %s", argv[*i]);
    return argv[++*i];
}

static const char *effort_value(const char *name) {
    static const char *names[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    static const char *values[] = {"0", "0.1", "0.2", "0.7", "0.9", "0.99", "0.99"};
    for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
        if (!strcmp(name, names[i]))
            return values[i];
    fail("Unknown effort level %s", name);
}

static Options options(int argc, char **argv) {
    Options opt = {
        .model = getenv("INK_MODEL"),
        .kernels = getenv("INK_KERNELS"),
        .effort = "0.9",
        .context = 65536,
        .batch = 1024,
        .generate = 256,
        .report = 1024,
        .decode_report = 32,
        .temperature = 1.f,
        .seed = (unsigned)time(nullptr)
    };
    int i = 1;
    if (i < argc && !strcmp(argv[i], "serve"))
        ++i;
    if (i < argc && !strcmp(argv[i], "64k")) {
        ++i;
    } else if (i < argc && !strcmp(argv[i], "64k-low-scratch")) {
        opt.batch = 128;
        ++i;
    } else if (i < argc && !strcmp(argv[i], "64k-long")) {
        opt.adaptive_kv = true;
        ++i;
    } else if (i < argc && !strcmp(argv[i], "64k-fast")) {
        opt.adaptive_kv = true;
        opt.blas_prefill = true;
        opt.batch = 4096;
        ++i;
    } else if (i == 1 && i < argc && !strcmp(argv[i], "bench")) {
        opt.benchmark = true;
        opt.raw = true;
        opt.generate = 128;
        opt.temperature = 0;
        opt.bench_prompt = 2048;
        ++i;
    } else if (i == 1 && i < argc && !strcmp(argv[i], "tokenize")) {
        opt.tokenize = true;
        ++i;
    } else if (i == 1 && i < argc && !strcmp(argv[i], "test")) {
        opt.test = "inference";
        ++i;
        if (i < argc && (!strcmp(argv[i], "inference") || !strcmp(argv[i], "quant")))
            opt.test = argv[i++];
    }

    for (; i < argc; ++i) {
        const char *a = argv[i];
#define IS(name) (!strcmp(a, name))
#define VALUE() argument(argc, argv, &i)
        if (IS("--help") || IS("-h")) {
            usage(stdout);
            exit(EXIT_SUCCESS);
        } else if (IS("--model"))
            opt.model = VALUE();
        else if (opt.test)
            fail("Unknown test argument %s (see --help)", a);
        else if (IS("--prompt") || IS("-p"))
            opt.prompt = VALUE();
        else if (IS("--file") || IS("-f"))
            opt.file = VALUE();
        else if (IS("--generate") || IS("-n")) {
            opt.generate = number(VALUE(), 0, 1048576);
            opt.explicit_decode_count = true;
        } else if (IS("--context"))
            opt.context = number(VALUE(), 1, 1048576);
        else if (IS("--batch"))
            opt.batch = number(VALUE(), 1, 4096);
        else if (IS("--prompt-tokens")) {
            opt.bench_prompt = number(VALUE(), 1, 1048576);
            opt.explicit_prompt_count = true;
        } else if (IS("--prompt-ids"))
            opt.prompt_ids = VALUE();
        else if (IS("--decode-ids"))
            opt.decode_ids = VALUE();
        else if (IS("--report-every"))
            opt.report = number(VALUE(), 1, 1048576);
        else if (IS("--decode-report-every"))
            opt.decode_report = number(VALUE(), 1, 1048576);
        else if (IS("--seed"))
            opt.seed = number(VALUE(), 0, INT32_MAX);
        else if (IS("--temperature"))
            opt.temperature = real_number(VALUE());
        else if (IS("--effort"))
            opt.effort = effort_value(VALUE());
        else if (IS("--dump-logits"))
            opt.dump = VALUE();
        else if (IS("--raw"))
            opt.raw = true;
        else if (IS("--q8-kv"))
            opt.q8_kv = true;
        else if (IS("--gpu-kv"))
            opt.gpu_kv = true;
        else if (IS("--adaptive-kv"))
            opt.adaptive_kv = true;
        else if (IS("--blas-prefill"))
            opt.blas_prefill = true;
        else if (IS("--expert-profile"))
            opt.profile = VALUE();
        else if (IS("--record-experts"))
            opt.record_experts = VALUE();
        else if (IS("--show-special"))
            opt.special = true;
        else
            fail("Unknown argument %s (see --help)", a);
#undef VALUE
#undef IS
    }
    if (opt.gpu_kv && opt.adaptive_kv)
        fail("Choose --gpu-kv or --adaptive-kv");
    if (opt.file && opt.prompt)
        fail("Use either --file or --prompt");
    if (!opt.benchmark && (opt.bench_prompt || opt.prompt_ids || opt.decode_ids))
        fail("--prompt-tokens, --prompt-ids and --decode-ids require bench mode");
    if (opt.prompt_ids && (opt.file || opt.prompt))
        fail("Use --prompt-ids or a text prompt");
    if (opt.decode_ids && !strcmp(opt.decode_ids, "-") &&
        ((opt.prompt_ids && !strcmp(opt.prompt_ids, "-")) || (opt.file && !strcmp(opt.file, "-"))))
        fail("Only one token input can read stdin");
    return opt;
}

static Text read_prompt(const char *path) {
    FILE *file = strcmp(path, "-") ? fopen(path, "rb") : stdin;
    if (!file)
        fail("Cannot open prompt file %s", path);
    size_t length = 0, cap = 8192;
    char *text = allocate(cap, 1);
    while (!feof(file)) {
        if (length == cap) {
            if (cap >= (size_t)1 << 28)
                fail("Prompt file exceeds 256 MiB");
            cap *= 2;
            char *next = realloc(text, cap);
            if (!next)
                fail("Cannot grow prompt buffer");
            text = next;
        }
        length += fread(text + length, 1, cap - length, file);
        if (ferror(file))
            fail("Cannot read prompt file %s", path);
    }
    if (file != stdin)
        fclose(file);
    return (Text){text, length};
}

static Tokens read_ids(const char *path, unsigned vocab) {
    Text text = read_prompt(path);
    char *data = realloc((char *)text.data, text.size + 1);
    if (!data)
        fail("Cannot terminate token input");
    data[text.size] = '\0';
    Tokens ids = {};
    char *end = data + text.size;
    for (char *at = data; at < end;) {
        if (*at == ',' || isspace((unsigned char)*at)) {
            ++at;
            continue;
        }
        char *next;
        errno = 0;
        long id = strtol(at, &next, 10);
        if (next == at || errno || id < 0 || id >= vocab ||
            (next < end && *next != ',' && !isspace((unsigned char)*next)))
            fail("Invalid token ID at byte %zu in %s", (size_t)(at - data), path);
        if (ids.count == 1048576)
            fail("Token ID file exceeds 1,048,576 entries: %s", path);
        tokens_push(&ids, (int)id);
        at = next;
    }
    free(data);
    if (!ids.count)
        fail("Empty token ID file %s", path);
    return ids;
}

static unsigned random_u32(unsigned *rng) {
    unsigned x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *rng = x;
}

static int sample(float *logits, int vocab, float temp, unsigned *rng) {
    int best = 0;
    float peak = logits[0];
    for (int i = 0; i < vocab; ++i) {
        float value = logits[i];
        if (!isfinite(value))
            fail("Nonfinite logit for token %d", i);
        if (value > peak) {
            best = i;
            peak = value;
        }
    }
    if (temp == 0)
        return best;
    double sum = 0;
    for (int i = 0; i < vocab; ++i)
        sum += logits[i] = expf((logits[i] - peak) / temp);
    double point = (random_u32(rng) / 4294967296.0) * sum;
    for (int i = 0; i < vocab; ++i)
        if ((point -= logits[i]) < 0)
            return i;
    return best;
}

static void save_logits(const char *path, const float *logits, size_t n) {
    FILE *file = fopen(path, "wb");
    if (!file)
        fail("Cannot open logits output %s", path);
    if (fwrite(logits, sizeof *logits, n, file) != n || fclose(file))
        fail("Cannot write logits output %s", path);
}

static void report(const char *phase, int start, int count, double elapsed) {
    fprintf(stderr, "%s [%d,%d) %d tokens %.3f s %.2f tokens/s\n", phase, start, start + count, count,
            elapsed, count / elapsed);
}

static Tokens encode_prompt(const Options *opt, Tokenizer *tokenizer, Text prompt) {
    Tokens tokens = {};
    if (opt->raw)
        tokenizer_encode(tokenizer, prompt, &tokens);
    else
        tokenizer_chat(tokenizer, prompt, opt->effort, &tokens);
    return tokens;
}

static void run_tokens(Options opt, const Gguf *model, Tokenizer *tokenizer, Tokens tokens,
                       Tokens forced, Tui *tui) {
    if ((size_t)opt.batch > tokens.count)
        opt.batch = tokens.count;
    if (tui)
        tui_status(tui, "Loading model weights on GPU", 0, 0);
    Engine *engine = engine_open(model, opt.kernels, opt.context, opt.batch, opt.gpu_kv,
                                 opt.adaptive_kv, opt.blas_prefill, opt.q8_kv, opt.profile,
                                 opt.record_experts);
    int vocab = engine_vocab(engine);
    float *logits = allocate(vocab, sizeof *logits);
    if (forced.count)
        fprintf(stderr, "Forced decode IDs %zu\n", forced.count);
    if (tui) {
        tui_gpu_ready(tui);
        tui_status(tui, "Prefill", 0, tokens.count);
    }
    double start = monotonic_seconds(), window_start = start;
    int window = 0;
    bool need_logits = opt.generate || opt.dump;
    for (int i = 0; i < (int)tokens.count;) {
        int count = (int)tokens.count - i;
        if (count > opt.batch)
            count = opt.batch;
        if (opt.benchmark && count > opt.report - (i - window))
            count = opt.report - (i - window);
        bool last = i + count == (int)tokens.count;
        engine_submit(engine, tokens.data + i, count, last && need_logits ? logits : nullptr);
        i += count;
        if (opt.benchmark && (i - window >= opt.report || last)) {
            double now = monotonic_seconds();
            report("prefill-window", window, i - window, now - window_start);
            engine_profile_window(engine, "prefill", window, i - window);
            window = i;
            window_start = now;
        }
        if (tui) {
            tui_rates(tui, i / (monotonic_seconds() - start), NAN);
            tui_status(tui, "Prefill", i, tokens.count);
        }
    }
    double prefill_elapsed = monotonic_seconds() - start;
    double prefill_rate = tokens.count / prefill_elapsed;
    if (!tui)
        report("prefill", 0, tokens.count, prefill_elapsed);
    if (opt.dump)
        save_logits(opt.dump, logits, vocab);
    unsigned rng = opt.seed ? opt.seed : 1;
    if (tui && opt.generate)
        tui_status(tui, "Preparing generation", 0, 0);
    double preparation = monotonic_seconds();
    if (engine_prepare_decode(engine, opt.generate) && !tui)
        fprintf(stderr, "Decode placement setup %.3f s\n", monotonic_seconds() - preparation);

    if (tui && opt.generate)
        tui_status(tui, "Decoding", 0, opt.generate);
    start = window_start = monotonic_seconds();
    int decoded = 0, emitted = 0;
    int prefill_end = engine_position(engine);
    window = 0;
    while (emitted < opt.generate) {
        int token = forced.count ? forced.data[emitted] : sample(logits, vocab, opt.temperature, &rng);
        if (!opt.benchmark) {
            if (tokenizer_stop(tokenizer, token))
                break;
            Text piece = tokenizer_piece(tokenizer, token, opt.special);
            if (tui) {
                tui_output(tui, piece);
            } else {
                if (piece.size)
                    fwrite(piece.data, 1, piece.size, stdout);
                fflush(stdout);
            }
        }
        ++emitted;
        if (engine_position(engine) >= opt.context || (!opt.benchmark && emitted == opt.generate))
            break;
        engine_submit(engine, &token, 1, logits);
        ++decoded;
        if (opt.benchmark && (decoded - window >= opt.decode_report || decoded == opt.generate)) {
            double now = monotonic_seconds();
            report("decode-window", prefill_end + window, decoded - window, now - window_start);
            engine_profile_window(engine, "decode", prefill_end + window, decoded - window);
            window = decoded;
            window_start = now;
        }
        if (tui) {
            tui_rates(tui, prefill_rate, decoded / (monotonic_seconds() - start));
            tui_status(tui, "Decoding", emitted, opt.generate);
        }
    }
    double decode_elapsed = monotonic_seconds() - start;
    if (tui) {
        tui_rates(tui, prefill_rate, decoded ? decoded / decode_elapsed : NAN);
        if (opt.generate)
            tui_output(tui, (Text){"\n\n", 2});
        tui_status(tui, "Complete", emitted, opt.generate);
    } else {
        if (decoded)
            report("decode", prefill_end, decoded, decode_elapsed);
        if (!opt.benchmark && opt.generate)
            putchar('\n');
    }
    free(logits);
    engine_close(engine);
}

static void serve_terminal(Options opt, const Gguf *model, Tokenizer *tokenizer, Tui *tui) {
    tui_status(tui, "Ready", 0, 0);
    for (;;) {
        Text prompt = tui_read_prompt(tui);
        if (!prompt.data)
            return;
        tui_rates(tui, NAN, NAN);
        tui_status(tui, "Tokenizing prompt", 0, 0);
        Tokens tokens = encode_prompt(&opt, tokenizer, prompt);
        if (!tokens.count || tokens.count > (size_t)opt.context) {
            tui_status(tui, tokens.count ? "Prompt exceeds the context limit" : "Empty prompt", 0, 0);
        } else {
            tui_output(tui, (Text){"You > ", 6});
            tui_output(tui, prompt);
            tui_output(tui, (Text){"\n\n", 2});
            if (opt.generate)
                tui_output(tui, (Text){"Inkling > ", 10});
            run_tokens(opt, model, tokenizer, tokens, (Tokens){}, tui);
        }
        free(tokens.data);
        free((char *)prompt.data);
    }
}

static void run_cli(Options opt, const Gguf *model, Tokenizer *tokenizer) {
    static const char default_prompt[] =
        "The quick brown fox jumps over the lazy dog. The sentence uses each letter of the English alphabet. "
        "Typography samples often include it to show how a font renders lowercase letters. ";
    Text prompt = {};
    bool owns_prompt = false;
    if (opt.file) {
        prompt = read_prompt(opt.file);
        owns_prompt = true;
    } else if (opt.prompt) {
        prompt = (Text){opt.prompt, strlen(opt.prompt)};
    } else if (opt.benchmark) {
        prompt = (Text){default_prompt, sizeof default_prompt - 1};
    } else if (opt.tokenize && isatty(STDIN_FILENO)) {
        fputs("Prompt> ", stderr);
        char *line = nullptr;
        size_t capacity = 0;
        ssize_t length = getline(&line, &capacity, stdin);
        if (length < 0)
            fail("No prompt supplied");
        prompt = (Text){line, (size_t)length};
        owns_prompt = true;
    } else {
        prompt = read_prompt("-");
        owns_prompt = true;
    }

    Tokens forced = {};
    unsigned vocab = (opt.prompt_ids || opt.decode_ids)
                         ? gguf_u32(model, "inkling2_loop.vocab_size_unpadded")
                         : 0;
    if (opt.decode_ids) {
        forced = read_ids(opt.decode_ids, vocab);
        if (opt.explicit_decode_count && (size_t)opt.generate != forced.count)
            fail("--generate must equal the decode ID count (%zu)", forced.count);
        opt.generate = forced.count;
    }
    Tokens tokens = opt.prompt_ids ? read_ids(opt.prompt_ids, vocab)
                                   : encode_prompt(&opt, tokenizer, prompt);
    if (opt.prompt_ids && opt.explicit_prompt_count && (size_t)opt.bench_prompt != tokens.count)
        fail("--prompt-tokens must equal the prompt ID count (%zu)", tokens.count);
    if (!tokens.count)
        fail("Empty prompt");
    if (opt.tokenize) {
        for (size_t i = 0; i < tokens.count; ++i)
            printf("%s%d", i ? " " : "", tokens.data[i]);
        putchar('\n');
    } else {
        if (opt.benchmark && !opt.prompt_ids) {
            size_t source_count = tokens.count;
            for (size_t i = source_count; i < (size_t)opt.bench_prompt; ++i)
                tokens_push(&tokens, tokens.data[i % source_count]);
            tokens.count = opt.bench_prompt;
        }
        size_t context_use = tokens.count + (opt.benchmark ? opt.generate : 0);
        if (context_use > (size_t)opt.context)
            fail("Run needs %zu context tokens, capacity is %d", context_use, opt.context);
        run_tokens(opt, model, tokenizer, tokens, forced, nullptr);
    }
    if (owns_prompt)
        free((char *)prompt.data);
    free(tokens.data);
    free(forced.data);
}

int main(int argc, char **argv) {
    Options opt = options(argc, argv);
    Tui *tui = nullptr;
    if (!opt.test && !opt.benchmark && !opt.tokenize && !opt.prompt && !opt.file &&
        isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)) {
        tui = tui_open();
        tui_status(tui, "Checking model", 0, 0);
    }

    char *default_path = opt.model && *opt.model ? nullptr
                                               : default_model_path(tui ? tui_download : nullptr, tui);
    if (tui)
        tui_status(tui, "Loading model and tokenizer", 0, 0);
    Gguf model = gguf_open(default_path ? default_path : opt.model);
    free(default_path);
    if (opt.test) {
        if (!strcmp(opt.test, "quant"))
            verify_quant(&model, opt.kernels);
        else
            verify_inference(&model, opt.kernels);
    } else {
        Tokenizer *tokenizer = tokenizer_open(&model);
        if (tui)
            serve_terminal(opt, &model, tokenizer, tui);
        else
            run_cli(opt, &model, tokenizer);
        tokenizer_close(tokenizer);
    }
    gguf_close(&model);
    tui_close();
}
