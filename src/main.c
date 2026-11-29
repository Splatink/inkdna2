#include "engine.h"
#include "model.h"
#include "sampling.h"
#include "server.h"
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
    EngineOptions engine;
    const char *model, *file, *prompt, *effort, *dump;
    const char *prompt_ids, *decode_ids;
    const char *test;
    int generate, bench_prompt, report, decode_report;
    unsigned seed;
    float temperature;
    bool explicit_prompt_count, explicit_decode_count, prompt_mode, localhost_only;
    bool raw, benchmark, tokenize, special;
} Options;

static void usage(FILE *out) {
    fputs(
        "InkDNA2 · Inkling 2 Mini on Radeon RX 6750 XT\n"
        "Usage: inkdna [serve] [64k|64k-low-scratch|64k-long|64k-fast] [options]\n"
        "       inkdna prompt [preset] [-p TEXT | --file PATH] [options]\n"
        "       inkdna bench --prompt-tokens COUNT [options]\n"
        "       inkdna tokenize --raw -p TEXT\n"
        "       inkdna test [inference|quant] [--model PATH]\n\n"
        "  serve                  Serve the OpenAI and Anthropic APIs on port 3987 (default)\n"
#ifdef INK_ROCBLAS
        "                         Defaults to batch 2048 and adaptive Q8_0 global KV\n"
#else
        "                         Defaults to batch 1024 and fixed Q8_0 global KV\n"
#endif
        "                         Select 64k for FP32 global KV\n"
        "  --localhost-only       Serve only on IPv4 and IPv6 loopback\n"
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

static Options options(int argc, char **argv) {
    Options opt = {
        .model = getenv("INK_MODEL"),
        .engine = {.kernels = getenv("INK_KERNELS"), .context = 65536, .batch = 1024},
        .effort = "0.9",
        .generate = 256,
        .report = 1024,
        .decode_report = 32,
        .temperature = 1.f,
        .seed = (unsigned)time(nullptr)
    };
    int i = 1;
    if (i < argc && !strcmp(argv[i], "prompt")) {
        opt.prompt_mode = true;
        ++i;
    } else if (i < argc && !strcmp(argv[i], "serve")) {
        ++i;
    }
    if (i < argc && !strcmp(argv[i], "64k")) {
        ++i;
    } else if (i < argc && !strcmp(argv[i], "64k-low-scratch")) {
        opt.engine.batch = 128;
        ++i;
    } else if (i < argc && !strcmp(argv[i], "64k-long")) {
        opt.engine.adaptive_kv = true;
        ++i;
    } else if (i < argc && !strcmp(argv[i], "64k-fast")) {
        opt.engine.adaptive_kv = true;
        opt.engine.blas_prefill = true;
        opt.engine.batch = 4096;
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
    } else if (!opt.prompt_mode) {
        opt.engine.tuned_serve = true;
        opt.engine.q8_kv = true;
#ifdef INK_ROCBLAS
        opt.engine.batch = 2048;
#endif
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
            opt.engine.context = number(VALUE(), 1, 1048576);
        else if (IS("--batch"))
            opt.engine.batch = number(VALUE(), 1, 4096);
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
        else if (IS("--effort")) {
            const char *name = VALUE();
            opt.effort = tokenizer_effort_value(name);
            if (!opt.effort)
                fail("Unknown effort level %s", name);
        } else if (IS("--localhost-only"))
            opt.localhost_only = true;
        else if (IS("--dump-logits"))
            opt.dump = VALUE();
        else if (IS("--raw"))
            opt.raw = true;
        else if (IS("--q8-kv"))
            opt.engine.q8_kv = true;
        else if (IS("--gpu-kv"))
            opt.engine.gpu_kv = true;
        else if (IS("--adaptive-kv"))
            opt.engine.adaptive_kv = true;
        else if (IS("--blas-prefill"))
            opt.engine.blas_prefill = true;
        else if (IS("--expert-profile"))
            opt.engine.profile = VALUE();
        else if (IS("--record-experts"))
            opt.engine.record_experts = VALUE();
        else if (IS("--show-special"))
            opt.special = true;
        else
            fail("Unknown argument %s (see --help)", a);
#undef VALUE
#undef IS
    }
    if (opt.engine.gpu_kv && opt.engine.adaptive_kv)
        fail("Choose --gpu-kv or --adaptive-kv");
    if (opt.engine.tuned_serve) {
        if (opt.engine.batch > opt.engine.context)
            opt.engine.batch = opt.engine.context;
#ifdef INK_ROCBLAS
        opt.engine.adaptive_kv = !opt.engine.gpu_kv;
#endif
    }
    bool serving = !opt.test && !opt.benchmark && !opt.tokenize && !opt.prompt_mode;
    if (serving && (opt.prompt || opt.file || opt.raw || opt.dump || opt.special))
        fail("Local generation options require the prompt subcommand");
    if (serving && !opt.generate)
        fail("The server's default generation limit must be positive");
    if (!serving && opt.localhost_only)
        fail("--localhost-only requires serve");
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
                       Tokens forced) {
    if ((size_t)opt.engine.batch > tokens.count)
        opt.engine.batch = tokens.count;
    Engine *engine = engine_open(model, opt.engine);
    int vocab = engine_vocab(engine);
    float *logits = allocate(vocab, sizeof *logits);
    if (forced.count)
        fprintf(stderr, "Forced decode IDs %zu\n", forced.count);
    double start = monotonic_seconds(), window_start = start;
    int window = 0;
    bool need_logits = opt.generate || opt.dump;
    for (int i = 0; i < (int)tokens.count;) {
        int count = (int)tokens.count - i;
        if (count > opt.engine.batch)
            count = opt.engine.batch;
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
    }
    report("prefill", 0, tokens.count, monotonic_seconds() - start);
    if (opt.dump)
        save_logits(opt.dump, logits, vocab);
    unsigned rng = opt.seed ? opt.seed : 1;
    double preparation = monotonic_seconds();
    if (engine_prepare_decode(engine, opt.generate))
        fprintf(stderr, "Decode placement setup %.3f s\n", monotonic_seconds() - preparation);

    start = window_start = monotonic_seconds();
    int decoded = 0, emitted = 0;
    int prefill_end = engine_position(engine);
    window = 0;
    while (emitted < opt.generate) {
        int token = forced.count ? forced.data[emitted] : sample_token(logits, vocab, opt.temperature, 1, &rng);
        if (token < 0)
            fail("Nonfinite logits");
        if (!opt.benchmark) {
            if (tokenizer_stop(tokenizer, token))
                break;
            Text piece = tokenizer_piece(tokenizer, token, opt.special);
            if (piece.size)
                fwrite(piece.data, 1, piece.size, stdout);
            fflush(stdout);
        }
        ++emitted;
        if (engine_position(engine) >= opt.engine.context || (!opt.benchmark && emitted == opt.generate))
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
    }
    if (decoded)
        report("decode", prefill_end, decoded, monotonic_seconds() - start);
    if (!opt.benchmark && opt.generate)
        putchar('\n');
    free(logits);
    engine_close(engine);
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
        if (context_use > (size_t)opt.engine.context)
            fail("Run needs %zu context tokens, capacity is %d", context_use, opt.engine.context);
        run_tokens(opt, model, tokenizer, tokens, forced);
    }
    if (owns_prompt)
        free((char *)prompt.data);
    free(tokens.data);
    free(forced.data);
}

int main(int argc, char **argv) {
    Options opt = options(argc, argv);
    Tui *tui = nullptr;
    bool serving = !opt.test && !opt.benchmark && !opt.tokenize && !opt.prompt_mode;
    if (serving && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO)) {
        tui = tui_open();
        tui_status(tui, "Checking model");
    }

    char *default_path = opt.model && *opt.model ? nullptr
                                               : default_model_path(tui ? tui_download : nullptr, tui);
    if (tui)
        tui_status(tui, "Loading model and tokenizer");
    Gguf model = gguf_open(default_path ? default_path : opt.model);
    free(default_path);
    if (opt.test) {
        if (!strcmp(opt.test, "quant"))
            verify_quant(&model, opt.engine.kernels);
        else
            verify_inference(&model, opt.engine.kernels);
    } else {
        Tokenizer *tokenizer = tokenizer_open(&model);
        if (serving) {
            ServerOptions config = {.engine = opt.engine,
                                    .effort = opt.effort, .temperature = opt.temperature, .seed = opt.seed,
                                    .max_tokens = opt.generate, .localhost_only = opt.localhost_only};
            server_run(&model, tokenizer, tui, config);
        } else
            run_cli(opt, &model, tokenizer);
        tokenizer_close(tokenizer);
    }
    gguf_close(&model);
    tui_close();
}
