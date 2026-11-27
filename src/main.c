#include "engine.h"
#include "bonsai.h"
#include "bonsai_vision.h"
#include "tokenizer.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const char *model, *kernels, *file, *prompt, *effort, *dump, *profile, *record_experts;
    const char *image, *projector;
    int context, batch, generate, bench_prompt, report, decode_report;
    unsigned seed;
    float temperature;
    bool raw, benchmark, tokenize, special, gpu_kv, adaptive_kv, blas_prefill, bonsai, q4_kv, mtp;
} Options;

static void usage(FILE *out) {
    fputs(
        "InkDNA2 · Inkling 2 Mini and Bonsai 2.5 on Radeon RX 6750 XT\n"
        "Usage: ./run.sh [64k|64k-low-scratch|64k-long|64k-fast|bonsai] -p TEXT [options]\n"
        "       ./run.sh bench --prompt-tokens COUNT [options]\n"
        "       ./run.sh tokenize --raw -p TEXT\n\n"
        "  -p, --prompt TEXT       Text prompt\n"
        "  -f, --file PATH        Read prompt from file (use - for stdin)\n"
        "  -n, --generate N       Maximum generated tokens (default 256, bench 128)\n"
        "  --raw                  Base completion without the chat template\n"
        "  --effort LEVEL         none, minimal, low, medium, high, xhigh, or max (default high)\n"
        "  --temperature N        Sampling temperature (default 1, bench 0)\n"
        "  --seed N               Set the sampling seed\n"
        "  --image PATH           Attach one PNG to a Bonsai chat prompt\n"
        "  --mmproj PATH          Override the Bonsai vision projector\n"
        "  --model PATH           Override automatic GGUF discovery\n"
        "  --context N            Override preset context length\n"
        "  --batch N              Override prompt microbatch (1–4096)\n"
        "  --blas-prefill         Use prefill rocBLAS (FP32 Inkling, mixed Bonsai)\n"
        "  --mtp                  Verify one embedded draft per greedy Bonsai step\n"
        "  --q4-kv                Use GPU Q4_0 K and V for Bonsai\n"
        "  --gpu-kv               Keep FP32 KV in VRAM and spill expert weights if needed\n"
        "  --adaptive-kv          Rebalance exact KV and expert weights before long decode\n"
        "  --expert-profile PATH  Use routing frequencies for expert residency with --gpu-kv\n"
        "  --record-experts PATH   Save the routing frequencies from this run\n"
        "  --show-special         Print control tokens along with generated text\n"
        "  --report-every N       Prefill benchmark window (default 1024)\n"
        "  --decode-report-every N  Decode benchmark window (default 32)\n"
        "  --prompt-tokens N      Benchmark prompt size (repeat or truncate input)\n"
        "  --dump-logits PATH     Save last prompt logits as little-endian FP32\n",
        out);
}

static int number(const char *text, int min, int max) {
    errno = 0;
    char *end;
    long value = strtol(text, &end, 10);
    if (errno || *end || end == text || value < min || value > max) fail("Invalid numeric argument %s", text);
    return value;
}

static float real_number(const char *text) {
    errno = 0;
    char *end;
    float value = strtof(text, &end);
    if (errno || *end || end == text || !isfinite(value) || value < 0) fail("Invalid temperature %s", text);
    return value;
}

static const char *argument(int argc, char **argv, int *i) {
    if (*i + 1 >= argc) fail("Missing value for %s", argv[*i]);
    return argv[++*i];
}

static const char *effort_value(const char *name) {
    static const char *names[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    static const char *values[] = {"0", "0.1", "0.2", "0.7", "0.9", "0.99", "0.99"};
    for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
        if (!strcmp(name, names[i])) return values[i];
    fail("Unknown effort level %s", name);
}

static Options options(int argc, char **argv) {
    Options opt = {
        .model = getenv("INK_MODEL"), .kernels = getenv("INK_KERNELS"), .effort = "0.9",
        .context = 65536, .batch = 1024, .generate = 256, .report = 1024, .decode_report = 32,
        .temperature = 1.f,
        .seed = (unsigned)time(nullptr)
    };
    int i = 1;
    if (argc > 1 && !strcmp(argv[1], "64k")) {
        ++i;
    } else if (argc > 1 && !strcmp(argv[1], "64k-low-scratch")) {
        opt.batch = 128;
        ++i;
    } else if (argc > 1 && !strcmp(argv[1], "64k-long")) {
        opt.adaptive_kv = true;
        ++i;
    } else if (argc > 1 && !strcmp(argv[1], "64k-fast")) {
        opt.adaptive_kv = true;
        opt.blas_prefill = true;
        opt.batch = 4096;
        ++i;
    } else if (argc > 1 && !strcmp(argv[1], "bonsai")) {
        opt.bonsai = true;
        opt.context = 4096;
        opt.batch = 64;
        ++i;
    } else if (argc > 1 && !strcmp(argv[1], "bench")) {
        opt.benchmark = true;
        opt.raw = true;
        opt.generate = 128;
        opt.temperature = 0;
        opt.bench_prompt = 2048;
        ++i;
    } else if (argc > 1 && !strcmp(argv[1], "tokenize")) {
        opt.tokenize = true;
        ++i;
    }

    for (; i < argc; ++i) {
        const char *a = argv[i];
#define IS(name) (!strcmp(a, name))
#define VALUE() argument(argc, argv, &i)
        if (IS("--help") || IS("-h")) { usage(stdout); exit(EXIT_SUCCESS); }
        else if (IS("--prompt") || IS("-p")) opt.prompt = VALUE();
        else if (IS("--file") || IS("-f")) opt.file = VALUE();
        else if (IS("--generate") || IS("-n")) opt.generate = number(VALUE(), 0, 1048576);
        else if (IS("--image")) opt.image = VALUE();
        else if (IS("--mmproj")) opt.projector = VALUE();
        else if (IS("--mtp")) opt.mtp = true;
        else if (IS("--q4-kv")) opt.q4_kv = true;
        else if (IS("--context")) opt.context = number(VALUE(), 1, 1048576);
        else if (IS("--batch")) opt.batch = number(VALUE(), 1, 4096);
        else if (IS("--prompt-tokens")) opt.bench_prompt = number(VALUE(), 1, 1048576);
        else if (IS("--report-every")) opt.report = number(VALUE(), 1, 1048576);
        else if (IS("--decode-report-every")) opt.decode_report = number(VALUE(), 1, 1048576);
        else if (IS("--seed")) opt.seed = number(VALUE(), 0, INT32_MAX);
        else if (IS("--temperature")) opt.temperature = real_number(VALUE());
        else if (IS("--effort")) opt.effort = effort_value(VALUE());
        else if (IS("--model")) opt.model = VALUE();
        else if (IS("--dump-logits")) opt.dump = VALUE();
        else if (IS("--raw")) opt.raw = true;
        else if (IS("--gpu-kv")) opt.gpu_kv = true;
        else if (IS("--adaptive-kv")) opt.adaptive_kv = true;
        else if (IS("--blas-prefill")) opt.blas_prefill = true;
        else if (IS("--expert-profile")) opt.profile = VALUE();
        else if (IS("--record-experts")) opt.record_experts = VALUE();
        else if (IS("--show-special")) opt.special = true;
        else fail("Unknown argument %s (see --help)", a);
#undef VALUE
#undef IS
    }
    if (opt.gpu_kv && opt.adaptive_kv) fail("Choose --gpu-kv or --adaptive-kv");
    if (opt.file && opt.prompt) fail("Use either --file or --prompt");
    if (!opt.benchmark && opt.bench_prompt) fail("--prompt-tokens requires bench mode");
    if (!opt.tokenize && (!opt.kernels || !*opt.kernels)) fail("Use ./run.sh or set INK_KERNELS");
    return opt;
}

static char *discover_model(bool bonsai) {
    const char *home = getenv("HOME");
    if (!home || !*home) fail("HOME is unset. Pass --model PATH or set INK_MODEL");
    size_t length = strlen(home) + sizeof "/.models";
    char *directory = allocate(length, 1);
    snprintf(directory, length, "%s/.models", home);
    DIR *dir = opendir(directory);
    if (!dir) fail("Cannot search %s for a model. Pass --model PATH or set INK_MODEL", directory);

    const char *preferred = bonsai ? "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf" :
        "Inkling-2-Mini-UD-Q2_K_XL.gguf";
    char *name = nullptr;
    int best = 0;
    bool ambiguous = false;
    for (struct dirent *entry; (entry = readdir(dir));) {
        const char *candidate = entry->d_name;
        size_t size = strlen(candidate);
        if (size <= 5 || strcasecmp(candidate + size - 5, ".gguf")) continue;
        struct stat info;
        if (fstatat(dirfd(dir), candidate, &info, 0) || !S_ISREG(info.st_mode)) continue;
        int rank = 1;
        if (!strcasecmp(candidate, preferred)) rank = 3;
        else if (bonsai) continue;
        else if (strcasestr(candidate, "Inkling-2-Mini") && strcasestr(candidate, "Q2_K_XL")) rank = 2;
        if (rank == best) ambiguous = true;
        if (rank <= best) continue;
        best = rank;
        ambiguous = false;
        free(name);
        name = strdup(candidate);
        if (!name) fail("Cannot store model filename");
    }
    closedir(dir);
    if (!name) fail("No GGUF found in %s. Pass --model PATH or set INK_MODEL", directory);
    if (ambiguous) fail("Multiple GGUFs match in %s. Pass --model PATH or set INK_MODEL", directory);
    size_t path_size = strlen(directory) + strlen(name) + 2;
    char *path = allocate(path_size, 1);
    snprintf(path, path_size, "%s/%s", directory, name);
    free(name);
    free(directory);
    return path;
}

static Text read_prompt(const char *path) {
    FILE *file = strcmp(path, "-") ? fopen(path, "rb") : stdin;
    if (!file) fail("Cannot open prompt file %s", path);
    size_t length = 0, cap = 8192;
    char *text = allocate(cap, 1);
    while (!feof(file)) {
        if (length == cap) {
            if (cap >= (size_t)1 << 28) fail("Prompt file exceeds 256 MiB");
            cap *= 2;
            char *next = realloc(text, cap);
            if (!next) fail("Cannot grow prompt buffer");
            text = next;
        }
        length += fread(text + length, 1, cap - length, file);
        if (ferror(file)) fail("Cannot read prompt file %s", path);
    }
    if (file != stdin) fclose(file);
    return (Text){text, length};
}

static double seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("Cannot read monotonic clock");
    return t.tv_sec + t.tv_nsec * 1e-9;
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
    for (int i = 0; i < vocab; ++i) {
        if (!isfinite(logits[i])) fail("Nonfinite logit for token %d", i);
        if (logits[i] > logits[best]) best = i;
    }
    if (temp == 0) return best;
    const float peak = logits[best];
    double sum = 0;
    for (int i = 0; i < vocab; ++i) sum += logits[i] = expf((logits[i] - peak) / temp);
    double point = (random_u32(rng) / 4294967296.0) * sum;
    for (int i = 0; i < vocab; ++i)
        if ((point -= logits[i]) < 0) return i;
    return best;
}

static void save_logits(const char *path, const float *logits, size_t n) {
    FILE *file = fopen(path, "wb");
    if (!file) fail("Cannot open logits output %s", path);
    if (fwrite(logits, sizeof *logits, n, file) != n || fclose(file)) fail("Cannot write logits output %s", path);
}

static void report(const char *phase, int start, int count, double elapsed) {
    fprintf(stderr, "%s [%d,%d) %d tokens %.3f s %.2f tokens/s\n",
            phase, start, start + count, count, elapsed, count / elapsed);
}

static Gguf open_projector(const char *path) {
    if (!path) path = getenv("INK_MMPROJ");
    if (path && *path) return gguf_open(path);
    const char *home = getenv("HOME");
    if (!home || !*home) fail("HOME is unset. Pass --mmproj PATH or set INK_MMPROJ");
    const char suffix[] = "/.models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf";
    size_t size = strlen(home) + sizeof suffix;
    char *automatic = allocate(size, 1);
    snprintf(automatic, size, "%s%s", home, suffix);
    Gguf projector = gguf_open(automatic);
    free(automatic);
    return projector;
}

int main(int argc, char **argv) {
    Options opt = options(argc, argv);
    char *discovered = opt.model && *opt.model ? nullptr : discover_model(opt.bonsai);
    Gguf g = gguf_open(discovered ? discovered : opt.model);
    free(discovered);
    bool is_bonsai = text_equal(gguf_text(&g, "general.architecture"), "qwen35");
    if (opt.image && (!is_bonsai || opt.raw || opt.benchmark || opt.tokenize))
        fail("--image requires a Bonsai chat run");
    if (opt.mtp && (!is_bonsai || opt.image || opt.tokenize || opt.temperature != 0 || !opt.generate))
        fail("--mtp requires greedy Bonsai text generation (--temperature 0)");
    if (opt.projector && !opt.image) fail("--mmproj requires --image");
    Tokenizer *t = tokenizer_open(&g);
    char *interactive = nullptr;
    if (!opt.prompt && !opt.file && !opt.benchmark && isatty(fileno(stdin))) {
        fputs("Prompt> ", stderr);
        size_t capacity = 0;
        if (getline(&interactive, &capacity, stdin) < 0) fail("No prompt supplied");
        opt.prompt = interactive;
    }
    const char *default_prompt =
        "The quick brown fox jumps over the lazy dog. The sentence uses each letter of the English alphabet. "
        "Typography samples often include it to show how a font renders lowercase letters. ";
    Text prompt = opt.file ? read_prompt(opt.file) : opt.prompt ? (Text){opt.prompt, strlen(opt.prompt)} :
        opt.benchmark ? (Text){default_prompt, strlen(default_prompt)} : read_prompt("-");
    Tokens tokens = {};
    size_t image_at = 0;
    if (opt.image) image_at = tokenizer_image_chat(t, prompt, opt.effort, &tokens);
    else if (opt.raw) tokenizer_encode(t, prompt, &tokens);
    else tokenizer_chat(t, prompt, opt.effort, &tokens);
    if (!tokens.count) fail("Empty prompt");
    if (opt.tokenize) {
        for (size_t i = 0; i < tokens.count; ++i) printf("%s%d", i ? " " : "", tokens.data[i]);
        putchar('\n');
    } else {
        if (opt.benchmark) {
            size_t source_count = tokens.count;
            for (size_t i = source_count; i < (size_t)opt.bench_prompt; ++i)
                tokens_push(&tokens, tokens.data[i % source_count]);
            tokens.count = opt.bench_prompt;
        }
        BonsaiImage image = {};
        Gguf projector = {};
        if (opt.image) {
            projector = open_projector(opt.projector);
            image = bonsai_image_read_png(&projector, opt.image);
        }
        int image_rows = image.merged_width * image.merged_height;
        size_t context_use = tokens.count + image_rows + (opt.benchmark ? opt.generate : 0);
        if (context_use > (size_t)opt.context)
            fail("Run needs %zu context tokens, capacity is %d", context_use, opt.context);
        if ((size_t)opt.batch > tokens.count) opt.batch = tokens.count;
        if (is_bonsai && (opt.adaptive_kv || opt.profile || opt.record_experts))
            fail("This Bonsai backend uses GPU KV and does not support Inkling-specific options");
        if (!is_bonsai && opt.q4_kv) fail("--q4-kv requires Bonsai");
        Bonsai *bonsai = is_bonsai ? bonsai_open(&g, opt.kernels, opt.context, opt.mtp && opt.batch < 2 ? 2 : opt.batch, opt.q4_kv, opt.blas_prefill) : nullptr;
        if (opt.mtp) bonsai_enable_mtp(bonsai, &g, opt.kernels);
        Engine *e = is_bonsai ? nullptr : engine_open(&g, opt.kernels, opt.context, opt.batch, opt.gpu_kv, opt.adaptive_kv, opt.blas_prefill,
                                opt.profile, opt.record_experts);
        float *visual = nullptr;
        if (opt.image) {
            double vision_start = seconds();
            visual = bonsai_vision_encode(&projector, &image, opt.kernels);
            fprintf(stderr, "Bonsai vision %dx%d, %d rows, %d M-RoPE positions, %.3f s\n",
                    image.width, image.height, image_rows, bonsai_image_position_span(&image), seconds() - vision_start);
            free(image.rgb);
            gguf_close(&projector);
        }
        int vocab = is_bonsai ? bonsai_vocab : engine_vocab(e);
        float *logits = allocate((size_t)vocab * (opt.mtp ? 2 : 1), sizeof *logits);
        double start = seconds(), window_start = start;
        int window = 0;
        int need_logits = opt.generate || opt.dump;
        for (int i = 0; i < (int)tokens.count;) {
            if (visual && (size_t)i == image_at) {
                bonsai_submit_image(bonsai, visual, image.merged_width, image.merged_height);
                bonsai_image_release(visual);
                visual = nullptr;
            }
            int count = tokens.count - i;
            if (visual && (size_t)(i + count) > image_at) count = (int)image_at - i;
            if (count > opt.batch) count = opt.batch;
            if (opt.benchmark && count > opt.report - (i - window)) count = opt.report - (i - window);
            bool last = i + count == (int)tokens.count;
            float *output = last && need_logits ? logits : nullptr;
            if (is_bonsai) bonsai_submit(bonsai, tokens.data + i, count, output);
            else engine_submit(e, tokens.data + i, count, output);
            if (opt.mtp) bonsai_mtp_sync(bonsai, tokens.data + i, count);
            i += count;
            if (opt.benchmark && (i - window >= opt.report || last)) {
                double now = seconds();
                report("prefill-window", window, i - window, now - window_start);
                window = i;
                window_start = now;
            }
        }
        report("prefill", 0, tokens.count + image_rows, seconds() - start);
        if (opt.dump) save_logits(opt.dump, logits, vocab);
        unsigned rng = opt.seed ? opt.seed : 1;
        double preparation = seconds();
        if (!is_bonsai && engine_prepare_decode(e, opt.generate))
            fprintf(stderr, "Decode placement setup %.3f s\n", seconds() - preparation);
        start = window_start = seconds();
        int decoded = 0, emitted = 0, drafted = 0, accepted = 0, output_count = 0;
        int prefill_end = is_bonsai ? bonsai_position(bonsai) : engine_position(e);
        window = 0;
        for (; emitted < opt.generate; ++emitted) {
            int token = sample(logits, vocab, opt.temperature, &rng);
            if (!opt.benchmark) {
                if (tokenizer_stop(t, token)) break;
                Text piece = tokenizer_piece(t, token, opt.special);
                if (piece.size) fwrite(piece.data, 1, piece.size, stdout);
                fflush(stdout);
            }
            ++output_count;
            if (prefill_end + decoded >= opt.context || (!opt.benchmark && emitted + 1 == opt.generate)) break;
            int steps = 1;
            bool room = prefill_end + decoded + 1 < opt.context;
            bool remaining = emitted + 1 < opt.generate;
            bool inside_window = !opt.benchmark || decoded - window + 1 < opt.decode_report;
            if (opt.mtp && room && remaining && inside_window) {
                int proposal = bonsai_mtp_propose(bonsai, token, logits + vocab);
                int candidates[] = {token, proposal};
                ++drafted;
                bonsai_verify_candidates(bonsai, candidates, 2, 1, logits);
                int verified = sample(logits, vocab, 0, &rng);
                if (verified == proposal && (opt.benchmark || !tokenizer_stop(t, proposal))) {
                    ++accepted;
                    ++emitted;
                    ++output_count;
                    steps = 2;
                    if (!opt.benchmark) {
                        Text piece = tokenizer_piece(t, proposal, opt.special);
                        if (piece.size) fwrite(piece.data, 1, piece.size, stdout);
                        fflush(stdout);
                    }
                    memcpy(logits, logits + vocab, (size_t)vocab * sizeof *logits);
                } else {
                    bonsai_reject_candidates(bonsai);
                }
                bonsai_mtp_sync(bonsai, candidates, steps);
            } else if (is_bonsai) {
                bonsai_submit(bonsai, &token, 1, logits);
                if (opt.mtp) bonsai_mtp_sync(bonsai, &token, 1);
            } else {
                engine_submit(e, &token, 1, logits);
            }
            decoded += steps;
            if (opt.benchmark && (decoded - window >= opt.decode_report || decoded == opt.generate)) {
                double now = seconds();
                report("decode-window", prefill_end + window, decoded - window, now - window_start);
                window = decoded;
                window_start = now;
            }
        }
        if (decoded) report("decode", prefill_end, decoded, seconds() - start);
        if (opt.mtp) fprintf(stderr, "Bonsai MTP accepted %d of %d drafts, %d emitted tokens\n", accepted, drafted, output_count);
        if (!opt.benchmark && opt.generate) putchar('\n');
        free(logits);
        if (is_bonsai) bonsai_close(bonsai);
        else engine_close(e);
    }
    if (opt.file || (!opt.prompt && !opt.benchmark)) free((char *)prompt.data);
    free(interactive);
    free(tokens.data);
    tokenizer_close(t);
    gguf_close(&g);
}
