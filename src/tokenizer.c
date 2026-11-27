#include "tokenizer.h"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t pair; unsigned rank, token; } Merge;
typedef struct { int token, prev, next; } Node;
typedef struct { int left, right; unsigned rank, replacement; } Candidate;
typedef struct { Candidate *items; size_t count, capacity; } Heap;

struct Tokenizer {
    Text *encoded, *decoded;
    int *types;
    unsigned *tokens;
    size_t size, token_slots, merge_slots;
    Merge *merges;
    int bytes[256];
    int stops[5];
    bool qwen35;
    pcre2_code *regex, *trim;
    pcre2_match_data *match;
};

static uint64_t hash_text(const char *p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t)p[i]) * 1099511628211ull;
    return h;
}

static uint64_t hash_pair(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static size_t slots(size_t entries) {
    size_t n = 16;
    while (n / 2 < entries) n *= 2;
    return n;
}

static unsigned *token_entry(const Tokenizer *t, Text piece) {
    size_t mask = t->token_slots - 1;
    size_t at = hash_text(piece.data, piece.size) & mask;
    unsigned entry;
    while ((entry = t->tokens[at])) {
        Text v = t->encoded[entry - 1];
        if (v.size == piece.size && !memcmp(v.data, piece.data, piece.size)) break;
        at = (at + 1) & mask;
    }
    return &t->tokens[at];
}

static int find_token(const Tokenizer *t, Text piece) {
    return (int)*token_entry(t, piece) - 1;
}

static int special_id(const Tokenizer *t, const char *text) {
    int id = find_token(t, (Text){text, strlen(text)});
    if (id < 0) fail("Missing control token %s", text);
    return id;
}

static Merge *merge_entry(const Tokenizer *t, uint64_t pair) {
    size_t mask = t->merge_slots - 1;
    size_t at = hash_pair(pair) & mask;
    while (t->merges[at].pair && t->merges[at].pair != pair) at = (at + 1) & mask;
    return &t->merges[at];
}

static uint64_t pair_id(int a, int b) {
    return (uint64_t)(a + 1) << 32 | (uint32_t)(b + 1);
}

static size_t encode_codepoint(unsigned cp, char *out) {
    if (cp < 128) {
        out[0] = cp;
        return 1;
    }
    out[0] = 0xc0 | cp >> 6;
    out[1] = 0x80 | (cp & 63);
    return 2;
}

static void byte_map(Tokenizer *t, int reverse[512]) {
    unsigned next = 256;
    for (unsigned c = 0; c < 256; ++c) {
        unsigned cp = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174) ? c : next++;
        reverse[cp] = c;
        char encoded[2];
        size_t size = encode_codepoint(cp, encoded);
        int id = find_token(t, (Text){encoded, size});
        if (id < 0) fail("Missing byte token %u", c);
        t->bytes[c] = id;
    }
}

static Text decode_piece(Text input, const int reverse[512]) {
    char *result = allocate(input.size + 1, 1);
    size_t out = 0;
    for (size_t i = 0; i < input.size;) {
        uint8_t c = input.data[i++];
        unsigned cp = c;
        if (c >= 128) {
            if (c < 0xc2 || c >= 0xc8 || i == input.size ||
                ((uint8_t)input.data[i] & 0xc0) != 0x80) {
                free(result);
                return (Text){};
            }
            cp = (c & 31) << 6 | ((uint8_t)input.data[i++] & 63);
        }
        if (cp >= 512 || reverse[cp] < 0) {
            free(result);
            return (Text){};
        }
        result[out++] = reverse[cp];
    }
    return (Text){result, out};
}

static void read_merges(Tokenizer *t, GgufArray rules) {
    t->merge_slots = slots(rules.count);
    t->merges = allocate(t->merge_slots, sizeof *t->merges);
    char *joined = nullptr;
    size_t capacity = 0;
    for (unsigned rank = 0; rules.count; ++rank) {
        Text line = gguf_array_text(&rules);
        const char *split = memchr(line.data, ' ', line.size);
        if (!split || split == line.data || split == line.data + line.size - 1) continue;
        Text left = {line.data, (size_t)(split - line.data)};
        Text right = {split + 1, line.size - left.size - 1};
        int a = find_token(t, left), b = find_token(t, right);
        if (a < 0 || b < 0) continue;
        if (line.size > capacity) {
            char *next = realloc(joined, line.size);
            if (!next) fail("Cannot allocate BPE merge buffer");
            joined = next;
            capacity = line.size;
        }
        memcpy(joined, left.data, left.size);
        memcpy(joined + left.size, right.data, right.size);
        int token = find_token(t, (Text){joined, line.size - 1});
        if (token < 0) continue;
        uint64_t pair = pair_id(a, b);
        Merge *slot = merge_entry(t, pair);
        if (!slot->pair) *slot = (Merge){pair, rank, token};
    }
    free(joined);
}

Tokenizer *tokenizer_open(const Gguf *g) {
    Text pre = gguf_text(g, "tokenizer.ggml.pre");
    bool qwen35 = text_equal(pre, "qwen35");
    if (!text_equal(gguf_text(g, "tokenizer.ggml.model"), "gpt2") ||
        (!qwen35 && !text_equal(pre, "inkling2")) ||
        gguf_bool(g, "tokenizer.ggml.add_bos_token") ||
        (!qwen35 && gguf_bool(g, "tokenizer.ggml.add_eos_token")))
        fail("Unsupported tokenizer layout");
    Tokenizer *t = allocate(1, sizeof *t);
    t->qwen35 = qwen35;
    GgufArray vocab = gguf_array(g, "tokenizer.ggml.tokens", 8);
    GgufArray types = gguf_array(g, "tokenizer.ggml.token_type", 5);
    if (vocab.count != types.count || vocab.count > 1000000) fail("Invalid vocabulary size");
    t->size = vocab.count;
    t->encoded = allocate(t->size, sizeof *t->encoded);
    t->decoded = allocate(t->size, sizeof *t->decoded);
    t->types = allocate(t->size, sizeof *t->types);
    t->token_slots = slots(t->size);
    t->tokens = allocate(t->token_slots, sizeof *t->tokens);
    for (unsigned i = 0; i < t->size; ++i) {
        Text piece = gguf_array_text(&vocab);
        t->encoded[i] = piece;
        t->types[i] = gguf_array_u32(&types);
        unsigned *entry = token_entry(t, piece);
        if (!*entry) *entry = i + 1;
    }
    int reverse[512];
    for (unsigned i = 0; i < 512; ++i) reverse[i] = -1;
    byte_map(t, reverse);
    for (unsigned i = 0; i < t->size; ++i)
        if (t->types[i] == 1 || t->types[i] == 6) t->decoded[i] = decode_piece(t->encoded[i], reverse);
    read_merges(t, gguf_array(g, "tokenizer.ggml.merges", 8));
    t->stops[0] = gguf_u32(g, "tokenizer.ggml.eos_token_id");
    t->stops[1] = qwen35 ? special_id(t, "<|endoftext|>") : (int)gguf_u32(g, "tokenizer.ggml.eot_token_id");
    t->stops[2] = special_id(t, qwen35 ? "<|fim_pad|>" : "<|content_model_end_sampling|>");
    t->stops[3] = qwen35 ? special_id(t, "<|repo_name|>") : -1;
    t->stops[4] = qwen35 ? special_id(t, "<|file_sep|>") : -1;
    const char *pattern = qwen35 ?
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|"
        "\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" :
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    int error;
    PCRE2_SIZE offset;
    t->regex = pcre2_compile((PCRE2_SPTR)pattern, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr);
    if (!t->regex) fail("Cannot compile tokenizer regex at %zu (%d)", offset, error);
    (void)pcre2_jit_compile(t->regex, PCRE2_JIT_COMPLETE);
    if (qwen35) {
        t->trim = pcre2_compile((PCRE2_SPTR)"\\A\\s*(.*?)\\s*\\z", PCRE2_ZERO_TERMINATED,
                                PCRE2_UTF | PCRE2_UCP | PCRE2_DOTALL, &error, &offset, nullptr);
        if (!t->trim) fail("Cannot compile chat whitespace pattern");
    }
    t->match = pcre2_match_data_create(2, nullptr);
    if (!t->match) fail("Cannot allocate tokenizer regex state");
    return t;
}

void tokenizer_close(Tokenizer *t) {
    pcre2_match_data_free(t->match);
    pcre2_code_free(t->regex);
    pcre2_code_free(t->trim);
    for (unsigned i = 0; i < t->size; ++i) free((char *)t->decoded[i].data);
    free(t->encoded);
    free(t->decoded);
    free(t->types);
    free(t->tokens);
    free(t->merges);
    free(t);
}

void tokens_push(Tokens *tokens, int token) {
    if (tokens->count == tokens->capacity) {
        size_t cap = tokens->capacity ? tokens->capacity * 2 : 256;
        int *next = realloc(tokens->data, cap * sizeof *next);
        if (!next) fail("Cannot grow token sequence");
        tokens->data = next;
        tokens->capacity = cap;
    }
    tokens->data[tokens->count++] = token;
}

static bool before(Candidate a, Candidate b) {
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static void heap_push(Heap *h, Candidate value) {
    if (h->count == h->capacity) fail("BPE heap capacity exceeded");
    size_t at = h->count++;
    while (at && before(value, h->items[(at - 1) / 2])) {
        h->items[at] = h->items[(at - 1) / 2];
        at = (at - 1) / 2;
    }
    h->items[at] = value;
}

static Candidate heap_pop(Heap *h) {
    Candidate smallest = h->items[0];
    Candidate tail = h->items[--h->count];
    size_t at = 0;
    while (at * 2 + 1 < h->count) {
        size_t child = at * 2 + 1;
        if (child + 1 < h->count && before(h->items[child + 1], h->items[child])) ++child;
        if (!before(h->items[child], tail)) break;
        h->items[at] = h->items[child];
        at = child;
    }
    h->items[at] = tail;
    return smallest;
}

static void consider(const Tokenizer *t, Heap *h, const Node *nodes, int left) {
    if (left < 0 || nodes[left].next < 0) return;
    int right = nodes[left].next;
    const Merge *rule = merge_entry(t, pair_id(nodes[left].token, nodes[right].token));
    if (rule->pair) heap_push(h, (Candidate){left, right, rule->rank, rule->token});
}

static void encode_piece(const Tokenizer *t, Text input, Tokens *out) {
    if (input.size > INT32_MAX / 3) fail("Tokenizer segment too large");
    char local[512];
    char *encoded = input.size * 2 <= sizeof local ? local : allocate(2, input.size);
    size_t length = 0;
    for (size_t i = 0; i < input.size; ++i) {
        Text byte = t->encoded[t->bytes[(uint8_t)input.data[i]]];
        memcpy(encoded + length, byte.data, byte.size);
        length += byte.size;
    }
    int direct = find_token(t, (Text){encoded, length});
    if (encoded != local) free(encoded);
    if (direct >= 0) {
        tokens_push(out, direct);
        return;
    }
    Node *nodes = allocate(input.size, sizeof *nodes);
    Heap heap = {.items = allocate(input.size * 3, sizeof(Candidate)), .capacity = input.size * 3};
    for (int i = 0; i < (int)input.size; ++i)
        nodes[i] = (Node){t->bytes[(uint8_t)input.data[i]], i - 1, i + 1 == (int)input.size ? -1 : i + 1};
    for (int i = 0; i + 1 < (int)input.size; ++i) consider(t, &heap, nodes, i);
    while (heap.count) {
        Candidate best = heap_pop(&heap);
        Node *left = &nodes[best.left], *right = &nodes[best.right];
        if (left->token < 0 || left->next != best.right) continue;
        const Merge *rule = merge_entry(t, pair_id(left->token, right->token));
        if (!rule->pair || rule->rank != best.rank) continue;
        left->token = best.replacement;
        left->next = right->next;
        if (right->next >= 0) nodes[right->next].prev = best.left;
        right->token = -1;
        consider(t, &heap, nodes, left->prev);
        consider(t, &heap, nodes, best.left);
    }
    for (int i = 0; i >= 0; i = nodes[i].next) tokens_push(out, nodes[i].token);
    free(heap.items);
    free(nodes);
}

void tokenizer_encode(Tokenizer *t, Text source, Tokens *out) {
    for (size_t at = 0; at < source.size;) {
        // An offset of zero validates the complete input. Later matches
        // start at already-validated codepoint boundaries.
        uint32_t flags = PCRE2_ANCHORED | (at ? PCRE2_NO_UTF_CHECK : 0);
        int status = pcre2_match(t->regex, (PCRE2_SPTR)source.data, source.size, at, flags, t->match, nullptr);
        if (status < 0) fail("Cannot tokenize UTF-8 at byte %zu (PCRE2 %d)", at, status);
        const PCRE2_SIZE *range = pcre2_get_ovector_pointer(t->match);
        if (range[0] != at || range[1] <= at) fail("Tokenizer stopped at byte %zu", at);
        encode_piece(t, (Text){source.data + at, range[1] - at}, out);
        at = range[1];
    }
}

static void qwen_chat(Tokenizer *t, Text prompt, bool thinking, Tokens *out, size_t *image_at) {
    if (pcre2_match(t->trim, (PCRE2_SPTR)prompt.data, prompt.size, 0, 0, t->match, nullptr) != 2)
        fail("Cannot format Qwen chat prompt as UTF-8");
    const PCRE2_SIZE *range = pcre2_get_ovector_pointer(t->match);
    Text content = {prompt.data + range[2], range[3] - range[2]};
    int start = special_id(t, "<|im_start|>");
    tokens_push(out, start);
    if (image_at) {
        tokenizer_encode(t, (Text){"user\n", sizeof("user\n") - 1}, out);
        tokens_push(out, special_id(t, "<|vision_start|>"));
        *image_at = out->count;
        tokens_push(out, special_id(t, "<|vision_end|>"));
        tokenizer_encode(t, content, out);
    } else {
        size_t size = sizeof("user\n") - 1 + content.size;
        char *user = allocate(size, 1);
        memcpy(user, "user\n", sizeof("user\n") - 1);
        memcpy(user + sizeof("user\n") - 1, content.data, content.size);
        tokenizer_encode(t, (Text){user, size}, out);
        free(user);
    }
    tokens_push(out, special_id(t, "<|im_end|>"));
    tokenizer_encode(t, (Text){"\n", 1}, out);
    tokens_push(out, start);
    tokenizer_encode(t, (Text){"assistant\n", sizeof("assistant\n") - 1}, out);
    tokens_push(out, special_id(t, "<think>"));
    tokenizer_encode(t, (Text){"\n\n", thinking ? 1 : 2}, out);
    if (!thinking) {
        tokens_push(out, special_id(t, "</think>"));
        tokenizer_encode(t, (Text){"\n\n", 2}, out);
    }
}

void tokenizer_chat(Tokenizer *t, Text prompt, const char *effort, Tokens *out) {
    if (t->qwen35) {
        qwen_chat(t, prompt, strcmp(effort, "0") != 0, out, nullptr);
        return;
    }
    const char *end = "<|end_message|>";
    const char *text = "<|content_text|>";
    tokens_push(out, special_id(t, "<|message_system|>"));
    tokens_push(out, special_id(t, text));
    char setting[64];
    snprintf(setting, sizeof setting, "Thinking effort level: %s", effort);
    tokenizer_encode(t, (Text){setting, strlen(setting)}, out);
    tokens_push(out, special_id(t, end));
    tokens_push(out, special_id(t, "<|message_user|>"));
    tokens_push(out, special_id(t, text));
    tokenizer_encode(t, prompt, out);
    tokens_push(out, special_id(t, end));
}

size_t tokenizer_image_chat(Tokenizer *t, Text prompt, const char *effort, Tokens *out) {
    if (!t->qwen35) fail("Image prompts require the Qwen tokenizer");
    size_t image_at;
    qwen_chat(t, prompt, strcmp(effort, "0") != 0, out, &image_at);
    return image_at;
}

Text tokenizer_piece(const Tokenizer *t, int token, bool special) {
    if (token < 0 || (size_t)token >= t->size) return (Text){};
    if (t->decoded[token].data) return t->decoded[token];
    return special ? t->encoded[token] : (Text){};
}

bool tokenizer_stop(const Tokenizer *t, int token) {
    for (size_t i = 0; i < sizeof t->stops / sizeof *t->stops; ++i)
        if (token >= 0 && token == t->stops[i]) return true;
    return false;
}
