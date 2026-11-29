#include "gguf.h"

#include <fcntl.h>
#include <stdbit.h>
#include <stdckdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    unsigned entries, bytes;
} Layout;

static const Layout layouts[] = {
    [0] = {1, 4},      // F32
    [8] = {32, 34},    // Q8_0
    [12] = {256, 144}, // Q4_K
    [13] = {256, 176}, // Q5_K
    [14] = {256, 210}, // Q6_K
    [16] = {256, 66},  // IQ2_XXS
    [17] = {256, 74},  // IQ2_XS
    [18] = {256, 98},  // IQ3_XXS
    [19] = {256, 50},  // IQ1_S
    [20] = {32, 18},   // IQ4_NL
    [21] = {256, 110}, // IQ3_S
    [22] = {256, 82},  // IQ2_S
    [23] = {256, 136}, // IQ4_XS
    [30] = {1, 2},     // BF16
    [39] = {32, 17},   // MXFP4
    [40] = {64, 36},   // NVFP4
    [42] = {64, 18},   // Q2_0
};

static const uint8_t *take(const Gguf *g, size_t *cursor, size_t bytes) {
    if (*cursor > g->size || bytes > g->size - *cursor)
        fail("Truncated GGUF");
    const uint8_t *p = g->data + *cursor;
    *cursor += bytes;
    return p;
}

static uint64_t u64(const Gguf *g, size_t *cursor) {
    uint64_t value;
    memcpy(&value, take(g, cursor, sizeof value), sizeof value);
    return value;
}

static uint32_t u32(const Gguf *g, size_t *cursor) {
    uint32_t value;
    memcpy(&value, take(g, cursor, sizeof value), sizeof value);
    return value;
}

static Text read_text(const Gguf *g, size_t *cursor) {
    size_t size = u64(g, cursor);
    return (Text){(const char *)take(g, cursor, size), size};
}

bool text_equal(Text text, const char *str) {
    return strlen(str) == text.size && memcmp(text.data, str, text.size) == 0;
}

static size_t checked_product(size_t a, size_t b) {
    size_t result;
    if (ckd_mul(&result, a, b))
        fail("GGUF size overflow");
    return result;
}

static void skip(const Gguf *g, size_t *cursor, unsigned type) {
    static const size_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type >= sizeof widths / sizeof *widths)
        fail("Invalid GGUF metadata type");
    if (type == 8) {
        read_text(g, cursor);
    } else if (type == 9) {
        unsigned inner_type = u32(g, cursor);
        size_t count = u64(g, cursor);
        if (inner_type >= sizeof widths / sizeof *widths || inner_type == 9)
            fail("Unsupported GGUF array type");
        if (inner_type == 8) {
            for (size_t i = 0; i < count; ++i)
                read_text(g, cursor);
        } else {
            take(g, cursor, checked_product(count, widths[inner_type]));
        }
    } else {
        take(g, cursor, widths[type]);
    }
}

static const GgufField *find_field(const Gguf *g, const char *name) {
    for (size_t i = 0; i < g->field_count; ++i)
        if (text_equal(g->fields[i].name, name))
            return &g->fields[i];
    return nullptr;
}

static size_t field(const Gguf *g, const char *name, unsigned type) {
    const GgufField *entry = find_field(g, name);
    if (!entry || entry->type != type)
        fail("Unsupported metadata field %s", name);
    return entry->offset;
}

Gguf gguf_open(const char *path) {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
                  "GGUF loader requires a little-endian host");
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        fail("Cannot open model %s", path);
    struct stat st;
    if (fstat(fd, &st) || st.st_size <= 0)
        fail("Cannot determine GGUF size");
    Gguf g = {.size = st.st_size};
    g.data = mmap(nullptr, g.size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g.data == MAP_FAILED)
        fail("Cannot map GGUF %s", path);
    size_t cursor = 0;
    if (u32(&g, &cursor) != 0x46554747 || u32(&g, &cursor) != 3)
        fail("Expected GGUF v3");
    g.tensor_count = u64(&g, &cursor);
    g.field_count = u64(&g, &cursor);
    if (g.tensor_count > g.size / 32 || g.field_count > g.size / 12)
        fail("Invalid GGUF header counts");
    g.fields = allocate(g.field_count, sizeof *g.fields);
    g.tensors = allocate(g.tensor_count, sizeof *g.tensors);
    for (size_t i = 0; i < g.field_count; ++i) {
        Text name = read_text(&g, &cursor);
        unsigned type = u32(&g, &cursor);
        g.fields[i] = (GgufField){name, type, cursor};
        skip(&g, &cursor, type);
    }
    for (size_t i = 0; i < g.tensor_count; ++i) {
        Tensor *t = &g.tensors[i];
        t->name = read_text(&g, &cursor);
        t->rank = u32(&g, &cursor);
        if (!t->rank || t->rank > 4)
            fail("Invalid GGUF tensor rank");
        for (unsigned d = 0; d < t->rank; ++d) {
            t->shape[d] = u64(&g, &cursor);
            if (!t->shape[d])
                fail("Invalid GGUF tensor dimension");
        }
        t->type = u32(&g, &cursor);
        t->offset = u64(&g, &cursor);
        if (t->type >= sizeof layouts / sizeof *layouts || !layouts[t->type].entries)
            fail("Unsupported GGUF tensor type %u", t->type);
        Layout l = layouts[t->type];
        if (t->shape[0] % l.entries)
            fail("Invalid GGUF tensor row");
        t->row_bytes = checked_product(t->shape[0] / l.entries, l.bytes);
        t->bytes = t->row_bytes;
        for (unsigned d = 1; d < t->rank; ++d)
            t->bytes = checked_product(t->bytes, t->shape[d]);
    }
    size_t alignment = find_field(&g, "general.alignment") ? gguf_u32(&g, "general.alignment") : 32;
    size_t aligned;
    if (!stdc_has_single_bit(alignment) || ckd_add(&aligned, cursor, alignment - 1))
        fail("Invalid GGUF alignment");
    size_t start = aligned & ~(alignment - 1);
    if (start > g.size)
        fail("Invalid GGUF data offset");
    for (size_t i = 0; i < g.tensor_count; ++i) {
        Tensor *t = &g.tensors[i];
        if (t->offset > g.size - start)
            fail("Invalid GGUF tensor offset");
        size_t at = start + t->offset;
        t->data = take(&g, &at, t->bytes);
    }
    return g;
}

void gguf_close(Gguf *g) {
    munmap((void *)g->data, g->size);
    free(g->tensors);
    free(g->fields);
    *g = (Gguf){};
}

const Tensor *gguf_find_tensor(const Gguf *g, const char *name) {
    for (size_t i = 0; i < g->tensor_count; ++i)
        if (text_equal(g->tensors[i].name, name))
            return &g->tensors[i];
    return nullptr;
}

const Tensor *gguf_tensor(const Gguf *g, const char *name) {
    const Tensor *t = gguf_find_tensor(g, name);
    if (!t)
        fail("Missing tensor %s", name);
    return t;
}

uint32_t gguf_u32(const Gguf *g, const char *name) {
    size_t at = field(g, name, 4);
    return u32(g, &at);
}

float gguf_f32(const Gguf *g, const char *name) {
    size_t at = field(g, name, 6);
    float value;
    memcpy(&value, take(g, &at, sizeof value), sizeof value);
    return value;
}

bool gguf_bool(const Gguf *g, const char *name) {
    size_t at = field(g, name, 7);
    return *take(g, &at, 1) != 0;
}

Text gguf_text(const Gguf *g, const char *name) {
    size_t at = field(g, name, 8);
    return read_text(g, &at);
}

GgufArray gguf_array(const Gguf *g, const char *name, unsigned type) {
    size_t at = field(g, name, 9);
    if (u32(g, &at) != type)
        fail("Unsupported GGUF array element type for %s", name);
    size_t count = u64(g, &at);
    return (GgufArray){g, at, count, type};
}

static void take_element(GgufArray *a, unsigned type) {
    if (a->type != type || !a->count)
        fail("Invalid GGUF array access");
    --a->count;
}

Text gguf_array_text(GgufArray *a) {
    take_element(a, 8);
    return read_text(a->model, &a->cursor);
}

uint32_t gguf_array_u32(GgufArray *a) {
    take_element(a, 5);
    return u32(a->model, &a->cursor);
}

bool gguf_array_bool(GgufArray *a) {
    take_element(a, 7);
    return *take(a->model, &a->cursor, 1) != 0;
}
