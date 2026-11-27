#ifndef INK_GGUF_H
#define INK_GGUF_H
#include "common.h"

typedef struct { const char *data; size_t size; } Text;
typedef struct { Text name; uint32_t type; size_t offset; } GgufField;
typedef struct {
    Text name;
    uint64_t shape[4];
    unsigned rank, type;
    size_t offset, row_bytes, bytes;
    const uint8_t *data;
} Tensor;
typedef struct {
    const uint8_t *data;
    size_t size;
    GgufField *fields;
    size_t field_count;
    Tensor *tensors;
    size_t tensor_count;
} Gguf;
typedef struct {
    const Gguf *model;
    size_t cursor, count;
    unsigned type;
} GgufArray;

Gguf gguf_open(const char *path);
void gguf_close(Gguf *g);
const Tensor *gguf_tensor(const Gguf *g, const char *name);
const Tensor *gguf_find_tensor(const Gguf *g, const char *name);
uint32_t gguf_u32(const Gguf *g, const char *name);
float gguf_f32(const Gguf *g, const char *name);
bool gguf_bool(const Gguf *g, const char *name);
Text gguf_text(const Gguf *g, const char *name);
GgufArray gguf_array(const Gguf *g, const char *name, unsigned type);
Text gguf_array_text(GgufArray *a);
uint32_t gguf_array_u32(GgufArray *a);
float gguf_array_f32(GgufArray *a);
bool gguf_array_bool(GgufArray *a);
bool text_equal(Text text, const char *str);
#endif
