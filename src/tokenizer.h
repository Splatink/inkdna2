#ifndef INK_TOKENIZER_H
#define INK_TOKENIZER_H
#include "gguf.h"

typedef struct Tokenizer Tokenizer;
typedef struct { int *data; size_t count, capacity; } Tokens;

Tokenizer *tokenizer_open(const Gguf *g);
void tokenizer_close(Tokenizer *t);
void tokens_push(Tokens *tokens, int token);
void tokenizer_encode(Tokenizer *t, Text source, Tokens *out);
void tokenizer_chat(Tokenizer *t, Text prompt, const char *effort, Tokens *out);
size_t tokenizer_image_chat(Tokenizer *t, Text prompt, const char *effort, Tokens *out);
Text tokenizer_piece(const Tokenizer *t, int token, bool special);
bool tokenizer_stop(const Tokenizer *t, int token);
#endif
