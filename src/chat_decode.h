#ifndef INK_CHAT_DECODE_H
#define INK_CHAT_DECODE_H

#include "api.h"

typedef struct {
    GString *pending;
    const char *stop;
    enum { DECODE_TEXT, DECODE_THINKING, DECODE_HEADER, DECODE_TOOL, DECODE_BETWEEN } state;
} ChatDecode;

bool chat_decode_token(ChatDecode *d, const Tokenizer *t, ApiReply *reply,
                       const ApiRequest *request, int token);
bool chat_decode_finish(ChatDecode *d, ApiReply *reply, bool length);

#endif
