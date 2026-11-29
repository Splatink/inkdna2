#ifndef INK_SERVER_H
#define INK_SERVER_H

#include "engine.h"
#include "tokenizer.h"
#include "tui.h"

typedef struct {
    EngineOptions engine;
    const char *effort;
    int max_tokens;
    float temperature;
    unsigned seed;
    bool localhost_only;
} ServerOptions;

void server_run(const Gguf *model, Tokenizer *tokenizer, Tui *tui, ServerOptions options);

#endif
