#ifndef INK_TUI_H
#define INK_TUI_H

#include "gguf.h"

typedef struct Tui Tui;

Tui *tui_open(void);
void tui_close(void);
Text tui_read_prompt(Tui *tui);
void tui_status(Tui *tui, const char *phase, int count, int total);
void tui_rates(Tui *tui, double prefill, double decode);
void tui_output(Tui *tui, Text text);
void tui_gpu_ready(Tui *tui);
bool tui_download(void *tui, const char *phase, uint64_t received, uint64_t total);

#endif
