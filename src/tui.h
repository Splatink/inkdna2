#ifndef INK_TUI_H
#define INK_TUI_H

#include "common.h"

typedef struct Tui Tui;

Tui *tui_open(void);
void tui_close(void);
void tui_status(Tui *tui, const char *phase, int count, int total);
void tui_rates(Tui *tui, double request_prompt, double request_generation,
               double inference_prompt, double inference_decode);
void tui_listener(Tui *tui, const char *address);
void tui_requests(Tui *tui, uint64_t served, unsigned queued);
void tui_gpu_ready(Tui *tui);
bool tui_download(void *tui, const char *phase, uint64_t received, uint64_t total);

#endif
