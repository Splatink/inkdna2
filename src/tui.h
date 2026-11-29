#ifndef INK_TUI_H
#define INK_TUI_H

#include "common.h"

typedef struct Tui Tui;

typedef enum { TUI_PREFILL, TUI_DECODE } TuiPhase;
typedef enum { TUI_NOTICE, TUI_WARNING, TUI_ERROR } TuiSeverity;

Tui *tui_open(void);
void tui_close(void);
void tui_status(Tui *tui, const char *status);
void tui_inference(Tui *tui, const char *phase, int count, int total, int position);
void tui_configure(Tui *tui, int context, int batch, bool q8, int device_tokens);
void tui_begin_request(Tui *tui);
void tui_work(Tui *tui, TuiPhase phase, int tokens, double seconds, double request_avg,
              double inference_avg);
void tui_listener(Tui *tui, const char *interface, int port);
void tui_requests(Tui *tui, uint64_t served, unsigned queued, bool running);
void tui_refresh(Tui *tui);
void tui_diagnostic(Tui *tui, TuiSeverity severity, const char *format, ...)
    __attribute__((format(printf, 3, 4)));
void tui_gpu_ready(Tui *tui);
bool tui_download(void *tui, const char *phase, uint64_t received, uint64_t total);

#endif
