#include "tui.h"
#include "telemetry.h"

#include <curses.h>
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <locale.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <wchar.h>

enum { history_size = 48, diagnostic_count = 16, diagnostic_length = 512 };
enum { CPU, RAM, GPU, VRAM, PREFILL, DECODE, metric_count };
enum { RADEON = 1, HOST, READY, WARNING, color_count };

typedef struct {
    int y, x, height, width;
} Panel;

typedef struct {
    int tokens;
    double seconds, request_avg, inference_avg;
} Timing;

typedef struct {
    char text[diagnostic_length];
    TuiSeverity severity;
} Diagnostic;

typedef struct {
    char *interface;
    int port;
} Listener;

struct Tui {
    SCREEN *screen;
    Telemetry stats;
    double last_frame, last_sample;
    double history[history_size][metric_count];
    unsigned samples, next_sample;
    Timing timing[2];
    char status[128], phase[128];
    int context, position, batch, device_tokens;
    bool q8, running;
    Listener *listeners;
    size_t listener_count;
    uint64_t served;
    unsigned queued;
    Diagnostic diagnostics[diagnostic_count];
    unsigned logs, next_log;
    char stderr_line[diagnostic_length];
    size_t stderr_length;
    int stderr_fd, stderr_read;
    struct sigaction old_interrupt;
    bool owns_interrupt;
};

static Tui *active;
static volatile sig_atomic_t interrupted;
static attr_t palette[color_count];

static void interrupt(int signal_number) {
    (void)signal_number;
    interrupted = 1;
}

static void init_palette(void) {
    if (!has_colors() || start_color() == ERR)
        return;
    short background = use_default_colors() == OK ? -1 : COLOR_BLACK;
    const short colors[color_count] = {
        [RADEON] = COLOR_RED, [HOST] = COLOR_CYAN, [READY] = COLOR_GREEN, [WARNING] = COLOR_YELLOW,
    };
    for (short pair = RADEON; pair < color_count; ++pair)
        if (init_pair(pair, colors[pair], background) == OK)
            palette[pair] = COLOR_PAIR(pair);
}

static void panel_border(Panel p, const char *title) {
    attron(palette[RADEON]);
    mvhline(p.y, p.x + 1, ACS_HLINE, p.width - 2);
    mvhline(p.y + p.height - 1, p.x + 1, ACS_HLINE, p.width - 2);
    mvvline(p.y + 1, p.x, ACS_VLINE, p.height - 2);
    mvvline(p.y + 1, p.x + p.width - 1, ACS_VLINE, p.height - 2);
    mvaddch(p.y, p.x, ACS_ULCORNER);
    mvaddch(p.y, p.x + p.width - 1, ACS_URCORNER);
    mvaddch(p.y + p.height - 1, p.x, ACS_LLCORNER);
    mvaddch(p.y + p.height - 1, p.x + p.width - 1, ACS_LRCORNER);
    attroff(palette[RADEON]);
    attron(A_BOLD);
    mvaddnstr(p.y, p.x + 2, title, p.width - 4);
    attroff(A_BOLD);
}

static __attribute__((format(printf, 3, 4))) void panel_line(Panel p, int row, const char *format, ...) {
    if (row >= p.height - 1)
        return;
    char line[diagnostic_length];
    va_list args;
    va_start(args, format);
    vsnprintf(line, sizeof line, format, args);
    va_end(args);
    mvaddnstr(p.y + row, p.x + 2, line, p.width - 4);
}

static void log_message(Tui *tui, const char *message, TuiSeverity severity) {
    if (!*message)
        return;
    Diagnostic *log = &tui->diagnostics[tui->next_log];
    size_t length = strnlen(message, sizeof log->text - 1);
    for (size_t i = 0; i < length; ++i) {
        unsigned char c = message[i];
        log->text[i] = c < 32 || c == 127 ? ' ' : c;
    }
    log->text[length] = '\0';
    log->severity = severity;
    tui->next_log = (tui->next_log + 1) % diagnostic_count;
    if (tui->logs < diagnostic_count)
        ++tui->logs;
}

static void drain_stderr(Tui *tui) {
    if (tui->stderr_read < 0)
        return;
    char buf[1024];
    for (int i = 0; i < 16; ++i) {
        ssize_t bytes = read(tui->stderr_read, buf, sizeof buf);
        if (bytes <= 0)
            break;
        for (ssize_t j = 0; j < bytes; ++j) {
            if (buf[j] == '\n') {
                tui->stderr_line[tui->stderr_length] = '\0';
                log_message(tui, tui->stderr_line, TUI_NOTICE);
                tui->stderr_length = 0;
            } else if (tui->stderr_length < sizeof tui->stderr_line - 1) {
                tui->stderr_line[tui->stderr_length++] = buf[j];
            }
        }
    }
}

void tui_diagnostic(Tui *tui, TuiSeverity severity, const char *format, ...) {
    const char *levels[] = {[TUI_NOTICE] = "Notice", [TUI_WARNING] = "Warning", [TUI_ERROR] = "Error"};
    char message[diagnostic_length];
    snprintf(message, sizeof message, "%s: ", levels[severity]);
    size_t prefix = strlen(message);
    va_list args;
    va_start(args, format);
    vsnprintf(message + prefix, sizeof message - prefix, format, args);
    va_end(args);
    if (tui)
        log_message(tui, message, severity);
    if (!tui || tui->stderr_fd < 0)
        fprintf(stderr, "%s\n", message);
}

static void draw_diagnostics(Tui *tui, Panel p) {
    panel_border(p, " Diagnostics ");
    if (!tui->logs) {
        panel_line(p, 1, "No diagnostics");
        return;
    }

    int row = 1;
    for (int severity = TUI_ERROR; severity >= TUI_NOTICE && row < p.height - 1; --severity) {
        attr_t style = 0;
        if (severity == TUI_ERROR)
            style = A_BOLD | palette[RADEON];
        else if (severity == TUI_WARNING)
            style = A_BOLD | palette[WARNING];
        attron(style);
        for (unsigned i = 0; i < tui->logs && row < p.height - 1; ++i) {
            unsigned age = (tui->next_log + diagnostic_count - 1 - i) % diagnostic_count;
            const Diagnostic *log = &tui->diagnostics[age];
            if (log->severity != (TuiSeverity)severity)
                continue;
            const char *line = log->text;
            while (*line && row < p.height - 1) {
                int length = (int)strnlen(line, p.width - 4);
                if (line[length]) {
                    int split = length;
                    while (split > 0 && ((unsigned char)line[split] & 0xc0) == 0x80)
                        --split;
                    if (split > 0) {
                        length = split;
                        while (split > length / 2 && line[split] != ' ')
                            --split;
                        if (line[split] == ' ')
                            length = split;
                    }
                }
                panel_line(p, row++, "%.*s", length, line);
                line += length;
                while (*line == ' ')
                    ++line;
            }
        }
        attroff(style);
    }
}

static void sample(Tui *tui, double now) {
    Telemetry *s = &tui->stats;
    telemetry_sample(s);
    double *values = tui->history[tui->next_sample];
    values[CPU] = s->cpu;
    values[RAM] = s->ram_total > 0 ? s->ram_used / s->ram_total * 100 : NAN;
    values[GPU] = s->gpu;
    values[VRAM] = s->vram_total > 0 ? s->vram_used / s->vram_total * 100 : NAN;
    for (int phase = TUI_PREFILL; phase <= TUI_DECODE; ++phase) {
        Timing *t = &tui->timing[phase];
        values[PREFILL + phase] = t->seconds > 0 ? t->tokens / t->seconds : NAN;
        t->tokens = 0;
        t->seconds = 0;
    }
    tui->next_sample = (tui->next_sample + 1) % history_size;
    if (tui->samples < history_size)
        ++tui->samples;
    tui->last_sample = now;
}

static double reading(const Tui *tui, int age, int metric) {
    if ((unsigned)age >= tui->samples)
        return NAN;
    return tui->history[(tui->next_sample + history_size - 1 - age) % history_size][metric];
}

static void graph(const Tui *tui, Panel p, int row, int offset, int metric) {
    const wchar_t bars[] = L"·▁▂▃▄▅▆▇█";
    wchar_t cells[history_size + 1];
    int width = p.width - 4 - offset;
    if (width < 1)
        return;
    if (width > history_size)
        width = history_size;
    double scale = 100;
    if (metric >= PREFILL) {
        scale = 1;
        for (int age = 0; age < width; ++age)
            scale = fmax(scale, reading(tui, age, metric));
    }
    for (int i = 0; i < width; ++i) {
        double value = reading(tui, width - 1 - i, metric);
        cells[i] = isfinite(value) ? bars[(int)ceil(fmin(fmax(value, 0) / scale, 1) * 8)] : L' ';
    }
    cells[width] = L'\0';
    attr_t style = palette[metric == CPU || metric == RAM || metric == PREFILL ? HOST : RADEON];
    attron(style);
    mvaddnwstr(p.y + row, p.x + 2 + offset, cells, width);
    attroff(style);
}

static void draw_hardware(Tui *tui, Panel p) {
    panel_border(p, " Hardware ");
    const char *labels[] = {"CPU", "RAM", "GPU", "VRAM"};
    for (int metric = CPU; metric <= VRAM; ++metric) {
        char value[24] = "n/a";
        if (isfinite(reading(tui, 0, metric))) {
            if (metric == RAM)
                snprintf(value, sizeof value, "%.1f/%.1f GiB", tui->stats.ram_used, tui->stats.ram_total);
            else if (metric == VRAM)
                snprintf(value, sizeof value, "%.1f/%.1f GiB", tui->stats.vram_used, tui->stats.vram_total);
            else
                snprintf(value, sizeof value, "%.0f%%", reading(tui, 0, metric));
        }
        panel_line(p, metric + 1, "%-4s %s", labels[metric], value);
        int end = 6 + (int)strlen(value);
        graph(tui, p, metric + 1, end > 22 ? end : 22, metric);
    }
}

static void format_rate(char *value, size_t size, double rate) {
    if (isfinite(rate))
        snprintf(value, size, "%.1f", rate);
    else
        snprintf(value, size, "n/a");
}

static void draw_rates(Tui *tui, Panel p) {
    panel_border(p, " Throughput (tokens/s) ");
    attron(A_BOLD);
    panel_line(p, 1, "          Recent  Req avg  Infer avg%s", p.width >= 47 ? " History" : "");
    attroff(A_BOLD);
    for (int phase = TUI_PREFILL; phase <= TUI_DECODE; ++phase) {
        Timing t = tui->timing[phase];
        char recent[24], request[24], inference[24];
        format_rate(recent, sizeof recent, reading(tui, 0, PREFILL + phase));
        format_rate(request, sizeof request, t.request_avg);
        format_rate(inference, sizeof inference, t.inference_avg);
        panel_line(p, phase + 2, "%-8s %7s %8s %10s",
                   phase == TUI_PREFILL ? "Prefill" : "Decode", recent, request, inference);
        graph(tui, p, phase + 2, 36, PREFILL + phase);
    }
}

static void draw_overview(Tui *tui, Panel p) {
    panel_border(p, " InkDNA ");
    attr_t status = A_BOLD | palette[!strcmp(tui->status, "Ready") ? READY : HOST];
    attron(status);
    panel_line(p, 1, "Server  %s", tui->status);
    attroff(status);
    panel_line(p, 2, "Model   Inkling 2 Mini");
    const char *counts = p.width >= 38 ? "Active %d  Queued %u  Completed %llu" : "Active %d  Q %u  Done %llu";
    panel_line(p, 3, counts, tui->running, tui->queued, (unsigned long long)tui->served);
    size_t visible = (size_t)(p.height > 5 ? p.height - 5 : 0);
    for (size_t i = 0; i < tui->listener_count && i < visible; ++i) {
        if (i && i == visible - 1 && visible < tui->listener_count)
            panel_line(p, (int)i + 4, "+%zu listening interfaces", tui->listener_count - i);
        else
            panel_line(p, (int)i + 4, "Listening on %s, port %d",
                       tui->listeners[i].interface, tui->listeners[i].port);
    }
}

static void draw_inference(Tui *tui, Panel p) {
    panel_border(p, " Inference ");
    attr_t phase_style = tui->running ? A_BOLD | palette[!strncmp(tui->phase, "Decode", 6) ? RADEON : HOST] : 0;
    attron(phase_style);
    panel_line(p, 1, "%s", tui->phase[0] ? tui->phase : "Idle");
    attroff(phase_style);
    if (!tui->context) {
        panel_line(p, 2, "Waiting for engine");
        return;
    }
    panel_line(p, 2, "Context %d / %d  |  Prefill batch %d", tui->position, tui->context, tui->batch);
    const char *precision = tui->q8 ? "Q8_0" : "FP32";
    int host = tui->context - tui->device_tokens;
    const char *sliding = "Sliding FP32 in VRAM";
    char global[100];
    if (host && tui->device_tokens)
        snprintf(global, sizeof global, "Global %s: %d VRAM + %d host", precision, tui->device_tokens, host);
    else
        snprintf(global, sizeof global, "Global %s in %s", precision, host ? "mapped host" : "VRAM");
    if (p.height == 5)
        panel_line(p, 3, "KV  %s  |  %s", global, sliding);
    else {
        panel_line(p, 3, "KV  %s", global);
        panel_line(p, 4, "%s", sliding);
    }
}

static void render(Tui *tui, bool force) {
    if (interrupted)
        exit(130);
    // Reading input lets ncurses apply pending SIGWINCH events.
    if (getch() == KEY_RESIZE)
        force = true;
    double now = monotonic_seconds();
    if (!force && now - tui->last_frame < 0.08)
        return;
    tui->last_frame = now;
    drain_stderr(tui);
    if (now - tui->last_sample >= 0.5)
        sample(tui, now);

    int rows, cols;
    getmaxyx(stdscr, rows, cols);
    erase();
    if (rows < 5 || cols < 22) {
        mvaddnstr(0, 0, "InkDNA", cols);
        refresh();
        return;
    }

    bool wide = cols >= 76;
    int inference = wide ? 5 : 6;
    int stats = wide ? 6 : 11;
    int available = rows - 1;
    int listeners = (int)tui->listener_count;
    int room = available - 5 - inference - stats - 3;
    if (room < 1)
        room = 1;
    if (listeners > room)
        listeners = room;
    if (5 + listeners > available)
        listeners = available > 5 ? available - 5 : 0;
    int y = 5 + listeners;
    draw_overview(tui, (Panel){0, 0, y, cols});
    if (available - y >= inference + 3) {
        draw_inference(tui, (Panel){y, 0, inference, cols});
        y += inference;
    }
    if (available - y >= 6 + 3) {
        if (wide) {
            int split = cols * 2 / 5;
            draw_hardware(tui, (Panel){y, 0, 6, split});
            draw_rates(tui, (Panel){y, split, 6, cols - split});
            y += 6;
        } else {
            draw_hardware(tui, (Panel){y, 0, 6, cols});
            y += 6;
            if (cols >= 40 && available - y >= 5 + 3) {
                draw_rates(tui, (Panel){y, 0, 5, cols});
                y += 5;
            }
        }
    }
    if (available - y >= 3)
        draw_diagnostics(tui, (Panel){y, 0, available - y, cols});
    if (rows > y)
        mvaddnstr(rows - 1, 1, "Ctrl+C stop server", cols - 2);
    refresh();
}

static void close_terminal(bool failed) {
    Tui *tui = active;
    if (!tui)
        return;
    active = nullptr;
    fail_cleanup(nullptr);
    if (tui->owns_interrupt)
        sigaction(SIGINT, &tui->old_interrupt, nullptr);
    endwin();
    delscreen(tui->screen);
    if (tui->stderr_fd >= 0) {
        dup2(tui->stderr_fd, STDERR_FILENO);
        close(tui->stderr_fd);
        drain_stderr(tui);
        close(tui->stderr_read);
        if (failed) {
            tui->stderr_line[tui->stderr_length] = '\0';
            log_message(tui, tui->stderr_line, TUI_NOTICE);
            for (unsigned i = 0; i < tui->logs; ++i) {
                unsigned index = (tui->next_log + diagnostic_count - tui->logs + i) % diagnostic_count;
                fprintf(stderr, "%s\n", tui->diagnostics[index].text);
            }
        }
    }
    for (size_t i = 0; i < tui->listener_count; ++i)
        free(tui->listeners[i].interface);
    free(tui->listeners);
    free(tui);
}

void tui_close(void) {
    close_terminal(false);
}

static void tui_failure(void) {
    close_terminal(true);
}

static void capture_stderr(Tui *tui) {
    if (!isatty(STDERR_FILENO))
        return;
    int pipe_fds[2];
    // Leave room for library diagnostics without blocking inference on a full pipe.
    if (pipe2(pipe_fds, O_CLOEXEC | O_NONBLOCK) < 0)
        fail("Cannot open terminal diagnostic pipe");
    int saved = fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 3);
    if (saved < 0 || dup2(pipe_fds[1], STDERR_FILENO) < 0) {
        if (saved >= 0)
            close(saved);
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        fail("Cannot capture terminal diagnostics");
    }
    close(pipe_fds[1]);
    tui->stderr_fd = saved;
    tui->stderr_read = pipe_fds[0];
}

Tui *tui_open(void) {
    setlocale(LC_CTYPE, "");
    if (MB_CUR_MAX == 1)
        setlocale(LC_CTYPE, "C.UTF-8");
    Tui *tui = allocate(1, sizeof *tui);
    tui->stderr_fd = tui->stderr_read = -1;
    tui->screen = newterm(nullptr, stdout, stdin);
    if (!tui->screen)
        fail("Cannot initialize the terminal. Set TERM or run with stdout redirected");
    active = tui;
    fail_cleanup(tui_failure);
    if (atexit(tui_close))
        fail("Cannot register terminal cleanup");

    cbreak();
    noecho();
    keypad(stdscr, true);
    wtimeout(stdscr, 0);
    curs_set(0);
    leaveok(stdscr, true);
    init_palette();
    struct sigaction action = {.sa_handler = interrupt};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &tui->old_interrupt))
        fail("Cannot configure terminal interrupt");
    tui->owns_interrupt = true;
    capture_stderr(tui);
    telemetry_find_gpu(&tui->stats, nullptr);
    tui_begin_request(tui);
    return tui;
}

void tui_status(Tui *tui, const char *status) {
    snprintf(tui->status, sizeof tui->status, "%s", status);
    render(tui, true);
}

void tui_inference(Tui *tui, const char *phase, int count, int total, int position) {
    bool changed = strncmp(tui->phase, phase, strlen(phase)) != 0;
    if (total)
        snprintf(tui->phase, sizeof tui->phase, "%s  %d / %d tokens", phase, count, total);
    else
        snprintf(tui->phase, sizeof tui->phase, "%s", phase);
    tui->position = position;
    render(tui, changed);
}

void tui_configure(Tui *tui, int context, int batch, bool q8, int device_tokens) {
    tui->context = context;
    tui->batch = batch;
    tui->q8 = q8;
    tui->device_tokens = device_tokens;
}

bool tui_download(void *context, const char *phase, uint64_t received, uint64_t total) {
    Tui *tui = context;
    if (interrupted)
        return false;
    bool changed = strncmp(tui->status, phase, strlen(phase)) != 0;
    if (total)
        snprintf(tui->status, sizeof tui->status, "%s  %.1f%%  %.2f / %.2f GiB",
                 phase, 100. * received / total, received / 0x1p30, total / 0x1p30);
    else
        snprintf(tui->status, sizeof tui->status, "%s", phase);
    render(tui, changed);
    return true;
}

void tui_begin_request(Tui *tui) {
    for (int phase = TUI_PREFILL; phase <= TUI_DECODE; ++phase)
        tui->timing[phase].request_avg = tui->timing[phase].inference_avg = NAN;
}

void tui_work(Tui *tui, TuiPhase phase, int tokens, double seconds, double request_avg,
              double inference_avg) {
    Timing *t = &tui->timing[phase];
    t->tokens += tokens;
    t->seconds += seconds;
    t->request_avg = request_avg;
    t->inference_avg = inference_avg;
}

void tui_gpu_ready(Tui *tui) {
    int device;
    char address[32];
    if (hipGetDevice(&device) == hipSuccess &&
        hipDeviceGetPCIBusId(address, sizeof address, device) == hipSuccess)
        telemetry_find_gpu(&tui->stats, address);
    tui->last_sample = 0;
}

void tui_listener(Tui *tui, const char *interface, int port) {
    for (size_t i = 0; i < tui->listener_count; ++i)
        if (tui->listeners[i].port == port && !strcmp(tui->listeners[i].interface, interface))
            return;
    size_t count = tui->listener_count + 1;
    Listener *listeners = realloc(tui->listeners, count * sizeof *listeners);
    if (!listeners)
        fail("Cannot allocate listener display");
    tui->listeners = listeners;
    char *name = strdup(interface);
    if (!name)
        fail("Cannot copy listener interface");
    listeners[tui->listener_count] = (Listener){name, port};
    tui->listener_count = count;
}

void tui_requests(Tui *tui, uint64_t served, unsigned queued, bool running) {
    tui->served = served;
    tui->queued = queued;
    tui->running = running;
}

void tui_refresh(Tui *tui) {
    render(tui, false);
}
