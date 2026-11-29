#include "tui.h"
#include "telemetry.h"

#include <curses.h>
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <locale.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct Tui {
    SCREEN *screen;
    Telemetry stats;
    double last_frame, last_sample;
    double request_prompt, request_generation, inference_prompt, inference_decode;
    char status[128];
    char **listeners;
    size_t listener_count;
    uint64_t served;
    unsigned queued;
    int stderr_fd;
    struct sigaction old_interrupt;
    bool owns_interrupt;
};

static Tui *active;
static volatile sig_atomic_t interrupted;

static void interrupt(int signal_number) {
    (void)signal_number;
    interrupted = 1;
}

static void percent(char *buf, size_t size, double value) {
    if (isfinite(value))
        snprintf(buf, size, "%3.0f%%", value);
    else
        snprintf(buf, size, "n/a");
}

static void memory(char *buf, size_t size, double used, double total) {
    if (isfinite(used) && isfinite(total))
        snprintf(buf, size, "%.1f / %.1f GiB", used, total);
    else
        snprintf(buf, size, "n/a");
}

static void rate(char *buf, size_t size, double value) {
    if (isfinite(value))
        snprintf(buf, size, "%.1f t/s", value);
    else
        snprintf(buf, size, "—");
}

static void render(Tui *tui, bool force) {
    double now = monotonic_seconds();
    if (!force && now - tui->last_frame < 0.08)
        return;
    tui->last_frame = now;
    if (now - tui->last_sample >= 0.5) {
        telemetry_sample(&tui->stats);
        tui->last_sample = now;
    }
    int rows, cols;
    getmaxyx(stdscr, rows, cols);
    erase();
    if (rows < 10 || cols < 24) {
        mvaddnstr(0, 0, "Enlarge the terminal", cols - 1);
        refresh();
        return;
    }
    char line[160], cpu[16], gpu[16], ram[40], vram[40], prefill[32], decode[32];
    percent(cpu, sizeof cpu, tui->stats.cpu);
    percent(gpu, sizeof gpu, tui->stats.gpu);
    memory(ram, sizeof ram, tui->stats.ram_used, tui->stats.ram_total);
    memory(vram, sizeof vram, tui->stats.vram_used, tui->stats.vram_total);
    attron(A_BOLD);
    mvaddnstr(0, 0, " InkDNA  /  Inkling 2 Mini", cols - 1);
    attroff(A_BOLD);
    mvaddnstr(1, 1, tui->status, cols - 2);
    rate(prefill, sizeof prefill, tui->request_prompt);
    rate(decode, sizeof decode, tui->request_generation);
    snprintf(line, sizeof line, "Request    Prompt %s   Generation %s", prefill, decode);
    mvaddnstr(2, 1, line, cols - 2);
    rate(prefill, sizeof prefill, tui->inference_prompt);
    rate(decode, sizeof decode, tui->inference_decode);
    snprintf(line, sizeof line, "Inference  Prompt %s   Decode %s", prefill, decode);
    mvaddnstr(3, 1, line, cols - 2);
    snprintf(line, sizeof line, "GPU %s   VRAM %s", gpu, vram);
    mvaddnstr(4, 1, line, cols - 2);
    snprintf(line, sizeof line, "CPU %s   RAM  %s", cpu, ram);
    mvaddnstr(5, 1, line, cols - 2);

    snprintf(line, sizeof line, "Requests completed %llu   |   Queued %u",
             (unsigned long long)tui->served, tui->queued);
    mvaddnstr(6, 1, line, cols - 2);
    mvaddnstr(7, 1, "OpenAI /v1  |  Anthropic /v1/messages", cols - 2);
    for (size_t i = 0; i < tui->listener_count && (int)i + 8 < rows - 1; ++i)
        mvaddnstr((int)i + 8, 1, tui->listeners[i], cols - 2);
    mvaddnstr(rows - 1, 1, "Ctrl+C stop server", cols - 2);
    refresh();
}

static void exit_if_interrupted(void) {
    if (interrupted)
        exit(130);
}

Tui *tui_open(void) {
    setlocale(LC_CTYPE, "");
    if (MB_CUR_MAX == 1)
        setlocale(LC_CTYPE, "C.UTF-8");
    Tui *tui = allocate(1, sizeof *tui);
    tui->screen = newterm(nullptr, stdout, stdin);
    if (!tui->screen)
        fail("Cannot initialize the terminal. Set TERM or run with stdout redirected");
    active = tui;
    tui->stderr_fd = -1;
    tui_rates(tui, NAN, NAN, NAN, NAN);
    fail_cleanup(tui_close);
    if (atexit(tui_close))
        fail("Cannot register terminal cleanup");

    cbreak();
    noecho();
    keypad(stdscr, true);
    curs_set(0);
    leaveok(stdscr, true);
    struct sigaction action = {.sa_handler = interrupt};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &tui->old_interrupt))
        fail("Cannot configure terminal interrupt");
    tui->owns_interrupt = true;
    if (isatty(STDERR_FILENO)) {
        int sink = open("/dev/null", O_WRONLY | O_CLOEXEC);
        tui->stderr_fd = fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 3);
        if (sink < 0 || tui->stderr_fd < 0 || dup2(sink, STDERR_FILENO) < 0)
            fail("Cannot reserve the terminal for the interface");
        close(sink);
    }
    telemetry_find_gpu(&tui->stats, nullptr);
    return tui;
}

void tui_close(void) {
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
    }
    for (size_t i = 0; i < tui->listener_count; ++i)
        free(tui->listeners[i]);
    free(tui->listeners);
    free(tui);
}

static void poll_resize(void) {
    // ncurses processes SIGWINCH when reading from the terminal.
    wtimeout(stdscr, 0);
    getch();
}

void tui_status(Tui *tui, const char *phase, int count, int total) {
    exit_if_interrupted();
    bool changed = strncmp(tui->status, phase, strlen(phase)) != 0;
    if (total)
        snprintf(tui->status, sizeof tui->status, "%s  %d / %d tokens", phase, count, total);
    else
        snprintf(tui->status, sizeof tui->status, "%s", phase);
    poll_resize();
    render(tui, changed);
}

bool tui_download(void *context, const char *phase, uint64_t received, uint64_t total) {
    Tui *tui = context;
    if (interrupted)
        return false;
    bool changed = strncmp(tui->status, phase, strlen(phase)) != 0;
    if (total)
        snprintf(tui->status, sizeof tui->status, "%s  %.1f%%   %.2f / %.2f GiB",
                 phase, 100. * received / total, received / 0x1p30, total / 0x1p30);
    else
        snprintf(tui->status, sizeof tui->status, "%s", phase);
    if (changed || monotonic_seconds() - tui->last_frame >= 0.08) {
        poll_resize();
        render(tui, changed);
    }
    return true;
}

void tui_rates(Tui *tui, double request_prompt, double request_generation,
               double inference_prompt, double inference_decode) {
    tui->request_prompt = request_prompt;
    tui->request_generation = request_generation;
    tui->inference_prompt = inference_prompt;
    tui->inference_decode = inference_decode;
}

void tui_gpu_ready(Tui *tui) {
    int device;
    char address[32];
    if (hipGetDevice(&device) == hipSuccess &&
        hipDeviceGetPCIBusId(address, sizeof address, device) == hipSuccess)
        telemetry_find_gpu(&tui->stats, address);
    tui->last_sample = 0;
}

void tui_listener(Tui *tui, const char *address) {
    size_t count = tui->listener_count + 1;
    char **listeners = realloc(tui->listeners, count * sizeof *listeners);
    if (!listeners)
        fail("Cannot allocate listener display");
    tui->listeners = listeners;
    listeners[tui->listener_count] = strdup(address);
    if (!listeners[tui->listener_count])
        fail("Cannot copy listener address");
    tui->listener_count = count;
}

void tui_requests(Tui *tui, uint64_t served, unsigned queued) {
    tui->served = served;
    tui->queued = queued;
    poll_resize();
    render(tui, false);
}
