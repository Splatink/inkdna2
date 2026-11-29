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
#include <wchar.h>
#include <wctype.h>

enum { scrollback = 1024, transcript_top = 5, footer = 2 };

struct Tui {
    SCREEN *screen;
    WINDOW *transcript;
    Telemetry stats;
    double last_frame, last_sample, prefill, decode;
    char status[128];
    int stderr_fd, pad_cols, scroll;
    struct sigaction old_interrupt;
    bool owns_interrupt;
    mbstate_t output_state;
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

static void render(Tui *tui, const wchar_t *input, size_t cursor, bool force) {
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
    if (cols != tui->pad_cols && wresize(tui->transcript, scrollback, cols) == OK)
        tui->pad_cols = cols;

    erase();
    if (rows < transcript_top + footer + 1 || cols < 24) {
        mvaddnstr(0, 0, "Enlarge the terminal", cols - 1);
        refresh();
        return;
    }
    char line[160], cpu[16], gpu[16], ram[40], vram[40], prefill[32], decode[32];
    percent(cpu, sizeof cpu, tui->stats.cpu);
    percent(gpu, sizeof gpu, tui->stats.gpu);
    memory(ram, sizeof ram, tui->stats.ram_used, tui->stats.ram_total);
    memory(vram, sizeof vram, tui->stats.vram_used, tui->stats.vram_total);
    rate(prefill, sizeof prefill, tui->prefill);
    rate(decode, sizeof decode, tui->decode);

    attron(A_BOLD);
    mvaddnstr(0, 0, " InkDNA  /  Inkling 2 Mini", cols - 1);
    attroff(A_BOLD);
    mvaddnstr(1, 1, tui->status, cols - 2);
    snprintf(line, sizeof line, "Prompt %s   |   Generation %s", prefill, decode);
    mvaddnstr(2, 1, line, cols - 2);
    snprintf(line, sizeof line, "GPU %s   VRAM %s", gpu, vram);
    mvaddnstr(3, 1, line, cols - 2);
    snprintf(line, sizeof line, "CPU %s   RAM  %s", cpu, ram);
    mvaddnstr(4, 1, line, cols - 2);

    int view_rows = rows - transcript_top - footer;
    if (view_rows > scrollback)
        view_rows = scrollback;
    int bottom = getcury(tui->transcript);
    int max_top = bottom >= view_rows ? bottom - view_rows + 1 : 0;
    if (tui->scroll > max_top)
        tui->scroll = max_top;
    int top = max_top - tui->scroll;
    if (input) {
        const char label[] = "Prompt > ";
        int prompt_col = sizeof label - 1;
        attron(A_BOLD);
        mvaddstr(rows - 2, 0, label);
        attroff(A_BOLD);
        int cursor_cells = 0;
        size_t first = cursor;
        while (first > 0) {
            int width = wcwidth(input[first - 1]);
            if (width > 0 && cursor_cells + width >= cols - prompt_col)
                break;
            cursor_cells += width > 0 ? width : 0;
            --first;
        }
        int cells = 0, shown = 0;
        while (input[first + shown]) {
            int width = wcwidth(input[first + shown]);
            cells += width > 0 ? width : 0;
            if (cells >= cols - prompt_col)
                break;
            ++shown;
        }
        addnwstr(input + first, shown);
        mvaddnstr(rows - 1, 0, " Enter submit  ·  PgUp/PgDn scroll  ·  Ctrl+D quit", cols - 1);
        move(rows - 2, prompt_col + cursor_cells);
    } else {
        mvaddnstr(rows - 1, 0, " Ctrl+C cancel", cols - 1);
    }
    curs_set(input ? 1 : 0);
    wnoutrefresh(stdscr);
    touchwin(tui->transcript);
    pnoutrefresh(tui->transcript, top, 0, transcript_top, 0, transcript_top + view_rows - 1,
                 (cols < tui->pad_cols ? cols : tui->pad_cols) - 1);
    if (input)
        setsyx(rows - 2, getcurx(stdscr));
    doupdate();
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
        fail("Cannot initialize the terminal. Set TERM or pass --prompt or --file");
    active = tui;
    tui->stderr_fd = -1;
    tui->prefill = tui->decode = NAN;
    fail_cleanup(tui_close);
    if (atexit(tui_close))
        fail("Cannot register terminal cleanup");

    cbreak();
    noecho();
    keypad(stdscr, true);
    curs_set(0);
    leaveok(stdscr, true);
    tui->pad_cols = getmaxx(stdscr);
    tui->transcript = newpad(scrollback, tui->pad_cols);
    if (!tui->transcript)
        fail("Cannot allocate terminal scrollback");
    leaveok(tui->transcript, true);
    scrollok(tui->transcript, true);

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
    if (tui->transcript)
        delwin(tui->transcript);
    endwin();
    delscreen(tui->screen);
    if (tui->stderr_fd >= 0) {
        dup2(tui->stderr_fd, STDERR_FILENO);
        close(tui->stderr_fd);
    }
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
    render(tui, nullptr, 0, changed);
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
        render(tui, nullptr, 0, changed);
    }
    return true;
}

void tui_rates(Tui *tui, double prefill, double decode) {
    tui->prefill = prefill;
    tui->decode = decode;
}

void tui_gpu_ready(Tui *tui) {
    int device;
    char address[32];
    if (hipGetDevice(&device) == hipSuccess &&
        hipDeviceGetPCIBusId(address, sizeof address, device) == hipSuccess)
        telemetry_find_gpu(&tui->stats, address);
    tui->last_sample = 0;
}

void tui_output(Tui *tui, Text text) {
    tui->scroll = 0;
    for (size_t i = 0; i < text.size;) {
        bool pending = !mbsinit(&tui->output_state);
        wchar_t ch;
        size_t size = mbrtowc(&ch, text.data + i, 1, &tui->output_state);
        if (size == (size_t)-2) {
            ++i;
            continue;
        }
        if (size == (size_t)-1) {
            tui->output_state = (mbstate_t){};
            // Retry the byte if it interrupted an incomplete character.
            if (!pending)
                ++i;
            ch = L'\uFFFD';
        } else {
            ++i;
        }
        if (iswprint(ch) || ch == L'\n' || ch == L'\t')
            waddnwstr(tui->transcript, &ch, 1);
    }
}

Text tui_read_prompt(Tui *tui) {
    size_t length = 0, cursor = 0, capacity = 256;
    wchar_t *input = allocate(capacity, sizeof *input);
    wtimeout(stdscr, 200);
    bool changed = true;
    for (;;) {
        exit_if_interrupted();
        render(tui, input, cursor, changed);
        wint_t key;
        int kind = get_wch(&key);
        changed = kind != ERR;
        if (kind == KEY_CODE_YES) {
            int page = getmaxy(stdscr) - transcript_top - footer;
            switch (key) {
            case KEY_LEFT:
                if (cursor)
                    --cursor;
                break;
            case KEY_RIGHT:
                if (cursor < length)
                    ++cursor;
                break;
            case KEY_HOME:
                cursor = 0;
                break;
            case KEY_END:
                cursor = length;
                break;
            case KEY_BACKSPACE:
                key = 127;
                kind = OK;
                break;
            case KEY_DC:
                if (cursor < length) {
                    memmove(input + cursor, input + cursor + 1, (length - cursor) * sizeof *input);
                    --length;
                }
                break;
            case KEY_PPAGE:
                if (page > 0)
                    tui->scroll += page;
                break;
            case KEY_NPAGE:
                tui->scroll = tui->scroll > page && page > 0 ? tui->scroll - page : 0;
                break;
            case KEY_ENTER:
                key = '\n';
                kind = OK;
                break;
            }
        }
        if (kind != OK)
            continue;
        if (key == 4) {
            free(input);
            return (Text){};
        }
        if ((key == '\n' || key == '\r') && length)
            break;
        if (key == 21) {
            length = cursor = 0;
            input[0] = L'\0';
        } else if (key == 127 || key == '\b') {
            if (cursor) {
                memmove(input + cursor - 1, input + cursor, (length - cursor + 1) * sizeof *input);
                --cursor;
                --length;
            }
        } else if (iswprint(key)) {
            if (length + 1 == capacity) {
                capacity *= 2;
                wchar_t *more = realloc(input, capacity * sizeof *input);
                if (!more)
                    fail("Cannot grow terminal prompt");
                input = more;
            }
            memmove(input + cursor + 1, input + cursor, (length - cursor + 1) * sizeof *input);
            input[cursor++] = key;
            ++length;
        }
    }
    char *utf8 = allocate(length * MB_CUR_MAX + 1, 1);
    size_t bytes = wcstombs(utf8, input, length * MB_CUR_MAX + 1);
    free(input);
    if (bytes == (size_t)-1)
        fail("Cannot encode the terminal prompt");
    return (Text){utf8, bytes};
}
