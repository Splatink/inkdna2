#include "common.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void (*cleanup_failure)(void);

void fail_cleanup(void (*cleanup)(void)) {
    cleanup_failure = cleanup;
}

void fail(const char *format, ...) {
    if (cleanup_failure)
        cleanup_failure();
    va_list args;
    va_start(args, format);
    fputs("inkdna: ", stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
    exit(EXIT_FAILURE);
}

void *allocate(size_t count, size_t size) {
    void *memory = calloc(count, size);
    if (!memory && count && size)
        fail("Cannot allocate host memory");
    return memory;
}

double monotonic_seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        fail("Cannot read monotonic clock");
    return t.tv_sec + t.tv_nsec * 1e-9;
}
