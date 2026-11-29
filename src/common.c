#include "common.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

void fail(const char *format, ...) {
    va_list args;
    va_start(args, format);
    fputs("inkdna2: ", stderr);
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
