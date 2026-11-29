#ifndef INK_COMMON_H
#define INK_COMMON_H

#include <stddef.h>
#include <stdint.h>

[[noreturn]] void fail(const char *format, ...) __attribute__((format(printf, 1, 2)));
void fail_cleanup(void (*cleanup)(void));
void *allocate(size_t count, size_t size);
double monotonic_seconds(void);

#endif
