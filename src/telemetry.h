#ifndef INK_TELEMETRY_H
#define INK_TELEMETRY_H

#include <stdint.h>

typedef struct {
    char gpu_path[256];
    uint64_t cpu_total, cpu_idle;
    double cpu, gpu, ram_used, ram_total, vram_used, vram_total;
} Telemetry;

void telemetry_find_gpu(Telemetry *stats, const char *pci);
void telemetry_sample(Telemetry *stats);

#endif
