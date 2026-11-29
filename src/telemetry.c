#include "telemetry.h"

#include <glob.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static double gpu_value(const Telemetry *stats, const char *name) {
    if (!*stats->gpu_path)
        return NAN;
    char path[sizeof stats->gpu_path + 32];
    snprintf(path, sizeof path, "%s/%s", stats->gpu_path, name);
    FILE *file = fopen(path, "r");
    if (!file)
        return NAN;
    unsigned long long value;
    int fields = fscanf(file, "%llu", &value);
    fclose(file);
    return fields == 1 ? (double)value : NAN;
}

void telemetry_find_gpu(Telemetry *stats, const char *pci) {
    if (pci) {
        snprintf(stats->gpu_path, sizeof stats->gpu_path, "/sys/bus/pci/devices/%s", pci);
        return;
    }
    glob_t paths = {};
    if (!glob("/sys/class/drm/card[0-9]*/device/gpu_busy_percent", 0, nullptr, &paths)) {
        const char *path = paths.gl_pathv[0];
        size_t length = (size_t)(strrchr(path, '/') - path);
        if (length < sizeof stats->gpu_path) {
            memcpy(stats->gpu_path, path, length);
            stats->gpu_path[length] = '\0';
        }
    }
    globfree(&paths);
}

void telemetry_sample(Telemetry *stats) {
    stats->cpu = NAN;
    FILE *file = fopen("/proc/stat", "r");
    if (file) {
        unsigned long long user, nice, system, idle, wait, irq, softirq, steal;
        int fields = fscanf(file, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &user, &nice,
                            &system, &idle, &wait, &irq, &softirq, &steal);
        fclose(file);
        if (fields == 8) {
            uint64_t total_idle = idle + wait;
            uint64_t total = user + nice + system + total_idle + irq + softirq + steal;
            if (stats->cpu_total && total > stats->cpu_total && total_idle >= stats->cpu_idle) {
                double idle_fraction = (double)(total_idle - stats->cpu_idle) / (total - stats->cpu_total);
                stats->cpu = 100 * (1 - fmin(1, idle_fraction));
            }
            stats->cpu_total = total;
            stats->cpu_idle = total_idle;
        }
    }

    stats->ram_total = stats->ram_used = NAN;
    file = fopen("/proc/meminfo", "r");
    if (file) {
        char line[128];
        unsigned long long total = 0, available = 0;
        bool have_available = false;
        while (fgets(line, sizeof line, file)) {
            if (sscanf(line, "MemAvailable: %llu", &available) == 1)
                have_available = true;
            else
                sscanf(line, "MemTotal: %llu", &total);
            if (total && have_available) {
                stats->ram_total = total / 0x1p20;
                stats->ram_used = (total - available) / 0x1p20;
                break;
            }
        }
        fclose(file);
    }
    stats->gpu = gpu_value(stats, "gpu_busy_percent");
    stats->vram_used = gpu_value(stats, "mem_info_vram_used") / 0x1p30;
    stats->vram_total = gpu_value(stats, "mem_info_vram_total") / 0x1p30;
}
