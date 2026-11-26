#pragma once
#include <hip/hip_fp16.h>
#include <cstdint>
#include "codebooks.inc"

namespace ink {

__device__ inline unsigned u16(const uint8_t *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8;
}

__device__ inline unsigned u32(const uint8_t *p) {
    return u16(p) | u16(p + 2) << 16;
}

__device__ inline float f16(const uint8_t *p) {
    return __half2float(__ushort_as_half(u16(p)));
}

template<int Type>
__device__ inline float decode(const uint8_t *p, int i) {
    if constexpr (Type == 0) return reinterpret_cast<const float *>(p)[i];
    if constexpr (Type == 30) return __uint_as_float(unsigned(reinterpret_cast<const uint16_t *>(p)[i]) << 16);
    if constexpr (Type == 8) {
        p += (i / 32) * 34;
        return f16(p) * int(int8_t(p[2 + i % 32]));
    }
    if constexpr (Type == 42) {
        p += (i / 64) * 18;
        return f16(p) * (int((p[2 + (i % 64) / 4] >> (2 * (i % 4))) & 3) - 1);
    }
    if constexpr (Type == 39 || Type == 40) {
        p += Type == 39 ? i / 32 * 17 : i / 64 * 36;
        unsigned shift, byte, scale;
        if constexpr (Type == 39) {
            scale = p[0];
            shift = (i % 32) / 16 * 4;
            byte = p[1 + i % 16];
            scale = scale < 2 ? 0x00200000u << scale : (scale - 1) << 23;
        } else {
            int group = i % 64 / 16;
            unsigned e = p[group];
            shift = i % 16 / 8 * 4;
            byte = p[4 + group * 8 + i % 8];
            if (e == 0x7f) return 0;
            unsigned exponent = (e >> 3) & 15;
            unsigned fraction = e & 7;
            float d = exponent ? __uint_as_float((exponent + 119) << 23 | fraction << 20) : fraction * (1.0f / 1024);
            return d * kvalues_fp4[(byte >> shift) & 15];
        }
        return __uint_as_float(scale) * kvalues_fp4[(byte >> shift) & 15];
    }
    if constexpr (Type != 0 && Type != 30 && Type != 8 && Type != 42 && Type != 39 && Type != 40) {
        constexpr int bytes = Type == 12 ? 144 : Type == 13 ? 176 : Type == 14 ? 210 :
            Type == 16 ? 66 : Type == 17 ? 74 : Type == 18 ? 98 : Type == 19 ? 50 :
            Type == 22 ? 82 : 136;
        p += (i / 256) * bytes;
        i %= 256;
        int group = i / 32;
        if constexpr (Type == 12 || Type == 13) {
            const auto *s = p + 4;
            int a = group < 4 ? s[group] & 63 : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
            int b = group < 4 ? s[group + 4] & 63 : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
            int q = (p[(Type == 12 ? 16 : 48) + i / 64 * 32 + i % 32] >> (group % 2 * 4)) & 15;
            if constexpr (Type == 13) q |= ((p[16 + i % 32] >> group) & 1) << 4;
            return (f16(p) * a) * q - f16(p + 2) * b;
        }
        if constexpr (Type == 14) {
            int q = (p[i / 128 * 64 + group % 2 * 32 + i % 32] >> ((group % 4) / 2 * 4)) & 15;
            q |= ((p[128 + i / 128 * 32 + i % 32] >> (group % 4 * 2)) & 3) << 4;
            return (f16(p + 208) * int(int8_t(p[192 + i / 16]))) * (q - 32);
        }
        if constexpr (Type == 23) {
            int scale = ((p[4 + group / 2] >> (4 * (group % 2))) & 15) | ((u16(p + 2) >> (2 * group) & 3) << 4);
            int q = (p[8 + group * 16 + i % 16] >> (i % 32 / 16 * 4)) & 15;
            return (f16(p) * (scale - 32)) * kvalues_iq4nl[q];
        }
        const int sub = i / 8;
        const int pos = i % 8;
        if constexpr (Type == 19) {
            unsigned high = u16(p + 34 + group * 2);
            unsigned index = p[2 + sub] | ((high >> (3 * (sub % 4)) & 7) << 8);
            int q = int8_t(iq1s_grid[index] >> (8 * pos));
            float delta = high & 0x8000 ? -0.125f : 0.125f;
            return (f16(p) * (2 * ((high >> 12) & 7) + 1)) * (q + delta);
        }
        if constexpr (Type == 16 || Type == 17 || Type == 18 || Type == 22) {
            unsigned signs, scale, q;
            if constexpr (Type == 16 || Type == 18) {
                unsigned packed = u32(p + (Type == 16 ? 6 + 8 * group : 66 + 4 * group));
                scale = packed >> 28;
                signs = ksigns_iq2xs[(packed >> (7 * (sub % 4))) & 127];
                if constexpr (Type == 16) q = (iq2xxs_grid[p[2 + 8 * group + sub % 4]] >> (8 * pos)) & 255;
                else q = (iq3xxs_grid[p[2 + i / 4]] >> (8 * (i % 4))) & 255;
            }
            if constexpr (Type == 17) {
                unsigned packed = u16(p + 2 + sub * 2);
                scale = ((p[66 + group] >> (4 * ((sub / 2) % 2))) & 15);
                signs = ksigns_iq2xs[packed >> 9];
                q = (iq2xs_grid[packed & 511] >> (8 * pos)) & 255;
            }
            if constexpr (Type == 22) {
                unsigned index = p[2 + sub] | ((p[66 + group] >> (2 * (sub % 4)) & 3) << 8);
                scale = ((p[74 + group] >> (4 * ((sub / 2) % 2))) & 15);
                signs = p[34 + sub];
                q = (iq2s_grid[index] >> (8 * pos)) & 255;
            }
            return (f16(p) * (0.5f + scale) * (Type == 18 ? 0.5f : 0.25f)) * q * ((signs >> pos & 1) ? -1.f : 1.f);
        }
    }
    return 0;
}

} // namespace ink
