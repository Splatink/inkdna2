#pragma once
#include <hip/hip_fp16.h>
#include "codebooks.inc"

__device__ inline unsigned u16(const uint8_t *p) {
    return ((unsigned)p[0]) | ((unsigned)p[1]) << 8;
}

__device__ inline unsigned u32(const uint8_t *p) {
    return u16(p) | u16(p + 2) << 16;
}

__device__ inline float f16(const uint8_t *p) {
    return __half2float(__ushort_as_half(u16(p)));
}

__device__ __forceinline__ float decode(int Type, const uint8_t *p, int i) {
    if (Type == 0) return ((const float *)p)[i];
    if (Type == 1) return f16(p + 2 * i);
    if (Type == 30) return __uint_as_float(unsigned(((const uint16_t *)p)[i]) << 16);
    if (Type == 2) {
        p += i / 32 * 18;
        unsigned nibble = (p[2 + i % 16] >> (i % 32 / 16 * 4)) & 15;
        return f16(p) * (int(nibble) - 8);
    }
    if (Type == 143) {
        p += i / 128 * 28;
        const float scale = f16(p + 26);
        i %= 128;
        // Five trit planes of width 16, five of width 8, then four of width 2.
        unsigned width = 16;
        if (i >= 120) {
            p += 24;
            i -= 120;
            width = 2;
        } else if (i >= 80) {
            p += 16;
            i -= 80;
            width = 8;
        }
        const unsigned powers[] = {1, 3, 9, 27, 81};
        unsigned code = (p[i % width] * powers[i / width]) & 255;
        return scale * (int(code * 3 >> 8) - 1);
    }
    if (Type == 8) {
        p += (i / 32) * 34;
        return f16(p) * int(((int8_t)p[2 + i % 32]));
    }
    if (Type == 42) {
        p += (i / 64) * 18;
        return f16(p) * (int((p[2 + (i % 64) / 4] >> (2 * (i % 4))) & 3) - 1);
    }
    if (Type == 39 || Type == 40) {
        p += Type == 39 ? i / 32 * 17 : i / 64 * 36;
        unsigned shift, byte, scale;
        if (Type == 39) {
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
    if (Type != 0 && Type != 30 && Type != 8 && Type != 42 && Type != 39 && Type != 40) {
        const int bytes = Type == 12 ? 144 : Type == 13 ? 176 : Type == 14 ? 210 :
            Type == 16 ? 66 : Type == 17 ? 74 : Type == 18 ? 98 : Type == 19 ? 50 :
            Type == 22 ? 82 : 136;
        p += (i / 256) * bytes;
        i %= 256;
        int group = i / 32;
        if (Type == 12 || Type == 13) {
            const uint8_t *s = p + 4;
            int a = group < 4 ? s[group] & 63 : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
            int b = group < 4 ? s[group + 4] & 63 : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
            int q = (p[(Type == 12 ? 16 : 48) + i / 64 * 32 + i % 32] >> (group % 2 * 4)) & 15;
            if (Type == 13) q |= ((p[16 + i % 32] >> group) & 1) << 4;
            return (f16(p) * a) * q - f16(p + 2) * b;
        }
        if (Type == 14) {
            int q = (p[i / 128 * 64 + group % 2 * 32 + i % 32] >> ((group % 4) / 2 * 4)) & 15;
            q |= ((p[128 + i / 128 * 32 + i % 32] >> (group % 4 * 2)) & 3) << 4;
            return (f16(p + 208) * int(((int8_t)p[192 + i / 16]))) * (q - 32);
        }
        if (Type == 23) {
            int scale = ((p[4 + group / 2] >> (4 * (group % 2))) & 15) | ((u16(p + 2) >> (2 * group) & 3) << 4);
            int q = (p[8 + group * 16 + i % 16] >> (i % 32 / 16 * 4)) & 15;
            return (f16(p) * (scale - 32)) * kvalues_iq4nl[q];
        }
        const int sub = i / 8;
        const int pos = i % 8;
        if (Type == 19) {
            unsigned high = u16(p + 34 + group * 2);
            unsigned index = p[2 + sub] | ((high >> (3 * (sub % 4)) & 7) << 8);
            int q = int8_t(iq1s_grid[index] >> (8 * pos));
            float delta = high & 0x8000 ? -0.125f : 0.125f;
            return (f16(p) * (2 * ((high >> 12) & 7) + 1)) * (q + delta);
        }
        if (Type == 16 || Type == 17 || Type == 18 || Type == 22) {
            unsigned signs, scale, q;
            if (Type == 16 || Type == 18) {
                unsigned packed = u32(p + (Type == 16 ? 6 + 8 * group : 66 + 4 * group));
                scale = packed >> 28;
                signs = ksigns_iq2xs[(packed >> (7 * (sub % 4))) & 127];
                if (Type == 16) q = (iq2xxs_grid[p[2 + 8 * group + sub % 4]] >> (8 * pos)) & 255;
                else q = (iq3xxs_grid[p[2 + i / 4]] >> (8 * (i % 4))) & 255;
            }
            if (Type == 17) {
                unsigned packed = u16(p + 2 + sub * 2);
                scale = ((p[66 + group] >> (4 * ((sub / 2) % 2))) & 15);
                signs = ksigns_iq2xs[packed >> 9];
                q = (iq2xs_grid[packed & 511] >> (8 * pos)) & 255;
            }
            if (Type == 22) {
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


// Decode one contiguous octet. Quantization metadata is shared within
// each octet, so the matrix kernels load it once instead of once per lane.
__device__ __forceinline__ void decode_octet(int type, const uint8_t *row, int column, float *out) {
    if (type == 8) {
        const uint8_t *p = row + column / 32 * 34;
        const float scale = f16(p);
        p += 2 + column % 32;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = scale * (int8_t)p[j];
    } else if (type == 42) {
        const uint8_t *p = row + column / 64 * 18;
        const unsigned packed = u16(p + 2 + column % 64 / 4);
        const float scale = f16(p);
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = scale * ((int)(packed >> (2 * j) & 3) - 1);
    } else if (type == 19) {
        const uint8_t *p = row + column / 256 * 50;
        const int sub = column % 256 / 8;
        const unsigned high = u16(p + 34 + sub / 4 * 2);
        const uint64_t code = iq1s_grid[p[2 + sub] | (high >> (3 * (sub % 4)) & 7) << 8];
        const float scale = f16(p) * (2 * ((high >> 12) & 7) + 1);
        const float delta = high & 0x8000 ? -0.125f : 0.125f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = scale * ((int8_t)(code >> (8 * j)) + delta);
    } else if (type == 16 || type == 17 || type == 18 || type == 22) {
        const int block_bytes = type == 16 ? 66 : type == 17 ? 74 : type == 18 ? 98 : 82;
        const uint8_t *p = row + column / 256 * block_bytes;
        const int sub = column % 256 / 8;
        const int group = sub / 4;
        unsigned scale, signs;
        uint64_t code;
        if (type == 16 || type == 18) {
            const unsigned packed = u32(p + (type == 16 ? 6 + 8 * group : 66 + 4 * group));
            scale = packed >> 28;
            signs = ksigns_iq2xs[(packed >> (7 * (sub % 4))) & 127];
            if (type == 16) code = iq2xxs_grid[p[2 + 8 * group + sub % 4]];
            else code = iq3xxs_grid[p[2 + sub * 2]] | (uint64_t)iq3xxs_grid[p[3 + sub * 2]] << 32;
        } else if (type == 17) {
            const unsigned packed = u16(p + 2 + sub * 2);
            scale = (p[66 + group] >> (4 * (sub / 2 % 2))) & 15;
            signs = ksigns_iq2xs[packed >> 9];
            code = iq2xs_grid[packed & 511];
        } else {
            const unsigned index = p[2 + sub] | (p[66 + group] >> (2 * (sub % 4)) & 3) << 8;
            scale = (p[74 + group] >> (4 * (sub / 2 % 2))) & 15;
            signs = p[34 + sub];
            code = iq2s_grid[index];
        }
        const float factor = f16(p) * (0.5f + scale) * (type == 18 ? 0.5f : 0.25f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float value = factor * (uint8_t)(code >> (8 * j));
            out[j] = (signs >> j & 1) ? -value : value;
        }
    } else if (type == 12 || type == 13) {
        const uint8_t *p = row + column / 256 * (type == 12 ? 144 : 176);
        const int i = column % 256, group = i / 32;
        const uint8_t *scales = p + 4;
        const int a = group < 4 ? scales[group] & 63 :
            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
        const int b = group < 4 ? scales[group + 4] & 63 :
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        const float scale = f16(p) * a;
        const float min = f16(p + 2) * b;
        const int offset = (type == 12 ? 16 : 48) + i / 64 * 32 + i % 32;
        const unsigned shift = group % 2 * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (p[offset + j] >> shift) & 15;
            if (type == 13) q |= ((p[16 + i % 32 + j] >> group) & 1) << 4;
            out[j] = scale * q - min;
        }
    } else if (type == 14) {
        const uint8_t *p = row + column / 256 * 210;
        const int i = column % 256, group = i / 32;
        const int low = i / 128 * 64 + group % 2 * 32 + i % 32;
        const int high = 128 + i / 128 * 32 + i % 32;
        const unsigned low_shift = group % 4 / 2 * 4, high_shift = group % 4 * 2;
        const float scale = f16(p + 208) * (int8_t)p[192 + i / 16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (p[low + j] >> low_shift) & 15;
            q |= ((p[high + j] >> high_shift) & 3) << 4;
            out[j] = scale * (q - 32);
        }
    } else if (type == 39 || type == 40) {
        const uint8_t *p = row + (type == 39 ? column / 32 * 17 : column / 64 * 36);
        int shift, offset;
        float scale;
        if (type == 39) {
            const unsigned e = p[0];
            scale = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
            shift = column % 32 / 16 * 4;
            offset = 1 + column % 16;
        } else {
            const int group = column % 64 / 16;
            const unsigned e = p[group], exponent = (e >> 3) & 15, fraction = e & 7;
            scale = e == 0x7f ? 0 : exponent ?
                __uint_as_float((exponent + 119) << 23 | fraction << 20) : fraction * (1.0f / 1024);
            shift = column % 16 / 8 * 4;
            offset = 4 + group * 8;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = scale * kvalues_fp4[p[offset + j] >> shift & 15];
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = decode(type, row, column + j);
    }
}

__device__ __forceinline__ void decode_tiled_octet(int type, const uint8_t *row, int column, float *out) {
    if (type == 143) {
        const uint8_t *p = row + column / 128 * 28;
        const int local = column % 128;
        const float scale = f16(p + 26);
        const unsigned powers[] = {1, 3, 9, 27, 81};
        if (local < 120) {
            const int plane = local < 80 ? local / 16 : (local - 80) / 8;
            const int offset = local < 80 ? local % 16 : 16;
            const unsigned power = powers[plane];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned code = (p[offset + j] * power) & 255;
                out[j] = scale * (int(code * 3 >> 8) - 1);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned code = (p[24 + j % 2] * powers[j / 2]) & 255;
                out[j] = scale * (int(code * 3 >> 8) - 1);
            }
        }
        return;
    }
    decode_octet(type, row, column, out);
}
