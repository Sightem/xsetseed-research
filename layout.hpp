#pragma once
#include <stdint.h>
using u = uint32_t;
using U = uint64_t;
constexpr U M1 = 0xbf58476d1ce4e5b9ULL, M2 = 0x94d049bb133111ebULL;
constexpr U S_MASK = 0x6a09e667f3bcc909ULL, G = 0x9e3779b97f4a7c15ULL;
constexpr U I1 = 0x96de1b173f119089ULL, I2 = 0x319642b2d24d8ec3ULL;
constexpr U L50 = (1ULL << 50) - 1;
constexpr u L23 = (1u << 23) - 1, L16 = 65535u, L14 = 16383u, L19 = (1u << 19) - 1;
constexpr u HEADS = 1u << 19, MAX_WIDTH = 24576u, NOUT = 1u << 18;
constexpr u BUILD_THR = 1024u, PROBE_THR = 1024u;
constexpr u MAX_WAVE = 32u;

struct Job { U T; u first, end; };
struct Base { U b; u bias, shift; };
struct RangeL { u start, count; };
struct RangeR { u start, count; };

struct Lookups {
    U target;
    U full[16 * 256];
    u direct[16 * 256];
    u R0[4096];       // h[0..11]   -> forms[0..26] (16 KB SMEM)
    u R1[4096];       // h[12..23]  -> forms[0..26], bit 23 masked to L19 (16 KB SMEM)
    uint16_t R2[512]; // dh[23..31] -> forms[19..26] (bits 0..7, 1 KB SMEM)
    u W[5 * 256];     // d[23..58]  -> forms[0..26] (36 bits: 8+8+8+8+4)
    u odd;            // dot(col[64+23]) & L19
    u flip;           // dot(col[58]) (27 bits)
};
