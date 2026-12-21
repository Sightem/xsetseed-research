#include "layout.hpp"

#ifdef __CUDACC__
  #define D __device__ __forceinline__
  #define K extern "C" __global__
  #define S __shared__
  #define SYNC() __syncthreads()
  #define TID ((u)threadIdx.x)
  #define BID ((u)blockIdx.x)
  #define GRID ((u)gridDim.x)
  #define LAUNCH_1024 __launch_bounds__(1024, 1)
#else
  #define D __attribute__((device)) __attribute__((always_inline)) inline
  #define K extern "C" __attribute__((global))
  #define S __attribute__((shared))
  #define SYNC() asm volatile("bar.sync 0;" ::: "memory")
  #define TID __nvvm_read_ptx_sreg_tid_x()
  #define BID __nvvm_read_ptx_sreg_ctaid_x()
  #define GRID __nvvm_read_ptx_sreg_nctaid_x()
  #define LAUNCH_1024 __attribute__((launch_bounds(1024, 1)))
#endif

extern S u dyn_smem[];

D u lanemask_lt() { u r; asm("mov.u32 %0, %%lanemask_lt;" : "=r"(r)); return r; }
D u ld_sh_u8(u addr) { u r; asm volatile("ld.shared.u8 %0, [%1];" : "=r"(r) : "r"(addr) : "memory"); return r; }
D void st_sh_u8(u addr, u val) { asm volatile("st.shared.u8 [%0], %1;" :: "r"(addr), "r"(val) : "memory"); }


static constexpr u SH_FLT = 0u;      // 64.0 KB (524,288-bit filter)
static constexpr u SH_R0  = 65536u;  // 16.0 KB (4096 u32: h[0..11])
static constexpr u SH_R1  = 81920u;  // 16.0 KB (4096 u32: h[12..23])
static constexpr u SH_R2  = 98304u;  //  1.0 KB (512 u16: dh[23..31])
static constexpr u SH_MB  = 99328u;  //  2.0 KB (32 warps * 4 base slots * 16 B) -> 101,376 B = 99.0 KB exact!
static constexpr u MAX_CANDS = 1u << 26;

D u ld_sh_u32(u addr) {
    u r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(addr) : "memory");
    return r;
}
D u ld_sh_u16(u addr) {
    u r;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(r) : "r"(addr) : "memory");
    return r;
}
D void st_sh_u32(u addr, u val) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(addr), "r"(val) : "memory");
}
D void st_sh_u16(u addr, u val) {
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(addr), "r"(val) : "memory");
}
D u atomic_exch_g(u* ptr, u val) {
    u old;
    asm volatile("atom.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}
D u atomic_add_g(u* ptr, u val) {
    u old;
    asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}
D u atomic_or_sh(u addr, u val) {
    u old;
    asm volatile("atom.shared.or.b32 %0, [%1], %2;" : "=r"(old) : "r"(addr), "r"(val) : "memory");
    return old;
}
D u atomic_add_sh(u addr, u val) {
    u old;
    asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(addr), "r"(val) : "memory");
    return old;
}
D u shfl_idx(u val, u src) {
    u r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(val), "r"(src));
    return r;
}
D u ballot_sync(u pred) {
    u r;
    asm("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\tvote.sync.ballot.b32 %0, p, 0xffffffff;\n\t}"
        : "=r"(r) : "r"(pred));
    return r;
}
D u popc32(u x) {
    u r;
    asm("popc.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
D u bfind32(u x) {
    u r;
    asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
D u umulhi(u a, u b) {
    u r;
    asm("mul.hi.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
D void record(U x, U* out, u* cnt) {
    u cur;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(cur) : "l"(cnt));
    if (cur > NOUT) return;
    u old = atomic_add_g(cnt, 1u);
    if (old < NOUT) out[old] = x;
}
D U inv30(U a) { return a ^ (a >> 30) ^ (a >> 60); }
D U base_b8(Base b, u i6) { return b.b ^ (U(i6) << 31) ^ (U(i6) << 4); }
D U mix2(U b) { return M2 * (b ^ (b >> 27)); }

D bool check_full(const Lookups* tab, U d, U h) {
    U v = tab->target;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        v ^= tab->full[256 * i + ((d >> (8 * i)) & 255u)]
           ^ tab->full[256 * (i + 8) + ((h >> (8 * i)) & 255u)];
    }
    return v == 0;
}

K void verify_cands(const Lookups* __restrict__ tab, const U* __restrict__ cands, u ncands, U* out, u* cnt) {
    u idx = BID * 256u + TID;
    u stride = GRID * 256u;
    for (u i = idx; i < ncands; i += stride) {
        U full = cands[i];
        U x = inv30(full * I1);
        U y = x + G;
        U ap = y ^ (y >> 30);
        if (check_full(tab, mix2(full), mix2(ap * M1))) record(x, out, cnt);
    }
}

K void direct(const Lookups* __restrict__ tab, const Base* __restrict__ bases,
              U* out, u* cnt, u lo, u hi) {
    S u lut[4096];
    u tid = TID;
    for (u i = tid; i < 4096u; i += BUILD_THR) lut[i] = tab->direct[i];
    SYNC();
    u t32 = (u)tab->target ^ (u)(tab->target >> 32);
    for (u j = lo + BID; j < hi; j += GRID) {
        U b0 = base_b8(bases[j >> 6], j & 63u);
        for (u h = tid; h <= L14; h += BUILD_THR) {
            U b = b0 | (U(h) << 50);
            U x = inv30(b * I1);
            U y = x + G;
            U d = mix2(b);
            U e = mix2((y ^ (y >> 30)) * M1);
            u a = t32;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                a ^= lut[256 * i + ((d >> (8 * i)) & 255u)]
                   ^ lut[256 * (i + 8) + ((e >> (8 * i)) & 255u)];
            }
            if (!a && check_full(tab, d, e)) record(x, out, cnt);
        }
    }
}

K void build_wave(const Lookups* __restrict__ tab,
                  const Job* __restrict__ jobs,
                  u* __restrict__ all_heads,
                  u* __restrict__ all_next,
                  u* __restrict__ all_filters,
                  u* __restrict__ all_coll_k,
                  u* __restrict__ all_coll_v,
                  u* __restrict__ slot_m,
                  u wave_start, u wn, u B, u width) {
    u slot = BID;
    if (slot >= wn) return;
    u tid = TID;

    for (u i = tid; i < 1280u; i += BUILD_THR) st_sh_u32(65536u + i * 4u, tab->W[i]);
    for (u i = tid; i < (HEADS / 32u); i += BUILD_THR) st_sh_u32(i * 4u, 0u);
    if (tid == 0) {
        st_sh_u32(65536u + 5120u, 0u);
        slot_m[slot] = jobs[wave_start + slot].first * 64u;
    }
    SYNC();

    Job j = jobs[wave_start + slot];
    u* heads = all_heads + (U)slot * HEADS;
    u* next = all_next + (U)slot * MAX_WIDTH;
    u* coll_k = all_coll_k + (U)slot * MAX_WIDTH;
    u* coll_v = all_coll_v + (U)slot * MAX_WIDTH;
    u odd = tab->odd;
    u B_ext = B ^ ((B & 128u) << 1);

    for (u w = tid; w < width; w += BUILD_THR) {
        U d = M2 * (j.T + w + (U(w ^ B_ext) << 27));
        u pk = ld_sh_u32(65536u + ((u)d & 255u) * 4u)
             ^ ld_sh_u32(65536u + (256u + (((u)d >> 8) & 255u)) * 4u)
             ^ ld_sh_u32(65536u + (512u + (((u)d >> 16) & 255u)) * 4u)
             ^ ld_sh_u32(65536u + (768u + (((u)d >> 24) & 255u)) * 4u)
             ^ ld_sh_u32(65536u + (1024u + ((u)(d >> 32) & 15u)) * 4u);
        if (w & 1u) pk ^= odd;
        u f_addr = pk >> 16;
        u bpos   = pk & 31u;
        u key    = bpos | (f_addr << 3);
        u entry  = w | (((pk >> 5) & 0xFFu) << 15);
        u bit    = 1u << bpos;
        u old    = atomic_or_sh(f_addr, bit);
        if ((old & bit) == 0u) {
            heads[key] = entry;
        } else {
            u pos = atomic_add_sh(65536u + 5120u, 1u);
            coll_k[pos] = key;
            coll_v[pos] = entry;
        }
    }
    asm volatile("membar.cta;" ::: "memory");
    SYNC();

    u ncoll = ld_sh_u32(65536u + 5120u);
    for (u i = tid; i < ncoll; i += BUILD_THR) {
        u key = coll_k[i];
        u entry = coll_v[i];
        u prev = atomic_exch_g(heads + key, entry | 0x80000000u);
        next[entry & 0x7FFFu] = prev;
    }

    u* g_flt = all_filters + (U)slot * (HEADS / 32u);
    for (u i = tid; i < (HEADS / 32u); i += BUILD_THR) g_flt[i] = ld_sh_u32(i * 4u);
}

D u carry_type16(u p) { return (p == L16) ? 2u : (p >> 16); }

// 4x interleaved 12+12 SMEM-LUT PTX probes: 128-bit v4 load, h4=(M2_lo<<2), sign-bit bpos, shf.l.clamp mask4!


D void ptx_probe14_lr_x4_nom_raw(u B0_20, u c0, const u* lp, u bias,
                                 u& pk0, u& pk1, u& pk2, u& pk3, u& mask4) {
    asm(
        "{\n\t"
        ".reg .u32 m0, m1, m2, m3, T0, T1, T2, T3, a0, a1, a2, a3, b0, b1, b2, b3, h0, h1, h2, h3;\n\t"
        ".reg .u32 i0, i1, i2, i3, j0, j1, j2, j3, r0, r1, r2, r3, s0, s1, s2, s3, w0;\n\t"
        "ld.global.nc.v4.u32 {m0, m1, m2, m3}, [%7];\n\t"
        "add.u32        T0, %5, m0;   add.u32 T1, %5, m1;   add.u32 T2, %5, m2;   add.u32 T3, %5, m3;\n\t"
        "shl.b32        a0, T0, 20;   shr.u32 b0, T0, 7;    lop3.b32 a0, %6, a0, b0, 0x96;\n\t"
        "shl.b32        a1, T1, 20;   shr.u32 b1, T1, 7;    lop3.b32 a1, %6, a1, b1, 0x96;\n\t"
        "shl.b32        a2, T2, 20;   shr.u32 b2, T2, 7;    lop3.b32 a2, %6, a2, b2, 0x96;\n\t"
        "shl.b32        a3, T3, 20;   shr.u32 b3, T3, 7;    lop3.b32 a3, %6, a3, b3, 0x96;\n\t"
        "mul.lo.u32     h0, a0, 0x4cc447ac; mul.lo.u32 h1, a1, 0x4cc447ac;\n\t"
        "mul.lo.u32     h2, a2, 0x4cc447ac; mul.lo.u32 h3, a3, 0x4cc447ac;\n\t"
        "and.b32        i0, h0, 16380; shr.u32 j0, h0, 12;  and.b32 j0, j0, 16380;\n\t"
        "and.b32        i1, h1, 16380; shr.u32 j1, h1, 12;  and.b32 j1, j1, 16380;\n\t"
        "and.b32        i2, h2, 16380; shr.u32 j2, h2, 12;  and.b32 j2, j2, 16380;\n\t"
        "and.b32        i3, h3, 16380; shr.u32 j3, h3, 12;  and.b32 j3, j3, 16380;\n\t"
        "ld.shared.u32  r0, [i0+65536]; ld.shared.u32 s0, [j0+81920];\n\t"
        "ld.shared.u32  r1, [i1+65536]; ld.shared.u32 s1, [j1+81920];\n\t"
        "ld.shared.u32  r2, [i2+65536]; ld.shared.u32 s2, [j2+81920];\n\t"
        "ld.shared.u32  r3, [i3+65536]; ld.shared.u32 s3, [j3+81920];\n\t"
        "lop3.b32       %0, %8, r0, s0, 0x96;\n\t"
        "lop3.b32       %1, %8, r1, s1, 0x96;\n\t"
        "lop3.b32       %2, %8, r2, s2, 0x96;\n\t"
        "lop3.b32       %3, %8, r3, s3, 0x96;\n\t"
        "shr.u32        i0, %0, 16;\n\t"
        "shr.u32        i1, %1, 16;\n\t"
        "shr.u32        i2, %2, 16;\n\t"
        "shr.u32        i3, %3, 16;\n\t"
        "ld.shared.u32  r0, [i0];\n\t"
        "ld.shared.u32  r1, [i1];\n\t"
        "ld.shared.u32  r2, [i2];\n\t"
        "ld.shared.u32  r3, [i3];\n\t"
        "shf.l.wrap.b32 r3, 0, r3, %3; shr.u32 w0, r3, 31;\n\t"
        "shf.l.wrap.b32 r2, 0, r2, %2; shf.l.clamp.b32 w0, r2, w0, 1;\n\t"
        "shf.l.wrap.b32 r1, 0, r1, %1; shf.l.clamp.b32 w0, r1, w0, 1;\n\t"
        "shf.l.wrap.b32 r0, 0, r0, %0; shf.l.clamp.b32 %4, r0, w0, 1;\n\t"
        "}"
        : "=&r"(pk0), "=&r"(pk1), "=&r"(pk2), "=&r"(pk3), "=r"(mask4)
        : "r"(B0_20), "r"(c0), "l"(lp), "r"(bias)
    );
}

D void ptx_probe14_lr_x4_nom(u B0_20, u c0, const u* lp, u act4, u bias,
                             u& pk0, u& pk1, u& pk2, u& pk3, u& mask4) {
    asm(
        "{\n\t"
        ".reg .u32 m0, m1, m2, m3, T0, T1, T2, T3, a0, a1, a2, a3, b0, b1, b2, b3, h0, h1, h2, h3;\n\t"
        ".reg .u32 i0, i1, i2, i3, j0, j1, j2, j3, r0, r1, r2, r3, s0, s1, s2, s3, w0;\n\t"
        "ld.global.nc.v4.u32 {m0, m1, m2, m3}, [%7];\n\t"
        "add.u32        T0, %5, m0;   add.u32 T1, %5, m1;   add.u32 T2, %5, m2;   add.u32 T3, %5, m3;\n\t"
        "shl.b32        a0, T0, 20;   shr.u32 b0, T0, 7;    lop3.b32 a0, %6, a0, b0, 0x96;\n\t"
        "shl.b32        a1, T1, 20;   shr.u32 b1, T1, 7;    lop3.b32 a1, %6, a1, b1, 0x96;\n\t"
        "shl.b32        a2, T2, 20;   shr.u32 b2, T2, 7;    lop3.b32 a2, %6, a2, b2, 0x96;\n\t"
        "shl.b32        a3, T3, 20;   shr.u32 b3, T3, 7;    lop3.b32 a3, %6, a3, b3, 0x96;\n\t"
        "mul.lo.u32     h0, a0, 0x4cc447ac; mul.lo.u32 h1, a1, 0x4cc447ac;\n\t"
        "mul.lo.u32     h2, a2, 0x4cc447ac; mul.lo.u32 h3, a3, 0x4cc447ac;\n\t"
        "and.b32        i0, h0, 16380; shr.u32 j0, h0, 12;  and.b32 j0, j0, 16380;\n\t"
        "and.b32        i1, h1, 16380; shr.u32 j1, h1, 12;  and.b32 j1, j1, 16380;\n\t"
        "and.b32        i2, h2, 16380; shr.u32 j2, h2, 12;  and.b32 j2, j2, 16380;\n\t"
        "and.b32        i3, h3, 16380; shr.u32 j3, h3, 12;  and.b32 j3, j3, 16380;\n\t"
        "ld.shared.u32  r0, [i0+65536]; ld.shared.u32 s0, [j0+81920];\n\t"
        "ld.shared.u32  r1, [i1+65536]; ld.shared.u32 s1, [j1+81920];\n\t"
        "ld.shared.u32  r2, [i2+65536]; ld.shared.u32 s2, [j2+81920];\n\t"
        "ld.shared.u32  r3, [i3+65536]; ld.shared.u32 s3, [j3+81920];\n\t"
        "lop3.b32       %0, %9, r0, s0, 0x96;\n\t"
        "lop3.b32       %1, %9, r1, s1, 0x96;\n\t"
        "lop3.b32       %2, %9, r2, s2, 0x96;\n\t"
        "lop3.b32       %3, %9, r3, s3, 0x96;\n\t"
        "shr.u32        i0, %0, 16;\n\t"
        "shr.u32        i1, %1, 16;\n\t"
        "shr.u32        i2, %2, 16;\n\t"
        "shr.u32        i3, %3, 16;\n\t"
        "ld.shared.u32  r0, [i0];\n\t"
        "ld.shared.u32  r1, [i1];\n\t"
        "ld.shared.u32  r2, [i2];\n\t"
        "ld.shared.u32  r3, [i3];\n\t"
        "shf.l.wrap.b32 r3, 0, r3, %3; shr.u32 w0, r3, 31;\n\t"
        "shf.l.wrap.b32 r2, 0, r2, %2; shf.l.clamp.b32 w0, r2, w0, 1;\n\t"
        "shf.l.wrap.b32 r1, 0, r1, %1; shf.l.clamp.b32 w0, r1, w0, 1;\n\t"
        "shf.l.wrap.b32 r0, 0, r0, %0; shf.l.clamp.b32 w0, r0, w0, 1;\n\t"
        "and.b32        %4, w0, %8;\n\t"
        "}"
        : "=&r"(pk0), "=&r"(pk1), "=&r"(pk2), "=&r"(pk3), "=r"(mask4)
        : "r"(B0_20), "r"(c0), "l"(lp), "r"(act4), "r"(bias)
    );
}

D void ptx_probe14_lr_x2(u B0_20, u c0, const u* lp, u act2, u bias,
                         u& m0, u& m1, u& pk0, u& pk1, u& mask2) {
    asm(
        "{\n\t"
        ".reg .u32 T0, T1, a0, a1, b0, b1, h0, h1, i0, i1, j0, j1, r0, r1, s0, s1, w0;\n\t"
        "ld.global.nc.v2.u32 {%0, %1}, [%7];\n\t"
        "add.u32        T0, %5, %0;   add.u32 T1, %5, %1;\n\t"
        "shl.b32        a0, T0, 20;   shr.u32 b0, T0, 7;    lop3.b32 a0, %6, a0, b0, 0x96;\n\t"
        "shl.b32        a1, T1, 20;   shr.u32 b1, T1, 7;    lop3.b32 a1, %6, a1, b1, 0x96;\n\t"
        "mul.lo.u32     h0, a0, 0x4cc447ac; mul.lo.u32 h1, a1, 0x4cc447ac;\n\t"
        "and.b32        i0, h0, 16380; shr.u32 j0, h0, 12;  and.b32 j0, j0, 16380;\n\t"
        "and.b32        i1, h1, 16380; shr.u32 j1, h1, 12;  and.b32 j1, j1, 16380;\n\t"
        "ld.shared.u32  r0, [i0+65536]; ld.shared.u32 s0, [j0+81920];\n\t"
        "ld.shared.u32  r1, [i1+65536]; ld.shared.u32 s1, [j1+81920];\n\t"
        "lop3.b32       %2, %9, r0, s0, 0x96;\n\t"
        "lop3.b32       %3, %9, r1, s1, 0x96;\n\t"
        "shr.u32        i0, %2, 16;\n\t"
        "shr.u32        i1, %3, 16;\n\t"
        "ld.shared.u32  r0, [i0];\n\t"
        "ld.shared.u32  r1, [i1];\n\t"
        "shf.l.wrap.b32 r1, 0, r1, %3; shr.u32 w0, r1, 31;\n\t"
        "shf.l.wrap.b32 r0, 0, r0, %2; shf.l.clamp.b32 w0, r0, w0, 1;\n\t"
        "and.b32        %4, w0, %8;\n\t"
        "}"
        : "=&r"(m0), "=&r"(m1), "=&r"(pk0), "=&r"(pk1), "=r"(mask2)
        : "r"(B0_20), "r"(c0), "l"(lp), "r"(act2), "r"(bias)
    );
}

D void flush_hits14(u n, u tid, const u* __restrict__ q_ptr,
                    const u* __restrict__ values_l_M1,
                    const u* __restrict__ heads, const u* __restrict__ next,
                    U* cands, u* ncands) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
    constexpr u M1_lo = (u)M1, M1_hi = (u)(M1 >> 32), M2_lo = (u)M2, I1_lo = (u)I1;
    u lane = tid & 31u;
    if (lane < n) {
        u sh_mb = SH_MB + (tid >> 5) * 64u;
        u pk, r_B0_20, r_c0, l_idx;
        asm volatile("ld.global.lu.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(pk), "=r"(r_B0_20), "=r"(r_c0), "=r"(l_idx) : "l"(q_ptr + lane * 4u) : "memory");
        u bs    = (pk >> 13) & 3u;
        u key   = ((pk & 31u) ^ 31u) | ((pk >> 16) << 3);
        u item  = heads[key];
        u drb   = ld_sh_u32(sh_mb + bs * 16u + 8u);
        u delta = drb & L14;
        u w0    = item & 0x7FFFu;
        u wd0   = w0 - delta;
        if (wd0 <= L14 || (item & 0x80000000u)) {
            u w19     = (pk >> 5) & 0xFFu;
            u refl    = 0u - ((drb >> 14) & 1u);
            u b_mid14 = drb >> 15;

            u midM1 = values_l_M1[l_idx];
            u T = r_B0_20 + midM1;
            u c23 = (r_c0 ^ (T << 20) ^ (T >> 7)) & 0x7FFFFFu;
            u t_sh3 = T >> 3;
            u t_hi2 = T >> 30;
            u mid_rec = (midM1 * I1_lo) & 1023u;
            u carry_T = (T < r_B0_20) ? 1u : 0u;
            u mid_hi7 = (umulhi(mid_rec, M1_lo) + mid_rec * M1_hi) & 127u;
            u be50_58 = t_hi2 | ((((r_c0 >> 25) + carry_T + mid_hi7) & 127u) << 2);

            while (1) {
                u w = item & 0x7FFFu;
                u wd = w - delta;
                if (wd <= L14) {
                    u vb = (wd ^ refl) ^ b_mid14;
                    u bp50_58 = (be50_58 + vb) & 511u;
                    u dc32 = c23 | (((t_sh3 ^ bp50_58) & 511u) << 23);
                    u dh32 = M2_lo * dc32;
                    u tag8 = (w19 ^ ld_sh_u8(SH_R2 + (dh32 >> 23))) & 0xFFu;
                    if (tag8 == ((item >> 15) & 0xFFu)) {
                        u b_lo = ld_sh_u32(sh_mb + bs * 16u);
                        u b_hi = ld_sh_u32(sh_mb + bs * 16u + 4u);
                        U b = (U)b_lo | ((U)b_hi << 32);
                        u cur_nc;
                        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(cur_nc) : "l"(ncands));
                        if (cur_nc <= MAX_CANDS) {
                            u pos = atomic_add_g(ncands, 1u);
                            if (pos < MAX_CANDS) cands[pos] = b | ((U)vb << 50);
                        }
                    }
                }
                if (!(item & 0x80000000u)) break;
                item = next[w];
            }
        }
    }
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

K LAUNCH_1024
void probe_wave(const Lookups* __restrict__ tab, const Base* __restrict__ bases, const Job* __restrict__ jobs,
                const RangeL* __restrict__ ranges_l, const RangeR* __restrict__ ranges_r,
                const u* __restrict__ values_l_M1, const uint16_t* __restrict__ values_r,
                const u* __restrict__ all_heads, const u* __restrict__ all_next, const u* __restrict__ all_filters,
                u* __restrict__ slot_m, U* cands, u* ncands, u* d_q, u wave_start, u wn, u B) {
    u slot = BID % wn;
    u tid = TID;
    const u* g_flt = all_filters + (U)slot * (HEADS / 32u);
    for (u i = tid; i < (HEADS / 32u); i += PROBE_THR) st_sh_u32(SH_FLT + i * 4u, g_flt[i]);
    for (u i = tid; i < 4096u; i += PROBE_THR) {
        st_sh_u32(SH_R0 + i * 4u, tab->R0[i]);
        st_sh_u32(SH_R1 + i * 4u, tab->R1[i]);
    }
    if (tid < 512u) st_sh_u8(SH_R2 + tid, tab->R2[tid]);
    SYNC();

    u* q_ptr = d_q + ((U)BID * 32u + (tid >> 5)) * 128u;
    const u* heads = all_heads + (U)slot * HEADS;
    const u* next  = all_next  + (U)slot * MAX_WIDTH;
    u lt = lanemask_lt();
    u qst = 3u; // bits 0..1: cur_bs, bits 4..7: b_used, bits 8..15: q_cnt

    while (1) {
        u m = 0;
        if ((tid & 31u) == 0u) m = atomic_add_g(slot_m + slot, 1u);
        m = shfl_idx(m, 0);
        if (m >= jobs[wave_start + slot].end * 64u) break;

        u q_cnt = qst >> 8, b_used = (qst >> 4) & 15u, cur_bs = qst & 3u;
        if (q_cnt == 0u) b_used = 0u;
        if (b_used == 4u) {
            flush_hits14(q_cnt, tid, q_ptr, values_l_M1, heads, next, cands, ncands);
            q_cnt = 0u; b_used = 0u;
        }
        cur_bs = (cur_bs + 1u) & 3u;
        b_used++;
        qst = (q_cnt << 8) | (b_used << 4) | cur_bs;

        Base base = bases[m >> 6];
        U b = base_b8(base, m & 63u);
        U A = (b * I1) & L50;
        u Q = (u)(A >> 34), P = ((u)(A >> 4) ^ Q) & L16;
        u P0 = P + ((u)(G >> 4) & L16), Q0 = Q + ((u)(G >> 34) & L16);
        u fp = carry_type16(P0), fq = carry_type16(Q0);
        u al = (u)(A >> 20) & 1023u, ah = (u)(A >> 30) & 15u, az = (u)A & 15u;
        u top16 = ((ah * 16u + az) * 3u + fp) * 3u + fq;
        u bias = (base.bias ^ ((m & 1u) ? tab->flip : 0u)) | (cur_bs << 13);
        u refl_bit = base.shift >> 16, delta = base.shift & L14, b_mid14 = (u)(b >> 23) & L14;
        u parity23 = ((B ^ refl_bit) & 1u);
        U off = ((G >> 50) * M1 - ((A * M1) >> 50)) << 50;

        if ((tid & 31u) == 0u) {
            u sh_mb = SH_MB + (tid >> 5) * 64u;
            st_sh_u32(sh_mb + cur_bs * 16u, (u)b);
            st_sh_u32(sh_mb + cur_bs * 16u + 4u, (u)(b >> 32));
            st_sh_u32(sh_mb + cur_bs * 16u + 8u, delta | (refl_bit << 14) | (b_mid14 << 15));
            st_sh_u32(sh_mb + cur_bs * 16u + 12u, (P0 & L16) | ((Q0 & L16) << 16));
        }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");

        u meta = fp | (fq << 2) | (al << 4) | (parity23 << 14) | (top16 << 15);
        u off_hi14 = (u)(off >> 50);

        u first_pq = ((fp == 1u) ? 2u : 0u) | ((fq == 1u) ? 1u : 0u);
        u last_pq  = ((fp != 0u) ? 2u : 0u) | ((fq != 0u) ? 1u : 0u);

        for (u pq = first_pq; pq <= last_pq; pq++) {
            u fp_ = meta & 3u, fq_ = (meta >> 2) & 3u;
            if ((fp_ != 2u && fp_ != (pq >> 1)) || (fq_ != 2u && fq_ != (pq & 1u))) continue;
            for (u z = pq * 4u; z < pq * 4u + 4u; z++) {
                RangeL rl = ranges_l[((meta >> 4) & 1023u) * 16u + z];
                RangeR rr = ranges_r[((meta >> 15) << 4) + z];
                u lc = rl.count, rc = rr.count;
                if (!lc || !rc) continue;
                u lane = tid & 31u;
                u rB = 0u, rC = 0u;
                if (lane < rc) {
                    u pq0 = ld_sh_u32(SH_MB + (tid >> 5) * 64u + (qst & 3u) * 16u + 12u);
                    u t = values_r[rr.start + lane];
                    u Pp = ((pq0 & L16) + (t >> 9)) & L16;
                    u Qp = ((pq0 >> 16) + ((t >> 8) & 1u)) & L16;
                    U e0 = U(t & 15u) | (U(Pp ^ Qp) << 4) | (U((t >> 4) & 15u) << 30) | (U(Qp) << 34);
                    U add = ((U)off_hi14 + ((U)(pq & 1u) * M1)) << 50;
                    U B0 = e0 * M1 + add;
                    rB = (u)(B0 >> 20);
                    rC = ((u)B0 & 0xFFFFFu) | (((meta >> 14) & 1u) << 23) | (((u)(B0 >> 52) & 127u) << 25);
                }
                u is8 = (rc <= 8u) ? 1u : 0u;
                u my_row = is8 ? (lane & 7u) : (lane & 15u);
                u col_off = is8 ? (lane >> 3) : (lane >> 4);
                u B0_20 = shfl_idx(rB, my_row), c0 = shfl_idx(rC, my_row);
                u row_ok = (my_row < rc) ? 15u : 0u;
                u step = is8 ? 4u : 2u;

                u stride4 = step * 4u;
                u stride8 = step * 8u;
                u l_idx8  = rl.start + col_off * 8u;
                u col = 0u;
                // Hot interior x8 loop: ZERO LDG in ballot append (stores 32-bit l_idx8 + p!)
                for (; col + stride8 <= lc; col += stride8, l_idx8 += stride8) {
                    const u* lp8 = values_l_M1 + l_idx8;
                    u pk0, pk1, pk2, pk3, pk4, pk5, pk6, pk7, ma, mb;
                    ptx_probe14_lr_x4_nom_raw(B0_20, c0, lp8,      bias, pk0, pk1, pk2, pk3, ma);
                    ptx_probe14_lr_x4_nom_raw(B0_20, c0, lp8 + 4u, bias, pk4, pk5, pk6, pk7, mb);
                    u mask8 = (my_row < rc) ? (ma | (mb << 4)) : 0u;
                    while (u any_m = ballot_sync(mask8)) {
                        u k = popc32(any_m);
                        u qc = qst >> 8;
                        if (qc + k > 32u) {
                            flush_hits14(qc, tid, q_ptr, values_l_M1, heads, next, cands, ncands);
                            qst = (1u << 4) | (qst & 3u);
                            qc = 0u;
                        }
                        if (mask8) {
                            u pos = qc + popc32(any_m & lt);
                            u p = bfind32(mask8);
                            mask8 ^= (1u << p);
                            u pk_lo = (p & 2u) ? ((p & 1u) ? pk3 : pk2) : ((p & 1u) ? pk1 : pk0);
                            u pk_hi = (p & 2u) ? ((p & 1u) ? pk7 : pk6) : ((p & 1u) ? pk5 : pk4);
                            u pk_s  = (p & 4u) ? pk_hi : pk_lo;
                            asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                                :: "l"(q_ptr + pos * 4u), "r"(pk_s), "r"(B0_20), "r"(c0), "r"(l_idx8 + p) : "memory");
                        }
                        qst += (k << 8);
                    }
                }
                if (col + stride4 <= lc) {
                    u l_idx4 = rl.start + col + col_off * 4u;
                    u pk0, pk1, pk2, pk3, mask4;
                    ptx_probe14_lr_x4_nom(B0_20, c0, values_l_M1 + l_idx4, row_ok, bias, pk0, pk1, pk2, pk3, mask4);
                    col += stride4;
                    while (u any_m = ballot_sync(mask4)) {
                        u k = popc32(any_m);
                        u qc = qst >> 8;
                        if (qc + k > 32u) {
                            flush_hits14(qc, tid, q_ptr, values_l_M1, heads, next, cands, ncands);
                            qst = (1u << 4) | (qst & 3u);
                            qc = 0u;
                        }
                        if (mask4) {
                            u pos = qc + popc32(any_m & lt);
                            u p = bfind32(mask4);
                            mask4 ^= (1u << p);
                            u pk_s = (p == 0u) ? pk0 : (p == 1u) ? pk1 : (p == 2u) ? pk2 : pk3;
                            asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                                :: "l"(q_ptr + pos * 4u), "r"(pk_s), "r"(B0_20), "r"(c0), "r"(l_idx4 + p) : "memory");
                        }
                        qst += (k << 8);
                    }
                }
                if (col < lc) {
                    u pk0 = 0u, pk1 = 0u, pk2 = 0u, pk3 = 0u, mask4 = 0u, l_idxt = rl.start;
                    if (col + step * 2u < lc) {
                        u c0_i = col + col_off * 4u;
                        u rem_n = (lc > c0_i) ? (lc - c0_i) : 0u;
                        u act4 = row_ok & (0xF7310u >> (((rem_n < 4u) ? rem_n : 4u) << 2));
                        if (rem_n) l_idxt = rl.start + c0_i;
                        ptx_probe14_lr_x4_nom(B0_20, c0, values_l_M1 + l_idxt, act4, bias,
                                              pk0, pk1, pk2, pk3, mask4);
                    } else {
                        u c0_i = col + col_off * 2u;
                        u rem_n = (lc > c0_i) ? (lc - c0_i) : 0u;
                        u act2 = (row_ok & 3u) & ((rem_n >= 2u) ? 3u : rem_n);
                        if (rem_n) l_idxt = rl.start + c0_i;
                        u tm0, tm1;
                        ptx_probe14_lr_x2(B0_20, c0, values_l_M1 + l_idxt, act2, bias,
                                          tm0, tm1, pk0, pk1, mask4);
                    }
                    while (u any_m = ballot_sync(mask4)) {
                        u k = popc32(any_m);
                        u qc = qst >> 8;
                        if (qc + k > 32u) {
                            flush_hits14(qc, tid, q_ptr, values_l_M1, heads, next, cands, ncands);
                            qst = (1u << 4) | (qst & 3u);
                            qc = 0u;
                        }
                        if (mask4) {
                            u pos = qc + popc32(any_m & lt);
                            u p = bfind32(mask4);
                            mask4 ^= (1u << p);
                            u pk_s = (p == 0u) ? pk0 : (p == 1u) ? pk1 : (p == 2u) ? pk2 : pk3;
                            asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                                :: "l"(q_ptr + pos * 4u), "r"(pk_s), "r"(B0_20), "r"(c0), "r"(l_idxt + p) : "memory");
                        }
                        qst += (k << 8);
                    }
                }
            }
        }
    }
    if ((qst >> 8) > 0u) {
        flush_hits14(qst >> 8, tid, q_ptr, values_l_M1, heads, next, cands, ncands);
    }
}
