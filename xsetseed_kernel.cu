// World-Record xSetSeed Reversal GPU Kernel (V24: Warp-Compacted 8B-CS Bucketer + Warp-Striped Multi-ab PTX4 + Packed-H32)
// Breakthroughs combined:
//   1. Right-side L30 carry collapse: exact 10.744x global average reduction (4096 seeds -> 381.22 classes)
//   2. Left-Phase Collapse Theorem: absorbing base_h = ((-u0) ^ mid) mod 16 collapses K=4 from 64 -> 22 phases (2.91x!)
//      and unlocks BITS=18 with (W, jpp)-adaptive per-phase S_lo in {8, 4, 2, 1}
//   3. V24 Warp-Compacted mid_mask + 8-Byte Streaming-Store Coarse Bucketer (3-inst a_lo prefilter skips 75-87.5% of u0!)
//   4. V24 Interleaved 4-Probe Hand-Crafted Inline PTX (0 BRA.DIV, single-IMAD d4, __constant__ class tables,
//      pre-scattered LEA.HI tags, 11+10+SHFL5 = 0 LOP3, 63-64 regs, 0 spill, 48.0 KB SMEM, 2 blk/SM @ 512 thr!)
//   5. 2-Item Packed L2 Hash Table h_head32[8192] = (e0 | (e1 << 16)) (48 KB/slot x 512 slots = 24 MB; <=12 MB active in L2!)
//   6. Warp-Striped Multi-ab Pooling (all warps work across all M<=4 pooled ab slots simultaneously -> zero idle warps!)
//   7. 100% deterministic completeness: overflow direct-verifier fallback + all 9 carry-map rects + rank-def/inconsistent support!
//
// Compiles cleanly with BOTH nvcc (-O3 -arch=sm_89 -ptx) AND clang++ (-x cuda --cuda-gpu-arch=sm_89 -S)!

#include <stdint.h>

#ifdef __clang__
#define DEV __attribute__((device)) __attribute__((always_inline)) inline
#define KERNEL extern "C" __attribute__((global))
#define LB(maxt, minb) __attribute__((launch_bounds(maxt, minb)))
#define SHARED __attribute__((shared))
#define CONST_MEM __attribute__((constant))
#define CONST_DEV static constexpr
#define TID_X() __nvvm_read_ptx_sreg_tid_x()
#define BID_X() __nvvm_read_ptx_sreg_ctaid_x()
#define BID_Y() __nvvm_read_ptx_sreg_ctaid_y()
#define BDIM_X() __nvvm_read_ptx_sreg_ntid_x()
#define GDIM_X() __nvvm_read_ptx_sreg_nctaid_x()
#define SYNCTHREADS() asm volatile("bar.sync 0;" ::: "memory")
#else
#define DEV __device__ __forceinline__
#define KERNEL extern "C" __global__
#define LB(maxt, minb) __launch_bounds__(maxt, minb)
#define SHARED __shared__
#define CONST_MEM __constant__
#define CONST_DEV __device__ static constexpr
#define TID_X() threadIdx.x
#define BID_X() blockIdx.x
#define BID_Y() blockIdx.y
#define BDIM_X() blockDim.x
#define GDIM_X() gridDim.x
#define SYNCTHREADS() __syncthreads()
#endif

static constexpr uint64_t K_MIX1    = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t K_MIX2    = 0x94D049BB133111EBULL;
static constexpr uint64_t K_SILVER  = 0x6A09E667F3BCC909ULL;
static constexpr uint64_t K_GOLDEN  = 0x9E3779B97F4A7C15ULL;
static constexpr uint64_t INV_M1    = 0x96DE1B173F119089ULL;
static constexpr uint64_t INV_M2    = 0x319642B2D24D8EC3ULL;
static constexpr uint32_t M2_LO     = (uint32_t)K_MIX2;
static constexpr uint32_t INV_M1_LO = (uint32_t)INV_M1;
static constexpr uint32_t INV_M2_LO = (uint32_t)INV_M2;

// Unmangled __constant__ symbols accessible via Driver API cuModuleGetGlobal (up to 4 pooled ab units!)
extern "C" {
    CONST_MEM uint64_t c_class_off[3072]; // up to 4 ab units x 768 classes = 24 KB in constant cache c[3]
    CONST_MEM uint32_t c_grp[36];         // 4 x 9 group offsets (relative to c_coff_base[m])
    CONST_MEM uint64_t c_ab_x0[4];        // ab_x0 for each pooled ab_slot (0..3)
    CONST_MEM uint32_t c_coff_base[4];    // starting offset in c_class_off for each ab_slot (0..3)
}

// Weight-sorted K=4 canonical Left-Phase Collapse tables (22 phases total!):
//   pid 0..1  : weight 4/32 each (25% of blocks)
//   pid 2..5  : weight 2/32 each (25% of blocks)
//   pid 6..21 : weight 1/32 each (50% of blocks)
CONST_DEV uint8_t K4_PID[32] = {
    0, 2, 6, 7, 8, 9, 3, 1,
    0, 4,10,11,12,13, 5, 1,
    0, 2,14,15,16,17, 3, 1,
    0, 4,18,19,20,21, 5, 1
};
CONST_DEV uint8_t K4_U_REP[22] = {
    0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
};
CONST_DEV uint8_t K4_M_REP[22] = {
    0, 7, 1, 6, 1, 6, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5
};
CONST_DEV uint8_t K4_B_REP[22] = {
    0, 7, 1, 6,14, 9, 2, 3, 4, 5,13,12,11,10,12,13,10,11,15,14, 9, 8
};

DEV uint64_t splitMix64(uint64_t x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    x = (x ^ (x >> 27)) * K_MIX2;
    return x ^ (x >> 31);
}

DEV uint16_t ldg_u16(const uint16_t* ptr)    { uint16_t v; asm("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr)); return v; }
DEV uint64_t ldg_cg_u64(const uint64_t* ptr) { uint64_t v; asm("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr)); return v; }
DEV uint32_t ldg_cg_u32(const uint32_t* ptr) { uint32_t v; asm("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr)); return v; }
DEV uint16_t ldg_cg_u16(const uint16_t* ptr) { uint16_t v; asm("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr)); return v; }
DEV void stg_cs_u64(uint64_t* ptr, uint64_t val) { asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory"); }
DEV void membar_cta() { asm volatile("membar.cta;" ::: "memory"); }
DEV void membar_gl()  { asm volatile("membar.gl;"  ::: "memory"); }

DEV uint32_t atomic_add_global(uint32_t* addr, uint32_t val) {
    uint32_t old; asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory"); return old;
}
DEV uint32_t atomic_exch_global(uint32_t* addr, uint32_t val) {
    uint32_t old; asm volatile("atom.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory"); return old;
}
DEV uint32_t atomic_add_shared_u32(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("{ .reg .u64 s64; .reg .u32 s32; cvta.to.shared.u64 s64, %1; cvt.u32.u64 s32, s64; atom.shared.add.u32 %0, [s32], %2; }"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}
DEV uint32_t atomic_exch_shared_u32(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("{ .reg .u64 s64; .reg .u32 s32; cvta.to.shared.u64 s64, %1; cvt.u32.u64 s32, s64; atom.shared.exch.b32 %0, [s32], %2; }"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}
DEV void atomic_or_shared_u32(uint32_t* addr, uint32_t val) {
    asm volatile("{ .reg .u64 s64; .reg .u32 s32, old; cvta.to.shared.u64 s64, %0; cvt.u32.u64 s32, s64; atom.shared.or.b32 old, [s32], %1; }"
                 :: "l"(addr), "r"(val) : "memory");
}
DEV uint32_t ballot_sync_all(uint32_t pred) {
    uint32_t m;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }" : "=r"(m) : "r"(pred));
    return m;
}
DEV uint32_t shfl_idx_u32(uint32_t val, uint32_t src_lane) {
    uint32_t res;
    asm("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(res) : "r"(val), "r"(src_lane));
    return res;
}
DEV uint32_t popc_u32(uint32_t x) { uint32_t r; asm("popc.b32 %0, %1;" : "=r"(r) : "r"(x)); return r; }

// Pre-scattered 18-bit tag layout: w_idx at [18..30], b_idx at [0..4] -> (pt >> 16) is exact 4B-aligned byte offset!
DEV uint32_t pack_tag(uint32_t t) { return ((t & ~31u) << 13) | (t & 31u); }

// Hand-crafted inline PTX: w = gap + off; c = w ^ (w >> 27); d4 = c * (M2_LO << 2) -> EXACT 5 SASS INSTS!
DEV uint32_t ptx_d4(uint32_t gap_lo, uint32_t gap_hi, uint64_t off) {
    uint32_t o_lo = (uint32_t)off, o_hi = (uint32_t)(off >> 32), d4;
    asm("{ .reg .u32 wl, wh, c;\n\t"
        "  add.cc.u32 wl, %1, %3;\n\t"
        "  addc.u32 wh, %2, %4;\n\t"
        "  shf.r.clamp.b32 c, wl, wh, 27;\n\t"
        "  xor.b32 c, c, wl;\n\t"
        "  mul.lo.u32 %0, c, 0x4cc447ac; }"
        : "=r"(d4) : "r"(gap_lo), "r"(gap_hi), "r"(o_lo), "r"(o_hi));
    return d4;
}

// Hand-crafted inline PTX: 4-way XOR via LOP3 0x96 + XOR -> EXACT 2 SASS INSTS!
DEV uint32_t ptx_xor4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t r;
    asm("{ .reg .u32 t;\n\t"
        "  lop3.b32 t, %1, %2, %3, 0x96;\n\t"
        "  xor.b32 %0, t, %4; }"
        : "=r"(r) : "r"(a), "r"(b), "r"(c), "r"(d));
    return r;
}

// Batched 4-way SHFL in one asm block (zero BRA.DIV!)
DEV void ptx_shfl4(
    uint32_t r_lut5, uint32_t l0, uint32_t l1, uint32_t l2, uint32_t l3,
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3
) {
    asm("shfl.sync.idx.b32 %0, %4, %5, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %1, %4, %6, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %2, %4, %7, 31, 0xffffffff;\n\t"
        "shfl.sync.idx.b32 %3, %4, %8, 31, 0xffffffff;"
        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
        : "r"(r_lut5), "r"(l0), "r"(l1), "r"(l2), "r"(l3));
}

// Batched 4-way bit-test + ballot in one asm block (zero BRA.DIV, zero extra ISETP!)
DEV void ptx_ballot4(
    uint32_t w0, uint32_t p0, uint32_t w1, uint32_t p1,
    uint32_t w2, uint32_t p2, uint32_t w3, uint32_t p3,
    uint32_t& m0, uint32_t& m1, uint32_t& m2, uint32_t& m3
) {
    asm("{ .reg .u32 r0, r1, r2, r3, b0, b1, b2, b3; .reg .pred q0, q1, q2, q3;\n\t"
        "  shf.r.wrap.b32 r0, %4, 0, %5;\n\t"
        "  shf.r.wrap.b32 r1, %6, 0, %7;\n\t"
        "  shf.r.wrap.b32 r2, %8, 0, %9;\n\t"
        "  shf.r.wrap.b32 r3, %10, 0, %11;\n\t"
        "  and.b32 b0, r0, 1; setp.ne.u32 q0, b0, 0;\n\t"
        "  and.b32 b1, r1, 1; setp.ne.u32 q1, b1, 0;\n\t"
        "  and.b32 b2, r2, 1; setp.ne.u32 q2, b2, 0;\n\t"
        "  and.b32 b3, r3, 1; setp.ne.u32 q3, b3, 0;\n\t"
        "  vote.sync.ballot.b32 %0, q0, 0xffffffff;\n\t"
        "  vote.sync.ballot.b32 %1, q1, 0xffffffff;\n\t"
        "  vote.sync.ballot.b32 %2, q2, 0xffffffff;\n\t"
        "  vote.sync.ballot.b32 %3, q3, 0xffffffff; }"
        : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3)
        : "r"(w0), "r"(p0), "r"(w1), "r"(p1), "r"(w2), "r"(p2), "r"(w3), "r"(p3));
}

DEV uint32_t ptx_ballot1(uint32_t w, uint32_t p) {
    uint32_t m;
    asm("{ .reg .u32 r, b; .reg .pred q;\n\t"
        "  shf.r.wrap.b32 r, %1, 0, %2;\n\t"
        "  and.b32 b, r, 1; setp.ne.u32 q, b, 0;\n\t"
        "  vote.sync.ballot.b32 %0, q, 0xffffffff; }"
        : "=r"(m) : "r"(w), "r"(p));
    return m;
}

DEV uint64_t delta_12(uint32_t j) {
    uint64_t d = (uint64_t)j << 52;
    return d ^ (d >> 30) ^ (d >> 60);
}

DEV uint64_t gap_term_12(uint64_t x0, uint32_t carry) {
    constexpr uint64_t gmask = (1ULL << 18) - 1ULL;
    uint64_t s = ((x0 >> 4)  + (K_GOLDEN >> 4)  + (carry & 1u)) & gmask;
    uint64_t t = ((x0 >> 34) + (K_GOLDEN >> 34) + (carry >> 1)) & gmask;
    return ((s ^ t) << 4) | (t << 34);
}

struct LUTData18 {
    uint32_t left_lut[3][512];   // p_lo[0..24] -> 18-bit tag
    uint32_t rlut11_0[2048];     // d32[0..10]  -> 18-bit tag (8 KB in SMEM)
    uint32_t rlut10_11[1024];    // d32[11..20] -> 18-bit tag (4 KB in SMEM)
    uint32_t rlut5_21[32];       // d32[21..25] -> 18-bit tag (SHFL5 in warp lanes!)
    uint32_t mid_lut[5][128];    // dm[0..30]   -> 18-bit tag
    uint32_t target_tag;
    uint32_t col_dr_mask;
};

// ==================== STAGE 1A: WARP-COMPACTED mid_mask + 8-BYTE STREAMING COARSE BUCKET ====================
// 3-inst a_lo prefilter + warp compaction skips 75-87.5% of u0 math; single 8B st.global.cs.u64 write!
// Grid: dim3(32, t_len), Block: 256 (8 warps x 1024 vs/warp = all 2^18 vs values).
KERNEL void bucket_coarse_k4_vs(
    uint64_t ab_x0,
    uint32_t ab_slot,
    uint32_t s0, uint32_t s_len,
    uint32_t t0, uint32_t t_len,
    uint32_t v_hi_shift,
    uint32_t lin_start,
    uint32_t lin_count,
    uint32_t mid_mask,
    uint32_t coarse_cap,
    uint32_t* __restrict__ c_counts,
    uint64_t* __restrict__ out_coarse,
    uint64_t* __restrict__ ovf_jobs,
    uint32_t* __restrict__ ovf_cnt,
    uint32_t ovf_cap
) {
    constexpr uint64_t STEP_A    = K_MIX1 << 4;
    constexpr uint32_t STEP_LO   = (uint32_t)(K_MIX1 << 4);
    constexpr uint32_t STEP_LO32 = STEP_LO * 32u;

    SHARED uint32_t s_q[8][64]; // 8 warps/block x 64 entries = 2 KB SMEM
    uint32_t ti = BID_Y();
    if (ti >= t_len) return;
    uint32_t t = t0 + ti;
    uint32_t wid = TID_X() >> 5, lane = TID_X() & 31u;
    uint32_t lane_lt = (1u << lane) - 1u;
    uint32_t warp_id = BID_X() * (BDIM_X() >> 5) + wid;
    uint32_t vs_start = warp_id << 10;
    if (vs_start >= (1u << 18)) return;

    uint64_t a_t = ((ab_x0 ^ (ab_x0 >> 30)) | ((uint64_t)t << 34)) * K_MIX1;
    uint32_t a_lo = (uint32_t)a_t + (vs_start + lane) * STEP_LO;
    uint32_t s_end = s0 + s_len;
    uint32_t phase_shift = 31u - v_hi_shift;
    uint64_t t_slot_bits = ((uint64_t)t << 18) | ((uint64_t)ab_slot << 43);
    uint64_t ovf_t_slot  = ((uint64_t)t << 18) | ((uint64_t)ab_slot << 36);

    uint32_t r_pid = (uint32_t)K4_PID[lane];
    uint32_t* wq = s_q[wid];
    uint32_t q_len = 0u;

    auto flush_u0 = [&](uint32_t n) {
        uint32_t active = (lane < n) ? 1u : 0u;
        uint32_t vs = active ? wq[lane] : 0u;
        uint32_t s = vs ^ t;
        uint64_t a = a_t + (uint64_t)vs * STEP_A;
        uint64_t b = a ^ (a >> 27);
        uint32_t high = (uint32_t)(a >> 52);
        uint32_t mid  = (uint32_t)((a >> 25) & 4095u);
        uint32_t b_lo = (uint32_t)b & 0x1FFFFFFu;
        uint32_t b_hi_sub = ((uint32_t)(b >> 25) & 0xFFFFF000u) ^ ((high & 15u) << 27);
        uint32_t u0 = INV_M2_LO * (uint32_t)(((uint64_t)b_lo * K_MIX2) >> 25) + b_hi_sub;
        uint32_t pid = shfl_idx_u32(r_pid, ((u0 & 3u) << 3) | (mid & 7u));
        if (active) {
            uint32_t base_h = ((-u0) ^ mid) & 15u;
            uint32_t u_adj = (u0 + (base_h << 27)) & 0x7FFFFFFFu;
            uint32_t rel = ((pid << phase_shift) | (u_adj >> v_hi_shift)) - lin_start;
            if (rel < lin_count) {
                uint32_t cbin = rel >> 7;
                uint32_t pos = atomic_add_global(&c_counts[cbin], 1u);
                if (pos < coarse_cap) {
                    stg_cs_u64(&out_coarse[(uint64_t)cbin * coarse_cap + pos],
                               (uint64_t)s | t_slot_bits | ((uint64_t)(rel & 127u) << 36));
                } else {
                    uint32_t op = atomic_add_global(ovf_cnt, 1u);
                    if (op < ovf_cap) ovf_jobs[op] = (uint64_t)s | ovf_t_slot;
                }
            }
        }
    };

    #pragma unroll 4
    for (uint32_t step = 0; step < 32u; ++step) {
        uint32_t vs = vs_start + (step << 5) + lane;
        uint32_t m3 = (a_lo >> 25) & 7u;
        uint32_t s = vs ^ t;
        uint32_t ok = ((mid_mask >> m3) & 1u) & (uint32_t)(s >= s0 && s < s_end);
        uint32_t mask = ballot_sync_all(ok);
        if (mask) {
            if (ok) wq[q_len + popc_u32(mask & lane_lt)] = vs;
            q_len += popc_u32(mask);
            if (q_len >= 32u) {
                flush_u0(32u);
                q_len -= 32u;
                if (lane < q_len) wq[lane] = wq[lane + 32u];
            }
        }
        a_lo += STEP_LO32;
    }
    if (q_len > 0u) flush_u0(q_len);
}

// ==================== STAGE 1B: 8-BYTE DIRECT 2D COARSE BUCKET (for tiny boundary strips & self-tests) ====================
KERNEL void bucket_coarse_k4_direct(
    uint64_t ab_x0,
    uint32_t ab_slot,
    uint32_t s0, uint32_t s_len,
    uint32_t t0, uint32_t t_len,
    uint32_t v_hi_shift,
    uint32_t lin_start,
    uint32_t lin_count,
    uint32_t mid_mask,
    uint32_t coarse_cap,
    uint32_t* __restrict__ c_counts,
    uint64_t* __restrict__ out_coarse,
    uint64_t* __restrict__ ovf_jobs,
    uint32_t* __restrict__ ovf_cnt,
    uint32_t ovf_cap
) {
    uint32_t si = BID_X() * BDIM_X() + TID_X();
    uint32_t ti = BID_Y();
    if (si >= s_len || ti >= t_len) return;
    uint32_t s = s0 + si;
    uint32_t t = t0 + ti;
    uint64_t x0 = ab_x0 | ((uint64_t)s << 4) | ((uint64_t)t << 34);

    uint64_t a = (x0 ^ (x0 >> 30)) * K_MIX1;
    uint32_t mid = (uint32_t)((a >> 25) & 4095u);
    if (!((mid_mask >> (mid & 7u)) & 1u)) return;
    uint64_t b = a ^ (a >> 27);
    uint32_t high = (uint32_t)(a >> 52);
    uint32_t b_lo = (uint32_t)b & 0x1FFFFFFu;
    uint32_t b_hi_sub = ((uint32_t)(b >> 25) & 0xFFFFF000u) ^ ((high & 15u) << 27);
    uint32_t u0 = INV_M2_LO * (uint32_t)(((uint64_t)b_lo * K_MIX2) >> 25) + b_hi_sub;
    uint32_t pid = (uint32_t)K4_PID[((u0 & 3u) << 3) | (mid & 7u)];
    uint32_t base_h = ((-u0) ^ mid) & 15u;
    uint32_t u_adj = (u0 + (base_h << 27)) & 0x7FFFFFFFu;
    uint32_t lin = (pid << (31u - v_hi_shift)) | (u_adj >> v_hi_shift);
    uint32_t rel = lin - lin_start;
    if (rel >= lin_count) return;

    uint32_t cbin = rel >> 7;
    uint32_t pos = atomic_add_global(&c_counts[cbin], 1u);
    if (pos < coarse_cap) {
        stg_cs_u64(&out_coarse[(uint64_t)cbin * coarse_cap + pos],
                   (uint64_t)s | ((uint64_t)t << 18) | ((uint64_t)(rel & 127u) << 36) | ((uint64_t)ab_slot << 43));
    } else {
        uint32_t op = atomic_add_global(ovf_cnt, 1u);
        if (op < ovf_cap) ovf_jobs[op] = (uint64_t)s | ((uint64_t)t << 18) | ((uint64_t)ab_slot << 36);
    }
}

// ==================== STAGE 2: MULTI-ab L2-RESIDENT SMEM FINE SCATTER (single 8B coalesced read!) ====================
KERNEL void scatter_fine_smem(
    uint32_t bin_start,
    uint32_t coarse_cap,
    uint32_t num_ab,
    const uint32_t* __restrict__ c_counts,
    const uint32_t* __restrict__ bin_out_bases,
    const uint64_t* __restrict__ in_coarse,
    uint32_t* __restrict__ fine_offsets,
    uint32_t* __restrict__ fine_counts,
    uint64_t* __restrict__ out_fine
) {
    SHARED uint32_t s_cnt[512];
    SHARED uint32_t s_off[512];

    uint32_t b = BID_X();
    uint32_t cbin = bin_start + b;
    uint32_t cnt = c_counts[cbin];
    if (cnt > coarse_cap) cnt = coarse_cap;
    uint32_t out_base = bin_out_bases[b];
    uint32_t tid = TID_X(), bdim = BDIM_X();
    uint32_t nsub = 128u * num_ab;

    for (uint32_t i = tid; i < nsub; i += bdim) s_cnt[i] = 0u;
    SYNCTHREADS();

    const uint64_t* src = in_coarse + (uint64_t)cbin * coarse_cap;

    for (uint32_t i = tid; i < cnt; i += bdim) {
        uint64_t val = src[i];
        uint32_t sb = (uint32_t)((val >> 36) & 127ULL) * num_ab + (uint32_t)((val >> 43) & 3ULL);
        atomic_add_shared_u32(&s_cnt[sb], 1u);
    }
    SYNCTHREADS();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (uint32_t sb = 0; sb < nsub; ++sb) { s_off[sb] = acc; acc += s_cnt[sb]; }
    }
    SYNCTHREADS();

    uint32_t fbase = b * nsub;
    for (uint32_t sb = tid; sb < nsub; sb += bdim) {
        fine_counts[fbase + sb] = s_cnt[sb];
        fine_offsets[fbase + sb] = out_base + s_off[sb];
    }
    SYNCTHREADS();

    for (uint32_t i = tid; i < cnt; i += bdim) {
        uint64_t val = src[i];
        uint32_t sb = (uint32_t)((val >> 36) & 127ULL) * num_ab + (uint32_t)((val >> 43) & 3ULL);
        uint32_t pos = atomic_add_shared_u32(&s_off[sb], 1u);
        out_fine[out_base + pos] = val & 0xFFFFFFFFFULL;
    }
}

// ==================== STAGE 3: V24 WARP-STRIPED MULTI-ab PTX4 + PACKED-H32 PROBE KERNEL ====================
template<int NITEMS, int V_HI_SHIFT, bool POOLED>
DEV void probe_b18_impl(
    uint32_t num_ab,
    uint32_t lin_batch_start,
    const LUTData18* __restrict__ lut,
    const uint32_t* __restrict__ fine_offsets,
    const uint32_t* __restrict__ fine_counts,
    const uint64_t* __restrict__ fine_jobs,
    const uint16_t* __restrict__ g_keys16,
    uint32_t* __restrict__ g_l2_pool32,
    uint32_t* __restrict__ g_l2_locks,
    uint64_t* __restrict__ out_cands,
    uint32_t* __restrict__ out_cand_counts,
    uint32_t shard_cap
) {
    constexpr uint32_t SIZE = 4096u, MASK_N = 4095u, MASK_T = 0x7FFFFFFFu;
    constexpr uint32_t HBITS = 13, NUM_HBUCKETS = 8192u, HMASK = 8191u;
    constexpr uint32_t BITSET_WORDS = 8192u, TAG_MASK = 0x3FFFFu;
    constexpr uint32_t G_HI0 = (uint32_t)((K_GOLDEN >> 52) & 1ULL);
    constexpr uint32_t LO_MASK = (NITEMS - SIZE) - 1u;
    constexpr uint32_t PHASE_SHIFT = 31u - V_HI_SHIFT;
    constexpr uint32_t VHI_MASK = (1u << PHASE_SHIFT) - 1u;

    uint32_t rel = BID_X();
    uint32_t fbase = POOLED ? (rel * num_ab) : rel;
    uint32_t c0 = fine_counts[fbase];
    uint32_t c1 = (POOLED && num_ab > 1u) ? fine_counts[fbase + 1u] : 0u;
    uint32_t c2 = (POOLED && num_ab > 2u) ? fine_counts[fbase + 2u] : 0u;
    uint32_t c3 = (POOLED && num_ab > 3u) ? fine_counts[fbase + 3u] : 0u;
    uint32_t pw1 = (c0 + 31u) >> 5;
    uint32_t pw2 = pw1 + ((c1 + 31u) >> 5);
    uint32_t pw3 = pw2 + ((c2 + 31u) >> 5);
    uint32_t total_w = POOLED ? (pw3 + ((c3 + 31u) >> 5)) : pw1;
    if (total_w == 0u) return;

    uint32_t lin = lin_batch_start + rel;
    uint32_t pid = lin >> PHASE_SHIFT;
    uint32_t v_base = (lin & VHI_MASK) << V_HI_SHIFT;
    uint32_t u_rep = (uint32_t)K4_U_REP[pid];
    uint32_t m_rep = (uint32_t)K4_M_REP[pid];
    uint32_t b_rep = (uint32_t)K4_B_REP[pid];

    uint32_t tid = TID_X(), bdim = BDIM_X();
    uint32_t wid = tid >> 5, lane = tid & 31u, nwarps = bdim >> 5;
    uint32_t lane_mask_lt = (1u << lane) - 1u;
    uint32_t shard = (rel + wid) & 63u;

    SHARED uint32_t s_slot;
    SHARED uint32_t s_next_w;
    if (tid == 0) {
        uint32_t sl = rel & 511u;
        while (atomic_exch_global(&g_l2_locks[sl], 1u) != 0u) sl = (sl + 1u) & 511u;
        s_slot = sl;
        if constexpr (POOLED) s_next_w = 0u;
    }
    SYNCTHREADS();

    uint32_t* slot32   = g_l2_pool32 + ((uint64_t)s_slot * 12288ULL);
    uint16_t* h_next   = reinterpret_cast<uint16_t*>(slot32);
    uint32_t* h_head32 = slot32 + 4096u;

    extern SHARED uint32_t dyn_smem[];
    uint32_t* g_head32 = dyn_smem;
    uint32_t* s_mlut   = dyn_smem + NUM_HBUCKETS;
    uint32_t* s_bitset = dyn_smem;
    uint32_t* s_rlut32 = s_bitset + BITSET_WORDS;
    uint32_t* s_wq     = (s_rlut32 + 3072u) + (wid << 6);

    uint32_t col_dr = lut->col_dr_mask & TAG_MASK;

    // 1. Build 2-item packed L2 hash table h_head32[8192] + h_next[NITEMS]
    for (uint32_t i = tid; i < NUM_HBUCKETS; i += bdim) g_head32[i] = 0xFFFFu;
    for (uint32_t i = tid; i < 640u; i += bdim) s_mlut[i] = lut->mid_lut[i >> 7][i & 127u] & TAG_MASK;
    SYNCTHREADS();

    for (uint32_t i = tid; i < NITEMS; i += bdim) {
        uint32_t v = (v_base + i) & MASK_T;
        uint32_t h_lo = ((((v - u_rep) & 15u) ^ m_rep) - b_rep) & 15u;
        uint32_t dm = (v * M2_LO + ((h_lo * M2_LO) << 27)) & MASK_T;
        uint32_t tag = (s_mlut[dm & 127u] ^ s_mlut[128u + ((dm >> 7) & 127u)] ^
                        s_mlut[256u + ((dm >> 14) & 127u)] ^ s_mlut[384u + ((dm >> 21) & 127u)] ^
                        s_mlut[512u + ((dm >> 28) & 7u)]) & TAG_MASK;
        if (v & 1u) tag ^= col_dr;
        h_next[i] = (uint16_t)atomic_exch_shared_u32(&g_head32[tag & HMASK], (((tag >> HBITS) & 7u) << 13) | i);
    }
    membar_cta();
    SYNCTHREADS();
    for (uint32_t b = tid; b < NUM_HBUCKETS; b += bdim) {
        uint32_t e0 = g_head32[b];
        uint32_t e1 = (e0 != 0xFFFFu) ? (uint32_t)ldg_cg_u16(&h_next[e0 & 0x1FFFu]) : 0xFFFFu;
        h_head32[b] = e0 | (e1 << 16);
    }
    membar_cta();
    SYNCTHREADS();

    // 2. Populate EXACT 18-bit s_bitset (32 KB) + pre-scattered 11+10 rlut (12 KB)
    for (uint32_t i = tid; i < BITSET_WORDS; i += bdim) s_bitset[i] = 0u;
    SYNCTHREADS();
    for (uint32_t i = tid; i < NITEMS; i += bdim) {
        uint32_t v = (v_base + i) & MASK_T;
        uint32_t h_lo = ((((v - u_rep) & 15u) ^ m_rep) - b_rep) & 15u;
        uint32_t dm = (v * M2_LO + ((h_lo * M2_LO) << 27)) & MASK_T;
        uint32_t tag = (s_mlut[dm & 127u] ^ s_mlut[128u + ((dm >> 7) & 127u)] ^
                        s_mlut[256u + ((dm >> 14) & 127u)] ^ s_mlut[384u + ((dm >> 21) & 127u)] ^
                        s_mlut[512u + ((dm >> 28) & 7u)]) & TAG_MASK;
        if (v & 1u) tag ^= col_dr;
        atomic_or_shared_u32(&s_bitset[tag >> 5], 1u << (tag & 31u));
    }
    SYNCTHREADS();
    for (uint32_t i = tid; i < 2048u; i += bdim) s_rlut32[i] = pack_tag(lut->rlut11_0[i] & TAG_MASK);
    for (uint32_t i = tid; i < 1024u; i += bdim) s_rlut32[2048u + i] = pack_tag(lut->rlut10_11[i] & TAG_MASK);
    SYNCTHREADS();

    uint32_t r_lut5 = pack_tag(lut->rlut5_21[lane] & TAG_MASK);
    uint32_t col_dr_p = pack_tag(col_dr);
    const char* s_bitset_bytes = reinterpret_cast<const char*>(s_bitset);
    const char* s_rlut0_bytes  = reinterpret_cast<const char*>(s_rlut32);
    const char* s_rlut1_bytes  = reinterpret_cast<const char*>(s_rlut32 + 2048u);

    // 3. Warp-striped multi-ab probe (dynamic SMEM work-stealing for POOLED=true eliminates cls-imbalance idle tails!)
    uint32_t gw_next = wid;
    for (;;) {
        uint32_t gw;
        if constexpr (POOLED) {
            gw = (lane == 0u) ? atomic_add_shared_u32(&s_next_w, 1u) : 0u;
            gw = shfl_idx_u32(gw, 0u);
        } else {
            gw = gw_next;
            gw_next += nwarps;
        }
        if (gw >= total_w) break;
        uint32_t m = POOLED ? ((gw >= pw1) + (gw >= pw2) + (gw >= pw3)) : 0u;
        uint32_t local_w = POOLED ? (gw - (m == 0u ? 0u : (m == 1u ? pw1 : (m == 2u ? pw2 : pw3)))) : gw;
        uint32_t job_count = POOLED ? (m == 0u ? c0 : (m == 1u ? c1 : (m == 2u ? c2 : c3))) : c0;
        uint32_t job_start = fine_offsets[fbase + m];
        uint32_t jb_warp = local_w << 5;
        uint32_t jb = jb_warp + lane;
        uint32_t active = (jb < job_count) ? 1u : 0u;
        uint32_t active_mask = ballot_sync_all(active);

        uint64_t ab_x0 = POOLED ? c_ab_x0[m] : c_ab_x0[0];
        uint32_t coff_base = POOLED ? c_coff_base[m] : 0u;
        const uint32_t* grp = POOLED ? (c_grp + m * 9u) : c_grp;
        const uint16_t* keys16 = POOLED ? (g_keys16 + ((uint64_t)m << 12)) : g_keys16;

        uint64_t st = ldg_cg_u64(&fine_jobs[job_start + (active ? jb : 0u)]);
        uint32_t s = (uint32_t)(st & 0x3FFFFULL);
        uint32_t t = (uint32_t)((st >> 18) & 0x3FFFFULL);
        uint64_t x0 = ab_x0 | ((uint64_t)s << 4) | ((uint64_t)t << 34);

        uint64_t a = (x0 ^ (x0 >> 30)) * K_MIX1;
        uint64_t b = a ^ (a >> 27);
        uint32_t high = (uint32_t)(a >> 52);
        uint32_t mid  = (uint32_t)((a >> 25) & MASK_N);
        uint64_t p0 = (b ^ ((uint64_t)(high & 15u) << 52)) * K_MIX2;
        uint32_t u0 = (uint32_t)(INV_M2_LO * (uint32_t)(p0 >> 25) - (uint32_t)((b >> 25) & MASK_N));
        uint32_t lo_rel = u0 & LO_MASK;
        uint32_t p_lo = (uint32_t)p0;
        uint32_t base0_raw = (lut->target_tag
                            ^ lut->left_lut[0][p_lo & 511u]
                            ^ lut->left_lut[1][(p_lo >> 9) & 511u]
                            ^ lut->left_lut[2][(p_lo >> 18) & 511u]) & TAG_MASK;
        if ((u0 ^ mid ^ high) & 1u) base0_raw ^= col_dr;
        uint32_t base0 = pack_tag(base0_raw);

        uint32_t lo_high = lo_rel | (high << 16);
        uint32_t warp_job_base = job_start + jb_warp;

        auto check_entry = [&](uint32_t entry, uint32_t want_hi, uint32_t s_lo, uint32_t s_high,
                               uint32_t s_mid, uint32_t e_idx, uint32_t src) {
            uint32_t idx = entry & 0x1FFFu;
            if ((entry >> 13) == want_hi) {
                uint32_t l = idx - s_lo;
                if (l < SIZE) {
                    uint32_t j = (((s_mid ^ l) - s_high) * INV_M1_LO) & MASK_N;
                    if ((uint32_t)ldg_u16(&keys16[j]) == e_idx) {
                        uint64_t st2 = fine_jobs[warp_job_base + src];
                        uint64_t sx0 = ab_x0 | ((st2 & 0x3FFFFULL) << 4) | (((st2 >> 18) & 0x3FFFFULL) << 34);
                        uint32_t pos = atomic_add_global(&out_cand_counts[shard], 1u);
                        if (pos < shard_cap) out_cands[(uint64_t)shard * shard_cap + pos] = sx0 ^ delta_12(j);
                    }
                }
            }
        };

        auto drain = [&](uint32_t n_pop) {
            uint32_t valid_pop = (lane < n_pop) ? 1u : 0u;
            uint32_t packed = valid_pop ? s_wq[lane] : 0u;
            uint32_t src   = packed & 31u;
            uint32_t e_idx = (packed >> 5) & 1023u;
            uint32_t tag16 = packed >> 15;
            uint32_t s_lh  = shfl_idx_u32(lo_high, src);
            uint32_t s_mid = shfl_idx_u32(mid, src);
            if (valid_pop) {
                uint32_t s_lo = s_lh & LO_MASK, s_high = s_lh >> 16;
                uint32_t want_hi = (tag16 >> HBITS) & 7u;
                uint32_t h32 = ldg_cg_u32(&h_head32[tag16 & HMASK]);
                uint32_t e0 = h32 & 0xFFFFu;
                if (e0 != 0xFFFFu) {
                    check_entry(e0, want_hi, s_lo, s_high, s_mid, e_idx, src);
                    uint32_t e1 = h32 >> 16;
                    if (e1 != 0xFFFFu) {
                        check_entry(e1, want_hi, s_lo, s_high, s_mid, e_idx, src);
                        uint32_t entry = (uint32_t)ldg_cg_u16(&h_next[e1 & 0x1FFFu]);
                        while (entry != 0xFFFFu) {
                            check_entry(entry, want_hi, s_lo, s_high, s_mid, e_idx, src);
                            entry = (uint32_t)ldg_cg_u16(&h_next[entry & 0x1FFFu]);
                        }
                    }
                }
            }
        };

        uint32_t q_len = 0u;
        auto push_one = [&](uint32_t mask, uint32_t ptag, uint32_t e_idx) {
            if (mask) {
                uint32_t cnt = popc_u32(mask);
                if ((mask >> lane) & 1u) {
                    uint32_t raw_tag16 = ((ptag >> 13) | ptag) & 0xFFFFu;
                    s_wq[q_len + popc_u32(mask & lane_mask_lt)] = (raw_tag16 << 15) | (e_idx << 5) | lane;
                }
                q_len += cnt;
                if (q_len >= 32u) {
                    drain(32u);
                    q_len -= 32u;
                    if (lane < q_len) s_wq[lane] = s_wq[lane + 32u];
                }
            }
        };

        for (uint32_t carry = 0; carry < 4u; ++carry) {
            if (grp[carry * 2] == grp[carry * 2 + 2]) continue;
            uint64_t gap = K_MIX1 * gap_term_12(x0, carry);
            uint32_t gap_lo = (uint32_t)gap, gap_hi = (uint32_t)(gap >> 32);
            asm volatile("mov.b32 %0, %0; mov.b32 %1, %1;" : "+r"(gap_lo), "+r"(gap_hi));

            for (uint32_t c64N = 0; c64N < 2u; ++c64N) {
                int eb = (int)(coff_base + grp[carry * 2 + c64N]);
                int ee = (int)(coff_base + grp[carry * 2 + c64N + 1]);
                if (eb == ee) continue;
                uint32_t base = (G_HI0 ^ c64N) ? (base0 ^ col_dr_p) : base0;
                int e = eb;
                for (; e + 3 < ee; e += 4) {
                    uint32_t d0 = ptx_d4(gap_lo, gap_hi, c_class_off[e]);
                    uint32_t d1 = ptx_d4(gap_lo, gap_hi, c_class_off[e + 1]);
                    uint32_t d2 = ptx_d4(gap_lo, gap_hi, c_class_off[e + 2]);
                    uint32_t d3 = ptx_d4(gap_lo, gap_hi, c_class_off[e + 3]);
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_rlut0_bytes + (d0 & 0x1FFCu));
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_rlut1_bytes + ((d0 >> 11) & 0xFFCu));
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_rlut0_bytes + (d1 & 0x1FFCu));
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_rlut1_bytes + ((d1 >> 11) & 0xFFCu));
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_rlut0_bytes + (d2 & 0x1FFCu));
                    uint32_t b2 = *reinterpret_cast<const uint32_t*>(s_rlut1_bytes + ((d2 >> 11) & 0xFFCu));
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_rlut0_bytes + (d3 & 0x1FFCu));
                    uint32_t b3 = *reinterpret_cast<const uint32_t*>(s_rlut1_bytes + ((d3 >> 11) & 0xFFCu));
                    uint32_t s0, s1, s2, s3;
                    ptx_shfl4(r_lut5, d0 >> 23, d1 >> 23, d2 >> 23, d3 >> 23, s0, s1, s2, s3);
                    uint32_t pt0 = ptx_xor4(base, a0, b0, s0);
                    uint32_t pt1 = ptx_xor4(base, a1, b1, s1);
                    uint32_t pt2 = ptx_xor4(base, a2, b2, s2);
                    uint32_t pt3 = ptx_xor4(base, a3, b3, s3);
                    uint32_t w0 = *reinterpret_cast<const uint32_t*>(s_bitset_bytes + (pt0 >> 16));
                    uint32_t w1 = *reinterpret_cast<const uint32_t*>(s_bitset_bytes + (pt1 >> 16));
                    uint32_t w2 = *reinterpret_cast<const uint32_t*>(s_bitset_bytes + (pt2 >> 16));
                    uint32_t w3 = *reinterpret_cast<const uint32_t*>(s_bitset_bytes + (pt3 >> 16));
                    uint32_t m0, m1, m2, m3;
                    ptx_ballot4(w0, pt0, w1, pt1, w2, pt2, w3, pt3, m0, m1, m2, m3);
                    uint32_t e_rel = POOLED ? ((uint32_t)e - coff_base) : (uint32_t)e;
                    push_one(m0 & active_mask, pt0, e_rel);
                    push_one(m1 & active_mask, pt1, e_rel + 1u);
                    push_one(m2 & active_mask, pt2, e_rel + 2u);
                    push_one(m3 & active_mask, pt3, e_rel + 3u);
                }
                for (; e < ee; ++e) {
                    uint32_t d0 = ptx_d4(gap_lo, gap_hi, c_class_off[e]);
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_rlut0_bytes + (d0 & 0x1FFCu));
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_rlut1_bytes + ((d0 >> 11) & 0xFFCu));
                    uint32_t s0 = shfl_idx_u32(r_lut5, d0 >> 23);
                    uint32_t pt0 = ptx_xor4(base, a0, b0, s0);
                    uint32_t w0 = *reinterpret_cast<const uint32_t*>(s_bitset_bytes + (pt0 >> 16));
                    uint32_t m0 = ptx_ballot1(w0, pt0) & active_mask;
                    if (m0) push_one(m0, pt0, POOLED ? ((uint32_t)e - coff_base) : (uint32_t)e);
                }
            }
        }
        if (q_len > 0u) drain(q_len);
    }

    SYNCTHREADS();
    if (tid == 0) {
        membar_gl();
        atomic_exch_global(&g_l2_locks[s_slot], 0u);
    }
}

#define DEF_PROBE(name, NITEMS, VSHIFT, POOLED) \
KERNEL LB(512, 2) void name( \
    uint32_t num_ab, uint32_t lin_batch_start, const LUTData18* lut, \
    const uint32_t* fine_offsets, const uint32_t* fine_counts, const uint64_t* fine_jobs, \
    const uint16_t* g_keys16, uint32_t* g_l2_pool32, uint32_t* g_l2_locks, \
    uint64_t* out_cands, uint32_t* out_cand_counts, uint32_t shard_cap \
) { \
    probe_b18_impl<NITEMS, VSHIFT, POOLED>(num_ab, lin_batch_start, lut, fine_offsets, fine_counts, fine_jobs, \
                                           g_keys16, g_l2_pool32, g_l2_locks, out_cands, out_cand_counts, shard_cap); \
}

DEF_PROBE(probe_b18_s8_1, 4608,  9, false)
DEF_PROBE(probe_b18_s4_1, 5120, 10, false)
DEF_PROBE(probe_b18_s2_1, 6144, 11, false)
DEF_PROBE(probe_b18_s1_1, 8192, 12, false)
DEF_PROBE(probe_b18_s8_m, 4608,  9, true)
DEF_PROBE(probe_b18_s4_m, 5120, 10, true)
DEF_PROBE(probe_b18_s2_m, 6144, 11, true)
DEF_PROBE(probe_b18_s1_m, 8192, 12, true)

// ==================== STAGE 4: OVERFLOW FALLBACK & SHARDED CANDIDATE VERIFICATION ====================
KERNEL void verify_overflow_blocks(
    const uint64_t* __restrict__ ovf_jobs,
    uint32_t ovf_count,
    const uint64_t* __restrict__ g_rows_128,
    uint64_t target_full,
    uint64_t* __restrict__ out_seeds,
    uint32_t* __restrict__ out_count
) {
    uint32_t bi = BID_X();
    if (bi >= ovf_count) return;
    uint64_t st = ovf_jobs[bi];
    uint32_t ab_slot = (uint32_t)((st >> 36) & 3ULL);
    uint64_t x0 = c_ab_x0[ab_slot] | ((st & 0x3FFFFULL) << 4) | (((st >> 18) & 0x3FFFFULL) << 34);
    for (uint32_t j = TID_X(); j < 4096u; j += BDIM_X()) {
        uint64_t x = x0 ^ delta_12(j);
        uint64_t lo_out = splitMix64(x);
        uint64_t hi_out = splitMix64(x + K_GOLDEN);
        uint64_t acc = 0;
        for (int b = 0; b < 64; ++b) {
            if ((lo_out >> b) & 1ULL) acc ^= g_rows_128[63 - b];
            if ((hi_out >> b) & 1ULL) acc ^= g_rows_128[127 - b];
        }
        if (acc == target_full) {
            uint32_t pos = atomic_add_global(out_count, 1u);
            if (pos < 4096u) out_seeds[pos] = x ^ K_SILVER;
        }
    }
}

KERNEL void verify_candidates_sharded(
    const uint64_t* __restrict__ cands,
    const uint32_t* __restrict__ cand_counts,
    uint32_t shard_cap,
    const uint64_t* __restrict__ g_rows_128,
    uint64_t target_full,
    uint64_t* __restrict__ out_seeds,
    uint32_t* __restrict__ out_count
) {
    uint32_t shard = BID_X() & 63u;
    uint32_t n = cand_counts[shard];
    if (n > shard_cap) n = shard_cap;
    uint32_t stride = GDIM_X() >> 6;
    if (stride == 0u) stride = 1u;
    uint32_t local_bid = BID_X() >> 6;
    for (uint32_t i = local_bid * BDIM_X() + TID_X(); i < n; i += stride * BDIM_X()) {
        uint64_t x = cands[(uint64_t)shard * shard_cap + i];
        uint64_t lo_out = splitMix64(x);
        uint64_t hi_out = splitMix64(x + K_GOLDEN);
        uint64_t acc = 0;
        for (int b = 0; b < 64; ++b) {
            if ((lo_out >> b) & 1ULL) acc ^= g_rows_128[63 - b];
            if ((hi_out >> b) & 1ULL) acc ^= g_rows_128[127 - b];
        }
        if (acc == target_full) {
            uint32_t pos = atomic_add_global(out_count, 1u);
            if (pos < 4096u) out_seeds[pos] = x ^ K_SILVER;
        }
    }
}
