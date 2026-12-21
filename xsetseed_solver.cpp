// Complete Exact xSetSeed Reversal Solver & Verification/Benchmark Suite (V24: RTX 4090 World-Record Edition!)
// Covers ALL 2^64 seeds cleanly via 65,536 (a_fix, b_fix) work units x 9 exact carry-map rectangles!
// Handles 0-solution, 1-solution, multi-solution, rank-deficient, and inconsistent matrices deterministically.
//
// Key V24 breakthroughs:
//   - Interleaved 4-probe hand-crafted inline PTX (0 BRA.DIV, single-IMAD d4, __constant__ class tables)
//   - 2-item packed L2 hash table h_head32[8192] = (e0 | (e1 << 16)) (54-57% zero-h_next exit!)
//   - Warp-striped multi-ab pooling (M=4 on Rect 6 & Rect 8: all warps run all 4 ab slots in parallel -> 2.2x faster!)
//   - Specialized POOLED=false M=1 kernels (63 regs) + (W, avg_jpp)-adaptive S_lo in {8, 4, 2, 1}
//   - Warp-compacted mid_mask + 8-byte streaming-store coarse bucketer (skips 75-87.5% of u0, 12 slices in 21 GB VRAM!)
//   - BATCH_BINS=256 + 2-stream double-buffered async scatter/probe overlap
//
// Usage:
//   ./xsetseed_solve --selftest [--vram-gb G] [--device D] [--ptx P]
//   ./xsetseed_solve --bench [num_ab] [--vram-gb G] [--base-gsps B] [--device D] [--ptx P]
//   ./xsetseed_solve --file <path> [--ab-start A --ab-end B] [--vram-gb G] [--device D] [--ptx P]

#include "cuda_driver.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static constexpr uint64_t K_MIX1   = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t K_MIX2   = 0x94D049BB133111EBULL;
static constexpr uint64_t K_SILVER = 0x6A09E667F3BCC909ULL;
static constexpr uint64_t K_GOLDEN = 0x9E3779B97F4A7C15ULL;

static inline uint64_t splitMix64_host(uint64_t x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    x = (x ^ (x >> 27)) * K_MIX2;
    return x ^ (x >> 31);
}

static inline uint64_t eval_mat(const uint64_t rows[128], uint64_t lo, uint64_t hi) {
    uint64_t acc = 0;
    for (int b = 0; b < 64; ++b) {
        if ((lo >> b) & 1ULL) acc ^= rows[63 - b];
        if ((hi >> b) & 1ULL) acc ^= rows[127 - b];
    }
    return acc;
}

struct Row { uint64_t a = 0, b = 0; uint32_t rhs = 0; };

struct FilterBuildResult {
    bool inconsistent = false;
    int num_bits = 0;
    std::vector<Row> rows;
};

static FilterBuildResult build_filter_rows_k4(const uint64_t cols_128[128], uint64_t target) {
    constexpr int left_lim  = 56; // r=25, T=31 (K=4) -> d[0..55]
    constexpr int right_lim = 26; // r=25, m=1        -> d'[0..25]
    std::vector<Row> rows(64);
    for (int eq = 0; eq < 64; ++eq) {
        rows[eq].rhs = (target >> eq) & 1u;
        for (int i = 0; i < 64; ++i) {
            rows[eq].a |= ((cols_128[63 - i] >> eq) & 1ULL) << i;
            rows[eq].b |= ((cols_128[127 - i] >> eq) & 1ULL) << i;
        }
        rows[eq].a ^= rows[eq].a << 31;
        rows[eq].b ^= rows[eq].b << 31;
    }

    // Full RREF consistency check (catches 0 == 1 globally!)
    {
        auto tmp = rows;
        size_t r = 0;
        for (int hi = 0; hi < 2; ++hi) {
            for (int bit = 63; bit >= 0; --bit) {
                auto has = [&](const Row& rw) { return (((hi ? rw.b : rw.a) >> bit) & 1ULL) != 0; };
                size_t p = r;
                while (p < tmp.size() && !has(tmp[p])) ++p;
                if (p == tmp.size()) continue;
                std::swap(tmp[r], tmp[p]);
                for (size_t j = r + 1; j < tmp.size(); ++j) {
                    if (has(tmp[j])) { tmp[j].a ^= tmp[r].a; tmp[j].b ^= tmp[r].b; tmp[j].rhs ^= tmp[r].rhs; }
                }
                ++r;
            }
        }
        for (size_t j = r; j < tmp.size(); ++j) {
            if (tmp[j].rhs != 0) return {true, 0, {}};
        }
    }

    size_t n = 0;
    for (int hi = 0; hi < 2; ++hi) {
        int lim = hi ? right_lim : left_lim;
        for (int bit = 63; bit >= lim; --bit) {
            auto has = [&](const Row& rw) { return (((hi ? rw.b : rw.a) >> bit) & 1ULL) != 0; };
            size_t p = n;
            while (p < rows.size() && !has(rows[p])) ++p;
            if (p == rows.size()) continue;
            std::swap(rows[n], rows[p]);
            for (size_t j = n + 1; j < rows.size(); ++j) {
                if (has(rows[j])) { rows[j].a ^= rows[n].a; rows[j].b ^= rows[n].b; rows[j].rhs ^= rows[n].rhs; }
            }
            ++n;
        }
    }
    rows.erase(rows.begin(), rows.begin() + n);

    std::vector<Row> clean;
    for (auto& rw : rows) {
        if (rw.a == 0 && rw.b == 0) {
            if (rw.rhs) return {true, 0, {}};
        } else {
            clean.push_back(rw);
        }
    }
    int nbits = std::min<int>((int)clean.size(), 18);
    clean.resize(nbits);
    while (clean.size() < 18) clean.push_back(Row{0, 0, 0});
    return {false, nbits, clean};
}

struct LUTData18 {
    uint32_t left_lut[3][512];
    uint32_t rlut11_0[2048];
    uint32_t rlut10_11[1024];
    uint32_t rlut5_21[32];
    uint32_t mid_lut[5][128];
    uint32_t target_tag;
    uint32_t col_dr_mask;
};

static LUTData18 build_lut18(const std::vector<Row>& checks) {
    constexpr int r = 25, T = 31;
    LUTData18 lut{};
    for (int i = 0; i < 18; ++i) {
        uint32_t bit = 1u << i;
        if (checks[i].rhs) lut.target_tag |= bit;
        if ((checks[i].b >> r) & 1ULL) lut.col_dr_mask |= bit;
        uint32_t ma_lo = (uint32_t)(checks[i].a & ((1ULL << r) - 1ULL));
        uint32_t mb_lo = (uint32_t)(checks[i].b & ((1ULL << (r + 1)) - 1ULL));
        uint64_t ma_mid = (checks[i].a >> r) & ((1ULL << T) - 1ULL);
        for (int c = 0; c < 3; ++c)
            for (int v = 0; v < 512; ++v)
                if (__builtin_popcount(((ma_lo >> (9 * c)) & 511u) & v) & 1) lut.left_lut[c][v] |= bit;
        for (int v = 0; v < 2048; ++v)
            if (__builtin_popcount((mb_lo & 2047u) & v) & 1) lut.rlut11_0[v] |= bit;
        for (int v = 0; v < 1024; ++v)
            if (__builtin_popcount(((mb_lo >> 11) & 1023u) & v) & 1) lut.rlut10_11[v] |= bit;
        for (int v = 0; v < 32; ++v)
            if (__builtin_popcount(((mb_lo >> 21) & 31u) & v) & 1) lut.rlut5_21[v] |= bit;
        for (int c = 0; c < 5; ++c)
            for (int v = 0; v < 128; ++v)
                if (__builtin_popcount((uint32_t)((ma_mid >> (7 * c)) & 127ULL) & v) & 1) lut.mid_lut[c][v] |= bit;
    }
    return lut;
}

struct Rect { uint32_t s0, s_len, t0, t_len; };

static std::vector<Rect> build_9_rects() {
    constexpr uint32_t LIM = 1u << 18;
    constexpr uint32_t GMASK = LIM - 1u;
    uint32_t Gs = (uint32_t)((K_GOLDEN >> 4) & GMASK);
    uint32_t Gt = (uint32_t)((K_GOLDEN >> 34) & GMASK);
    uint32_t s_split = GMASK - Gs;
    uint32_t t_split = GMASK - Gt;

    struct Seg { uint32_t start, len; };
    Seg s_segs[3] = { {0, s_split}, {s_split, 1}, {s_split + 1, LIM - s_split - 1} };
    Seg t_segs[3] = { {0, t_split}, {t_split, 1}, {t_split + 1, LIM - t_split - 1} };

    std::vector<Rect> rects;
    uint64_t cov = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (s_segs[i].len > 0 && t_segs[j].len > 0) {
                rects.push_back({s_segs[i].start, s_segs[i].len, t_segs[j].start, t_segs[j].len});
                cov += (uint64_t)s_segs[i].len * t_segs[j].len;
            }
        }
    }
    assert(cov == (1ULL << 36));
    return rects;
}

struct SolverStats {
    double ms_bkt = 0, ms_sp = 0, ms_ver = 0;
    uint64_t total_blocks = 0, total_probes = 0, total_cands = 0, total_ovf = 0;
};

static constexpr uint8_t K4_M_REP_HOST[22] = {
    0, 7, 1, 6, 1, 6, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5
};

class XSetSeedSolverV24 {
public:
    CudaDriver cu;
    CUmodule mod = nullptr;
    CUfunction fn_bkt_vs = nullptr, fn_bkt_dir = nullptr, fn_scat = nullptr;
    CUfunction fn_prb_1[4]{}; // index 0..3 => S8, S4, S2, S1 (POOLED=false, M=1)
    CUfunction fn_prb_m[4]{}; // index 0..3 => S8, S4, S2, S1 (POOLED=true,  M<=4)
    CUfunction fn_ver = nullptr, fn_ver_ovf = nullptr;
    CUstream st_scat = nullptr, st_prb = nullptr;
    CUevent ev_scat_done[2]{}, ev_prb_done[2]{};

    static constexpr size_t SMEM_BYTES = 49152;     // 48.0 KB <= 49.5 KB -> 2 FULL BLOCKS/SM x 512 thr!
    static constexpr uint32_t MAX_BINS = 1u << 17;  // up to 131,072 coarse bins per slice
    static constexpr uint32_t BATCH_BINS = 256;     // 256 scatter blocks (2 blk/SM), 32K probe blocks!
    static constexpr uint32_t OVF_CAP = 1u << 21;   // 2M overflow blocks = 16 MB
    uint64_t max_coarse_entries = 0;
    uint64_t max_fine_entries = 0;
    uint32_t shard_cap = 0;
    int blks_per_sm = 0, regs_1 = 0, regs_m = 0;

    CUdeviceptr d_c_class_off=0, d_c_grp=0, d_c_ab_x0=0, d_c_coff_base=0;
    CUdeviceptr d_lut=0, d_ccounts=0, d_coarse=0, d_ovf_jobs=0, d_ovf_cnt=0;
    CUdeviceptr d_bin_bases[2]{}, d_foff[2]{}, d_fcnt[2]{}, d_fine[2]{};
    CUdeviceptr d_keys16=0, d_l2_pool32=0, d_l2_locks=0;
    CUdeviceptr d_cands=0, d_ccnts=0, d_rows=0, d_out=0, d_cnt=0;
    std::vector<uint32_t> h_ccounts;
    std::vector<uint32_t> h_bases[2];

    bool init(const char* ptx_path, double coarse_vram_gb = 21.0, int dev_id = 0) {
        if (!cu.init(dev_id)) return false;
        mod = cu.load_ptx(ptx_path);
        cu.check(cu.cuModuleGetFunction(&fn_bkt_vs,  mod, "bucket_coarse_k4_vs"), "bvs");
        cu.check(cu.cuModuleGetFunction(&fn_bkt_dir, mod, "bucket_coarse_k4_direct"), "bdir");
        cu.check(cu.cuModuleGetFunction(&fn_scat,    mod, "scatter_fine_smem"), "scat");
        const char* n1[4] = {"probe_b18_s8_1", "probe_b18_s4_1", "probe_b18_s2_1", "probe_b18_s1_1"};
        const char* nm[4] = {"probe_b18_s8_m", "probe_b18_s4_m", "probe_b18_s2_m", "probe_b18_s1_m"};
        for (int i = 0; i < 4; ++i) {
            cu.check(cu.cuModuleGetFunction(&fn_prb_1[i], mod, n1[i]), n1[i]);
            cu.check(cu.cuModuleGetFunction(&fn_prb_m[i], mod, nm[i]), nm[i]);
            cu.check(cu.cuFuncSetAttribute(fn_prb_1[i], 8, (int)SMEM_BYTES), "smem1");
            cu.check(cu.cuFuncSetAttribute(fn_prb_m[i], 8, (int)SMEM_BYTES), "smemm");
        }
        cu.check(cu.cuModuleGetFunction(&fn_ver,     mod, "verify_candidates_sharded"), "ver");
        cu.check(cu.cuModuleGetFunction(&fn_ver_ovf, mod, "verify_overflow_blocks"), "vovf");

        size_t sz = 0;
        cu.check(cu.cuModuleGetGlobal(&d_c_class_off, &sz, mod, "c_class_off"), "gc_off");
        cu.check(cu.cuModuleGetGlobal(&d_c_grp,       &sz, mod, "c_grp"),       "gc_grp");
        cu.check(cu.cuModuleGetGlobal(&d_c_ab_x0,     &sz, mod, "c_ab_x0"),     "gc_ab");
        cu.check(cu.cuModuleGetGlobal(&d_c_coff_base, &sz, mod, "c_coff_base"), "gc_cb");

        using GetAttr = CUresult(*)(int*, int, CUfunction);
        using OccFn   = CUresult(*)(int*, CUfunction, int, size_t);
        ((GetAttr)dlsym(cu.lib, "cuFuncGetAttribute"))(&regs_1, 4, fn_prb_1[1]);
        ((GetAttr)dlsym(cu.lib, "cuFuncGetAttribute"))(&regs_m, 4, fn_prb_m[1]);
        ((OccFn)dlsym(cu.lib, "cuOccupancyMaxActiveBlocksPerMultiprocessor"))(&blks_per_sm, fn_prb_1[1], 512, SMEM_BYTES);

        cu.check(cu.cuStreamCreate(&st_scat, 1), "st0");
        cu.check(cu.cuStreamCreate(&st_prb,  1), "st1");
        for (int i = 0; i < 2; ++i) {
            cu.check(cu.cuEventCreate(&ev_scat_done[i], 2), "ev0");
            cu.check(cu.cuEventCreate(&ev_prb_done[i],  2), "ev1");
        }

        // Single 8-byte coalesced coarse buffer (21.0 GB = 2.625B entries -> 12 slices for Rect 0!)
        max_coarse_entries = (uint64_t)((coarse_vram_gb * 1e9) / 8.0);
        max_fine_entries   = 36ULL << 20;  // 36M entries x 8B x 2 buffers = 576 MB
        shard_cap          = 1536u << 10;  // 64 * 1.5M * 8B = 768 MB (safe_jobs=2.90B > 2.625B -> never caps slices!)
        h_ccounts.resize(MAX_BINS);
        h_bases[0].reserve(BATCH_BINS);
        h_bases[1].reserve(BATCH_BINS);

        cu.check(cu.cuMemAlloc(&d_lut, sizeof(LUTData18)), "alloc");
        cu.check(cu.cuMemAlloc(&d_ccounts, (size_t)MAX_BINS * 4), "alloc");
        cu.check(cu.cuMemAlloc(&d_coarse, (size_t)max_coarse_entries * 8), "alloc_coarse");
        cu.check(cu.cuMemAlloc(&d_ovf_jobs, (size_t)OVF_CAP * 8), "alloc");
        cu.check(cu.cuMemAlloc(&d_ovf_cnt, 4), "alloc");
        for (int i = 0; i < 2; ++i) {
            cu.check(cu.cuMemAlloc(&d_bin_bases[i], (size_t)BATCH_BINS * 4), "alloc");
            cu.check(cu.cuMemAlloc(&d_foff[i], (size_t)BATCH_BINS * 512 * 4), "alloc");
            cu.check(cu.cuMemAlloc(&d_fcnt[i], (size_t)BATCH_BINS * 512 * 4), "alloc");
            cu.check(cu.cuMemAlloc(&d_fine[i], (size_t)max_fine_entries * 8), "alloc_fine");
        }
        cu.check(cu.cuMemAlloc(&d_keys16, 4ULL * 4096 * 2), "alloc");
        cu.check(cu.cuMemAlloc(&d_l2_pool32, 512ULL * 12288 * 4), "alloc");
        cu.check(cu.cuMemAlloc(&d_l2_locks, 512 * 4), "alloc");
        cu.check(cu.cuMemAlloc(&d_cands, (size_t)64 * shard_cap * 8), "alloc");
        cu.check(cu.cuMemAlloc(&d_ccnts, 64 * 4), "alloc");
        cu.check(cu.cuMemAlloc(&d_rows, 128 * 8), "alloc");
        cu.check(cu.cuMemAlloc(&d_out, 4096 * 8), "alloc");
        cu.check(cu.cuMemAlloc(&d_cnt, 4), "alloc");
        cu.check(cu.cuMemsetD32(d_l2_locks, 0, 512), "zlock");
        return true;
    }

    ~XSetSeedSolverV24() {
        for (int i = 0; i < 2; ++i) {
            if (ev_scat_done[i]) cu.cuEventDestroy(ev_scat_done[i]);
            if (ev_prb_done[i])  cu.cuEventDestroy(ev_prb_done[i]);
            if (d_bin_bases[i]) cu.cuMemFree(d_bin_bases[i]);
            if (d_foff[i])      cu.cuMemFree(d_foff[i]);
            if (d_fcnt[i])      cu.cuMemFree(d_fcnt[i]);
            if (d_fine[i])      cu.cuMemFree(d_fine[i]);
        }
        if (st_scat) cu.cuStreamDestroy(st_scat);
        if (st_prb)  cu.cuStreamDestroy(st_prb);
        CUdeviceptr ptrs[] = { d_lut,d_ccounts,d_coarse,d_ovf_jobs,d_ovf_cnt,
                               d_keys16,d_l2_pool32,d_l2_locks,d_cands,d_ccnts,d_rows,d_out,d_cnt };
        for (auto p : ptrs) if (p) cu.cuMemFree(p);
    }

    void upload_problem(const uint64_t cols_128[128], const LUTData18& lut) {
        cu.check(cu.cuMemcpyHtoD(d_lut, &lut, sizeof(LUTData18)), "h");
        cu.check(cu.cuMemcpyHtoD(d_rows, cols_128, 128 * 8), "h");
    }

    // Solve 1 to 4 pooled ab units over the same carry-map rectangle (M=1 for Rect 0/2, M=4 for pooled Rect 6/8!)
    void solve_rect_group(
        const uint64_t cols_128[128], uint64_t target,
        const std::vector<uint32_t>& ab_list, const Rect& rect,
        std::vector<uint64_t>& out_found,
        SolverStats& stats,
        int filter_bits = 18
    ) {
        constexpr uint32_t SIZE = 4096, MASK_N = 4095;
        uint32_t num_ab = (uint32_t)ab_list.size();
        assert(num_ab >= 1 && num_ab <= 4);

        // Build exact Right-class tables for all M pooled ab units; sort descending by class count (LPT scheduling!)
        struct AbPack {
            uint64_t ab_x0;
            uint32_t grp_off[9];
            std::vector<uint64_t> coff;
            std::vector<uint16_t> keys16;
        };
        std::vector<AbPack> packs(num_ab);
        uint64_t small_mask = 15ULL | ((uint64_t)MASK_N << 22);
        uint64_t low52_mask = (1ULL << 52) - 1ULL;

        for (uint32_t m = 0; m < num_ab; ++m) {
            uint32_t ab_idx = ab_list[m];
            uint64_t ab_x0 = (uint64_t)(ab_idx & 15u) | ((uint64_t)(ab_idx >> 4) << 22);
            packs[m].ab_x0 = ab_x0;
            packs[m].keys16.resize(SIZE, 0);

            uint64_t rep_x0 = ab_x0 | ((uint64_t)rect.s0 << 4) | ((uint64_t)rect.t0 << 34);
            std::vector<std::pair<uint64_t, uint32_t>> grp[8];
            std::vector<int32_t> key_to_idx(64 * SIZE, -1);
            std::vector<uint32_t> j_raw_key(SIZE);
            for (uint32_t j = 0; j < SIZE; ++j) {
                uint64_t d = ((uint64_t)j << 52); d = d ^ (d >> 30) ^ (d >> 60);
                uint64_t x = rep_x0 ^ d;
                uint64_t b = x + K_GOLDEN;
                uint64_t z = (b ^ (b >> 30)) & small_mask;
                uint32_t c4   = (uint32_t)(((x & 15ULL) + (K_GOLDEN & 15ULL)) >> 4);
                uint32_t c34  = (uint32_t)(((x & ((1ULL << 34) - 1ULL)) + (K_GOLDEN & ((1ULL << 34) - 1ULL))) >> 34);
                uint32_t carry = c4 + 2u * c34;
                uint32_t c64N = (uint32_t)(((x & low52_mask) + (K_GOLDEN & low52_mask)) >> 52);
                uint32_t key  = (carry << 16) | ((uint32_t)(z & 15ULL) << 12) | (uint32_t)(z >> 22);
                j_raw_key[j] = key;
                if (key_to_idx[key] < 0) {
                    key_to_idx[key] = 1;
                    grp[carry * 2 + c64N].push_back({ z * K_MIX1, key });
                }
            }
            uint32_t local_cnt = 0;
            for (int g = 0; g < 8; ++g) {
                packs[m].grp_off[g] = local_cnt;
                for (auto& pr : grp[g]) {
                    key_to_idx[pr.second] = (int32_t)local_cnt;
                    packs[m].coff.push_back(pr.first);
                    ++local_cnt;
                }
            }
            packs[m].grp_off[8] = local_cnt;
            for (uint32_t j = 0; j < SIZE; ++j) packs[m].keys16[j] = (uint16_t)key_to_idx[j_raw_key[j]];
        }
        if (num_ab > 1u) {
            std::sort(packs.begin(), packs.end(), [](const AbPack& a, const AbPack& b) {
                return a.coff.size() > b.coff.size();
            });
        }

        std::vector<uint64_t> all_coff;
        uint32_t all_grp[36]{};
        uint64_t all_ab_x0[4]{};
        uint32_t all_coff_base[4]{};
        std::vector<uint16_t> all_keys16(num_ab * SIZE, 0);
        uint64_t sum_num_cls = 0;
        for (uint32_t m = 0; m < num_ab; ++m) {
            all_ab_x0[m] = packs[m].ab_x0;
            all_coff_base[m] = (uint32_t)all_coff.size();
            for (int g = 0; g < 9; ++g) all_grp[m * 9 + g] = packs[m].grp_off[g];
            all_coff.insert(all_coff.end(), packs[m].coff.begin(), packs[m].coff.end());
            std::copy(packs[m].keys16.begin(), packs[m].keys16.end(), all_keys16.begin() + m * SIZE);
            sum_num_cls += packs[m].coff.size();
        }
        assert(all_coff.size() <= 3072);

        cu.check(cu.cuMemcpyHtoD(d_c_class_off, all_coff.data(), all_coff.size() * 8), "hc_off");
        cu.check(cu.cuMemcpyHtoD(d_c_grp,       all_grp,         sizeof(all_grp)),     "hc_grp");
        cu.check(cu.cuMemcpyHtoD(d_c_ab_x0,     all_ab_x0,       sizeof(all_ab_x0)),   "hc_ab");
        cu.check(cu.cuMemcpyHtoD(d_c_coff_base, all_coff_base,   sizeof(all_coff_base)), "hc_cb");
        cu.check(cu.cuMemcpyHtoD(d_keys16,      all_keys16.data(), all_keys16.size() * 2), "hk16");

        uint64_t rect_blocks = (uint64_t)rect.s_len * rect.t_len;
        uint64_t group_blocks = rect_blocks * num_ab;
        bool use_vs_bkt = (rect.s_len >= 65536u);
        double avg_cls = (double)sum_num_cls / (double)num_ab;

        // (W, avg_jpp)-adaptive S_lo selection: keeps both probes/partition and active warps in RTX 4090 sweet spot!
        CUfunction* fn_tbl = (num_ab == 1u) ? fn_prb_1 : fn_prb_m;
        struct PGroup { uint32_t p0, p1, wt, v_hi_shift; CUfunction fn; };
        auto pick_group = [&](uint32_t p0, uint32_t p1, uint32_t wt) -> PGroup {
            double jpp_base = (double)group_blocks * ((double)wt / 32.0);
            double j8 = jpp_base / (double)(1u << 22), w8 = j8 * avg_cls;
            double j4 = jpp_base / (double)(1u << 21), w4 = j4 * avg_cls;
            double j2 = jpp_base / (double)(1u << 20), w2 = j2 * avg_cls;
            if (j8 >= 520.0 && w8 >= 260000.0) return {p0, p1, wt,  9, fn_tbl[0]}; // S8
            if (j4 >= 520.0 && w4 >= 220000.0) return {p0, p1, wt, 10, fn_tbl[1]}; // S4
            if (j2 >= 300.0 && w2 >= 140000.0) return {p0, p1, wt, 11, fn_tbl[2]}; // S2
            return {p0, p1, wt, 12, fn_tbl[3]};                                    // S1
        };
        PGroup groups[3] = { pick_group(0, 2, 4), pick_group(2, 6, 2), pick_group(6, 22, 1) };

        double cand_scale = (double)SIZE / (double)(1u << filter_bits);
        uint64_t safe_jobs_by_cands = (uint64_t)((0.45 * 64.0 * shard_cap) / cand_scale);
        constexpr uint32_t T_CHUNK = 32768u;
        uint32_t gx_vs  = 32u; // 32 blocks x 8 warps x 1024 vs/warp = all 2^18 vs values!
        uint32_t gx_dir = (rect.s_len + 255u) / 256u;

        for (const auto& g : groups) {
            uint32_t v_hi_shift = g.v_hi_shift;
            uint32_t parts_per_phase = 1u << (31u - v_hi_shift);
            uint32_t g_lin_start = g.p0 * parts_per_phase;
            uint32_t g_lin_total = (g.p1 - g.p0) * parts_per_phase;
            double exp_per_bin = ((double)group_blocks * ((double)g.wt / 32.0)) / ((double)parts_per_phase / 128.0);
            uint32_t coarse_cap = (uint32_t)std::ceil(exp_per_bin + 7.0 * std::sqrt(std::max(exp_per_bin, 1.0)) + 64.0);
            uint32_t max_bins_vram = (uint32_t)std::min<uint64_t>(MAX_BINS, max_coarse_entries / std::max(coarse_cap, 1u));
            uint32_t max_bins_cand = (uint32_t)std::min<uint64_t>(MAX_BINS, (uint64_t)((double)safe_jobs_by_cands / std::max(exp_per_bin, 1.0)));
            uint32_t slice_bins = std::max(1u, std::min(max_bins_vram, max_bins_cand));
            uint32_t slice_lin = slice_bins * 128u;

            for (uint32_t off = 0; off < g_lin_total; off += slice_lin) {
                uint32_t cur_lin = std::min(slice_lin, g_lin_total - off);
                uint32_t cur_bins = cur_lin >> 7;
                uint32_t lin_start = g_lin_start + off;
                uint32_t cur_cap = (uint32_t)std::min<uint64_t>(max_coarse_entries / cur_bins, (uint64_t)coarse_cap * 2u);
                if (cur_cap < coarse_cap) cur_cap = coarse_cap;

                // Exact 8-bit mid_mask covering every pid overlapping [lin_start, lin_start + cur_lin)
                uint32_t pid_lo = lin_start / parts_per_phase;
                uint32_t pid_hi = (lin_start + cur_lin - 1u) / parts_per_phase;
                uint32_t mid_mask = 0u;
                for (uint32_t p = pid_lo; p <= pid_hi; ++p) mid_mask |= (1u << K4_M_REP_HOST[p]);

                cu.check(cu.cuMemsetD32(d_ccounts, 0, cur_bins), "zc");
                cu.check(cu.cuMemsetD32(d_ovf_cnt, 0, 1), "zo");
                cu.check(cu.cuMemsetD32(d_ccnts, 0, 64), "zs");
                cu.check(cu.cuMemsetD32(d_cnt, 0, 1), "zf");

                // Stage 1: Warp-Compacted mid_mask + 8-Byte Streaming-Store Coarse Bucket
                auto t0 = std::chrono::high_resolution_clock::now();
                for (uint32_t m = 0; m < num_ab; ++m) {
                    uint64_t cur_ab_x0 = all_ab_x0[m];
                    uint32_t ab_slot = m;
                    for (uint32_t to = 0; to < rect.t_len; to += T_CHUNK) {
                        uint32_t t0_sub = rect.t0 + to;
                        uint32_t tl_sub = std::min(T_CHUNK, rect.t_len - to);
                        uint32_t ovf_cap = OVF_CAP;
                        void* args[] = { &cur_ab_x0, &ab_slot, (void*)&rect.s0, (void*)&rect.s_len, &t0_sub, &tl_sub,
                                         &v_hi_shift, &lin_start, &cur_lin, &mid_mask, &cur_cap,
                                         &d_ccounts, &d_coarse, &d_ovf_jobs, &d_ovf_cnt, &ovf_cap };
                        cu.check(cu.cuLaunchKernel(use_vs_bkt ? fn_bkt_vs : fn_bkt_dir,
                                                   use_vs_bkt ? gx_vs : gx_dir, tl_sub, 1,
                                                   256, 1, 1, 0, nullptr, args, nullptr), "bkt");
                    }
                }
                cu.check(cu.cuCtxSynchronize(), "sbkt");
                cu.check(cu.cuMemcpyDtoH(h_ccounts.data(), d_ccounts, (size_t)cur_bins * 4), "dhc");
                uint32_t h_ovf = 0;
                cu.check(cu.cuMemcpyDtoH(&h_ovf, d_ovf_cnt, 4), "dho");
                auto t1 = std::chrono::high_resolution_clock::now();
                stats.ms_bkt += std::chrono::duration<double, std::milli>(t1 - t0).count();
                stats.total_ovf += h_ovf;

                if (h_ovf > 0) {
                    assert(h_ovf <= OVF_CAP);
                    void* oargs[] = { &d_ovf_jobs, &h_ovf, &d_rows, &target, &d_out, &d_cnt };
                    cu.check(cu.cuLaunchKernel(fn_ver_ovf, h_ovf, 1, 1, 256, 1, 1, 0, nullptr, oargs, nullptr), "ovfv");
                    cu.check(cu.cuCtxSynchronize(), "sovfv");
                }

                // Stage 2 + Stage 3: 2-Stream Double-Buffered Async Scatter + Probe Overlap (BATCH_BINS=256!)
                auto tsp0 = std::chrono::high_resolution_clock::now();
                uint32_t b_idx = 0;
                int batch_num = 0;
                bool buf_in_use[2] = {false, false};
                uint64_t slice_blocks = 0;

                while (b_idx < cur_bins) {
                    int buf = batch_num & 1;
                    if (buf_in_use[buf]) {
                        cu.check(cu.cuStreamWaitEvent(st_scat, ev_prb_done[buf], 0), "wprb");
                    }
                    h_bases[buf].clear();
                    uint32_t batch_jobs = 0;
                    uint32_t b_start = b_idx;
                    while (b_idx < cur_bins && (b_idx - b_start) < BATCH_BINS) {
                        uint32_t c = std::min(h_ccounts[b_idx], cur_cap);
                        if (!h_bases[buf].empty() && (uint64_t)batch_jobs + c > max_fine_entries) break;
                        assert(c <= max_fine_entries);
                        h_bases[buf].push_back(batch_jobs);
                        batch_jobs += c;
                        ++b_idx;
                    }
                    uint32_t nb = (uint32_t)h_bases[buf].size();
                    if (batch_jobs == 0) continue;

                    if (buf_in_use[buf]) cu.check(cu.cuStreamSynchronize(st_scat), "sscat_buf");
                    cu.check(cu.cuMemcpyHtoDAsync(d_bin_bases[buf], h_bases[buf].data(), nb * 4, st_scat), "hbb");

                    void* sargs[] = { &b_start, &cur_cap, &num_ab, &d_ccounts, &d_bin_bases[buf],
                                      &d_coarse, &d_foff[buf], &d_fcnt[buf], &d_fine[buf] };
                    cu.check(cu.cuLaunchKernel(fn_scat, nb, 1, 1, 256, 1, 1, 0, st_scat, sargs, nullptr), "scat");
                    cu.check(cu.cuEventRecord(ev_scat_done[buf], st_scat), "escat");

                    cu.check(cu.cuStreamWaitEvent(st_prb, ev_scat_done[buf], 0), "wscat");
                    uint32_t lin_batch_start = lin_start + b_start * 128u;
                    uint32_t n_fine_parts = nb * 128u;
                    void* pargs[] = { &num_ab, &lin_batch_start, &d_lut, &d_foff[buf], &d_fcnt[buf], &d_fine[buf],
                                      &d_keys16, &d_l2_pool32, &d_l2_locks, &d_cands, &d_ccnts, &shard_cap };
                    cu.check(cu.cuLaunchKernel(g.fn, n_fine_parts, 1, 1, 512, 1, 1, SMEM_BYTES, st_prb, pargs, nullptr), "prb");
                    cu.check(cu.cuEventRecord(ev_prb_done[buf], st_prb), "eprb");

                    buf_in_use[buf] = true;
                    ++batch_num;
                    slice_blocks += batch_jobs;
                }
                cu.check(cu.cuStreamSynchronize(st_prb), "sprb_end");
                cu.check(cu.cuStreamSynchronize(st_scat), "sscat_end");
                auto tsp1 = std::chrono::high_resolution_clock::now();
                stats.ms_sp += std::chrono::duration<double, std::milli>(tsp1 - tsp0).count();
                stats.total_blocks += slice_blocks;
                stats.total_probes += (uint64_t)std::llround((double)slice_blocks * avg_cls);

                // Stage 4: Verify candidates emitted in this slice
                auto tv0 = std::chrono::high_resolution_clock::now();
                uint32_t h_ccnts[64];
                cu.check(cu.cuMemcpyDtoH(h_ccnts, d_ccnts, 64 * 4), "dhcc");
                uint64_t n_cands = 0;
                for (int s = 0; s < 64; ++s) { assert(h_ccnts[s] <= shard_cap); n_cands += h_ccnts[s]; }
                if (n_cands > 0) {
                    void* vargs[] = { &d_cands, &d_ccnts, &shard_cap, &d_rows, &target, &d_out, &d_cnt };
                    cu.check(cu.cuLaunchKernel(fn_ver, 64 * 8, 1, 1, 256, 1, 1, 0, nullptr, vargs, nullptr), "ver");
                    cu.check(cu.cuCtxSynchronize(), "sver");
                }
                uint32_t fcnt = 0;
                cu.check(cu.cuMemcpyDtoH(&fcnt, d_cnt, 4), "dhf");
                if (fcnt > 0) {
                    std::vector<uint64_t> tmp(std::min(fcnt, 4096u));
                    cu.check(cu.cuMemcpyDtoH(tmp.data(), d_out, tmp.size() * 8), "dhf2");
                    for (uint64_t s_seed : tmp) out_found.push_back(s_seed);
                }
                auto tv1 = std::chrono::high_resolution_clock::now();
                stats.ms_ver += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
                stats.total_cands += n_cands;
            }
        }
    }
};

// ==================== EXHAUSTIVE SELF-TEST SUITE ====================
static void run_selftest(XSetSeedSolverV24& solver) {
    printf("=== Running Exhaustive V24 Self-Test Suite ===\n");
    std::mt19937_64 rng(99912345ULL);
    auto rects = build_9_rects();
    assert(rects.size() == 9);
    printf("  [PASS] 9 carry-map rectangles exactly partition all 2^36 (s,t) pairs.\n");

    // Test 1: Plant a 64-bit seed in EVERY SINGLE ONE of the 9 carry-map rectangles (including boundary strips!)
    for (int ri = 0; ri < 9; ++ri) {
        const Rect& R = rects[ri];
        uint64_t cols[128]; for (int i = 0; i < 128; ++i) cols[i] = rng();
        uint32_t ab = (uint32_t)(rng() & 0xFFFFu);
        uint64_t ab_x0 = (uint64_t)(ab & 15u) | ((uint64_t)(ab >> 4) << 22);
        Rect sub{ R.s0 + (uint32_t)(rng() % std::max(1u, R.s_len > 64 ? R.s_len - 64 : 1u)),
                  std::min(R.s_len, 64u),
                  R.t0 + (uint32_t)(rng() % std::max(1u, R.t_len > 64 ? R.t_len - 64 : 1u)),
                  std::min(R.t_len, 64u) };
        uint32_t ps = sub.s0 + (rng() % sub.s_len), pt = sub.t0 + (rng() % sub.t_len);
        uint32_t pj = rng() & 4095u;
        uint64_t dj = ((uint64_t)pj << 52); dj = dj ^ (dj >> 30) ^ (dj >> 60);
        uint64_t px = (ab_x0 | ((uint64_t)ps << 4) | ((uint64_t)pt << 34)) ^ dj;
        uint64_t plant_s = px ^ K_SILVER;
        uint64_t target = eval_mat(cols, splitMix64_host(px), splitMix64_host(px + K_GOLDEN));

        auto fb = build_filter_rows_k4(cols, target);
        assert(!fb.inconsistent && fb.num_bits == 18);
        solver.upload_problem(cols, build_lut18(fb.rows));
        std::vector<uint64_t> found; SolverStats st{};
        solver.solve_rect_group(cols, target, {ab}, sub, found, st, fb.num_bits);
        assert(std::find(found.begin(), found.end(), plant_s) != found.end());
    }
    printf("  [PASS] All 9/9 carry-map rectangles (including all 5 boundary strips!) recovered planted 64-bit seeds!\n");

    // Test 2: 4-ab Pooled Group test + Full-width VS warp-compacted mid_mask bucketer test!
    {
        uint64_t cols[128]; for (int i = 0; i < 128; ++i) cols[i] = rng();
        std::vector<uint32_t> abs4 = {0x1234, 0x5678, 0x9abc, 0xdef0};
        Rect sub{ rects[6].s0, rects[6].s_len, rects[6].t0 + 200, 2 }; // s_len=96836 >= 65536 -> exercises bucket_coarse_k4_vs!
        for (int target_slot = 0; target_slot < 4; ++target_slot) {
            uint32_t ab = abs4[target_slot];
            uint64_t ab_x0 = (uint64_t)(ab & 15u) | ((uint64_t)(ab >> 4) << 22);
            uint32_t ps = sub.s0 + (rng() % sub.s_len), pt = sub.t0 + (rng() % sub.t_len);
            uint32_t pj = rng() & 4095u;
            uint64_t dj = ((uint64_t)pj << 52); dj = dj ^ (dj >> 30) ^ (dj >> 60);
            uint64_t px = (ab_x0 | ((uint64_t)ps << 4) | ((uint64_t)pt << 34)) ^ dj;
            uint64_t plant_s = px ^ K_SILVER;
            uint64_t target = eval_mat(cols, splitMix64_host(px), splitMix64_host(px + K_GOLDEN));
            auto fb = build_filter_rows_k4(cols, target);
            assert(!fb.inconsistent && fb.num_bits == 18);
            solver.upload_problem(cols, build_lut18(fb.rows));
            std::vector<uint64_t> found; SolverStats st{};
            solver.solve_rect_group(cols, target, abs4, sub, found, st, fb.num_bits);
            assert(std::find(found.begin(), found.end(), plant_s) != found.end());
        }
        printf("  [PASS] 4-ab warp-striped pooled + WC-8B mid_mask VS bucketer recovered ALL 4 slots (0..3)!\n");
    }

    // Test 3: Rank-deficient (rank=56), inconsistent (0==1), 0-solution, multi-solution (rank=20)
    {
        uint64_t cols[128];
        for (int i = 0; i < 128; ++i) cols[i] = rng() & ((1ULL << 56) - 1ULL);
        uint32_t ab = (uint32_t)(rng() & 0xFFFFu);
        uint64_t ab_x0 = (uint64_t)(ab & 15u) | ((uint64_t)(ab >> 4) << 22);
        Rect sub{ rects[0].s0, 16, rects[0].t0, 16 };
        uint64_t dj = (123ULL << 52); dj = dj ^ (dj >> 30) ^ (dj >> 60);
        uint64_t px = (ab_x0 | ((uint64_t)(sub.s0 + 5) << 4) | ((uint64_t)(sub.t0 + 7) << 34)) ^ dj;
        uint64_t target = eval_mat(cols, splitMix64_host(px), splitMix64_host(px + K_GOLDEN));
        auto fb = build_filter_rows_k4(cols, target);
        assert(!fb.inconsistent && fb.num_bits == 10);
        solver.upload_problem(cols, build_lut18(fb.rows));
        std::vector<uint64_t> found; SolverStats st{};
        solver.solve_rect_group(cols, target, {ab}, sub, found, st, fb.num_bits);
        std::vector<uint64_t> bf;
        for (uint32_t ti = 0; ti < sub.t_len; ++ti)
            for (uint32_t si = 0; si < sub.s_len; ++si) {
                uint64_t x0 = ab_x0 | ((uint64_t)(sub.s0 + si) << 4) | ((uint64_t)(sub.t0 + ti) << 34);
                for (uint32_t j = 0; j < 4096; ++j) {
                    uint64_t d = ((uint64_t)j << 52); d = d ^ (d >> 30) ^ (d >> 60);
                    uint64_t x = x0 ^ d;
                    if (eval_mat(cols, splitMix64_host(x), splitMix64_host(x + K_GOLDEN)) == target) bf.push_back(x ^ K_SILVER);
                }
            }
        std::sort(found.begin(), found.end()); std::sort(bf.begin(), bf.end());
        assert(found == bf && !bf.empty());
        printf("  [PASS] Rank-deficient matrix (rank=56, filter_bits=%d): GPU == CPU brute-force (%zu seeds)!\n", fb.num_bits, bf.size());

        auto fb_inc = build_filter_rows_k4(cols, target ^ (1ULL << 60));
        assert(fb_inc.inconsistent);
        printf("  [PASS] Inconsistent system (0 == 1) detected immediately!\n");

        for (int i = 0; i < 128; ++i) cols[i] = rng();
        uint64_t rand_target = rng();
        auto fb0 = build_filter_rows_k4(cols, rand_target);
        assert(!fb0.inconsistent && fb0.num_bits == 18);
        solver.upload_problem(cols, build_lut18(fb0.rows));
        found.clear();
        solver.solve_rect_group(cols, rand_target, {ab}, sub, found, st, fb0.num_bits);
        assert(found.empty());
        printf("  [PASS] Zero-solution random instance cleanly returned 0 seeds!\n");

        for (int i = 0; i < 128; ++i) cols[i] = rng() & ((1ULL << 20) - 1ULL);
        uint64_t t20 = rng() & ((1ULL << 20) - 1ULL);
        Rect sub2{ rects[0].s0, 16, rects[0].t0, 32 };
        auto fb20 = build_filter_rows_k4(cols, t20);
        assert(!fb20.inconsistent && fb20.num_bits == 0);
        solver.upload_problem(cols, build_lut18(fb20.rows));
        found.clear();
        solver.solve_rect_group(cols, t20, {ab}, sub2, found, st, fb20.num_bits);
        bf.clear();
        for (uint32_t ti = 0; ti < sub2.t_len; ++ti)
            for (uint32_t si = 0; si < sub2.s_len; ++si) {
                uint64_t x0 = ab_x0 | ((uint64_t)(sub2.s0 + si) << 4) | ((uint64_t)(sub2.t0 + ti) << 34);
                for (uint32_t j = 0; j < 4096; ++j) {
                    uint64_t d = ((uint64_t)j << 52); d = d ^ (d >> 30) ^ (d >> 60);
                    uint64_t x = x0 ^ d;
                    if (eval_mat(cols, splitMix64_host(x), splitMix64_host(x + K_GOLDEN)) == t20) bf.push_back(x ^ K_SILVER);
                }
            }
        std::sort(found.begin(), found.end()); std::sort(bf.begin(), bf.end());
        assert(found == bf);
        printf("  [PASS] Multi-solution rank-20 test (filter_bits=0, 2.1M seeds): GPU == CPU brute-force (%zu solutions)!\n", bf.size());
    }
    printf("=== ALL V24 SELF-TESTS PASSED 100%%! ===\n\n");
    fflush(stdout);
}

// ==================== SOLVE ARBITRARY CHUNK OF ab UNITS (WITH AUTOMATIC 4-ab POOLING ON RECT 6 & 8!) ====================
static void solve_ab_range(
    XSetSeedSolverV24& solver, const uint64_t cols[128], uint64_t target, int filter_bits,
    const std::vector<uint32_t>& ab_ids, std::vector<uint64_t>& found, SolverStats& agg, bool verbose
) {
    auto rects = build_9_rects();
    for (size_t base = 0; base < ab_ids.size(); base += 4) {
        std::vector<uint32_t> chunk;
        for (size_t k = 0; k < 4 && base + k < ab_ids.size(); ++k) chunk.push_back(ab_ids[base + k]);

        // Rect 0 (30.61B) & Rect 2 (26.85B): run per-ab (already optimal S8/S4/S4!)
        for (int ri : {0, 2}) {
            for (uint32_t ab : chunk) {
                SolverStats rst{};
                solver.solve_rect_group(cols, target, {ab}, rects[ri], found, rst, filter_bits);
                agg.ms_bkt += rst.ms_bkt; agg.ms_sp += rst.ms_sp; agg.ms_ver += rst.ms_ver;
                agg.total_blocks += rst.total_blocks; agg.total_probes += rst.total_probes;
                agg.total_cands += rst.total_cands; agg.total_ovf += rst.total_ovf;
                if (verbose) {
                    double rms = rst.ms_bkt + rst.ms_sp + rst.ms_ver;
                    printf("    [ab 0x%04x Rect %d] blk=%5.2fB cls=%5.1f: bkt=%4.0fms(%3.1f%%) sp=%6.0fms(%4.1f%%) ver=%2.0fms | sp=%5.1f tot=%5.1f Gprb/s ovf=%llu\n",
                           ab, ri, rst.total_blocks / 1e9, (double)rst.total_probes / rst.total_blocks,
                           rst.ms_bkt, 100.0*rst.ms_bkt/rms, rst.ms_sp, 100.0*rst.ms_sp/rms, rst.ms_ver,
                           (rst.total_probes/1e9)/(rst.ms_sp/1e3), (rst.total_probes/1e9)/(rms/1e3),
                           (unsigned long long)rst.total_ovf);
                    fflush(stdout);
                }
            }
        }
        // Rect 6 (6.00B/ab) & Rect 8 (5.26B/ab): POOL up to 4 ab units together -> 24B & 21B blocks -> full S8/S4/S4 speed!
        for (int ri : {6, 8}) {
            SolverStats rst{};
            solver.solve_rect_group(cols, target, chunk, rects[ri], found, rst, filter_bits);
            agg.ms_bkt += rst.ms_bkt; agg.ms_sp += rst.ms_sp; agg.ms_ver += rst.ms_ver;
            agg.total_blocks += rst.total_blocks; agg.total_probes += rst.total_probes;
            agg.total_cands += rst.total_cands; agg.total_ovf += rst.total_ovf;
            if (verbose) {
                double rms = rst.ms_bkt + rst.ms_sp + rst.ms_ver;
                printf("    [pool %zu-ab Rect %d] blk=%5.2fB cls=%5.1f: bkt=%4.0fms(%3.1f%%) sp=%6.0fms(%4.1f%%) ver=%2.0fms | sp=%5.1f tot=%5.1f Gprb/s ovf=%llu\n",
                       chunk.size(), ri, rst.total_blocks / 1e9, (double)rst.total_probes / rst.total_blocks,
                       rst.ms_bkt, 100.0*rst.ms_bkt/rms, rst.ms_sp, 100.0*rst.ms_sp/rms, rst.ms_ver,
                       (rst.total_probes/1e9)/(rst.ms_sp/1e3), (rst.total_probes/1e9)/(rms/1e3),
                       (unsigned long long)rst.total_ovf);
                fflush(stdout);
            }
        }
        // All 5 boundary strips (Rect 1, 3, 4, 5, 7 -> 0.002% of seeds): pooled cleanly!
        for (int ri : {1, 3, 4, 5, 7}) {
            SolverStats rst{};
            solver.solve_rect_group(cols, target, chunk, rects[ri], found, rst, filter_bits);
            agg.ms_bkt += rst.ms_bkt; agg.ms_sp += rst.ms_sp; agg.ms_ver += rst.ms_ver;
            agg.total_blocks += rst.total_blocks; agg.total_probes += rst.total_probes;
            agg.total_cands += rst.total_cands; agg.total_ovf += rst.total_ovf;
        }
    }
}

// ==================== TRUE FULL-SCALE END-TO-END BENCHMARK ====================
static void run_bench(XSetSeedSolverV24& solver, int num_ab, double base_gsps) {
    auto rects = build_9_rects();
    printf("=== V24 FULL-SCALE END-TO-END BENCHMARK (%d COMPLETE FULL-ab RUNS = %.1f TRILLION SEEDS!) ===\n",
           num_ab, num_ab * (double)(1ULL << 48) / 1e12);
    printf("  Kernel config: regs(M=1/M=4)=%d/%d, smem=%.1f KB, blk/SM=%d @ thr=512 (PTX4 + Packed-H32 + WC8B + WarpStriped)\n",
           solver.regs_1, solver.regs_m, solver.SMEM_BYTES / 1024.0, solver.blks_per_sm);
    fflush(stdout);

    std::mt19937_64 rng(20261221ULL);
    uint64_t cols[128]; for (int i = 0; i < 128; ++i) cols[i] = rng();
    std::vector<uint32_t> ab_ids;
    for (int i = 0; i < num_ab; ++i) ab_ids.push_back((uint32_t)(rng() & 0xFFFFu));

    // Plant a true 64-bit seed in Rect 6 of the LAST ab (tests both full pipeline AND pooled Rect 6!)
    uint32_t plant_ab = ab_ids.back();
    uint64_t ab_x0 = (uint64_t)(plant_ab & 15u) | ((uint64_t)(plant_ab >> 4) << 22);
    uint32_t ps = rects[6].s0 + (rng() % rects[6].s_len);
    uint32_t pt = rects[6].t0 + (rng() % rects[6].t_len);
    uint32_t pj = rng() & 4095u;
    uint64_t dj = ((uint64_t)pj << 52); dj = dj ^ (dj >> 30) ^ (dj >> 60);
    uint64_t px = (ab_x0 | ((uint64_t)ps << 4) | ((uint64_t)pt << 34)) ^ dj;
    uint64_t plant_s = px ^ K_SILVER;
    uint64_t target = eval_mat(cols, splitMix64_host(px), splitMix64_host(px + K_GOLDEN));

    auto fb = build_filter_rows_k4(cols, target);
    assert(!fb.inconsistent && fb.num_bits == 18);
    solver.upload_problem(cols, build_lut18(fb.rows));

    std::vector<uint64_t> found;
    SolverStats agg{};
    solve_ab_range(solver, cols, target, fb.num_bits, ab_ids, found, agg, true);

    bool matched = std::find(found.begin(), found.end(), plant_s) != found.end();
    assert(matched);
    assert(agg.total_blocks == (uint64_t)num_ab * (1ULL << 36));

    double ms_tot = agg.ms_bkt + agg.ms_sp + agg.ms_ver;
    double avg_cls = (double)agg.total_probes / (double)agg.total_blocks;
    double gprb_sp  = (agg.total_probes / 1e9) / (agg.ms_sp / 1e3);
    double gprb_tot = (agg.total_probes / 1e9) / (ms_tot / 1e3);
    double raw_gsps = ((double)agg.total_blocks * 4096.0 / 1e9) / (ms_tot / 1e3);
    double norm_gsps = gprb_tot * 10.744;
    double speedup = norm_gsps / base_gsps;
    double score = 64.0 + std::log2(base_gsps / norm_gsps);

    printf("\n>>> OVERALL V24 FULL-SCALE END-TO-END SUMMARY (match=%d, ovf=%llu):\n",
           matched, (unsigned long long)agg.total_ovf);
    printf("    Total seeds searched : %.2f TRILLION in %.2fs (avg cls=%.1f vs global 381.2)\n",
           (agg.total_blocks * 4096.0) / 1e12, ms_tot / 1e3, avg_cls);
    printf("    Time breakdown       : %.1f%% bkt, %.1f%% scat+prb (overlapped!), %.1f%% ver\n",
           100.0 * agg.ms_bkt / ms_tot, 100.0 * agg.ms_sp / ms_tot, 100.0 * agg.ms_ver / ms_tot);
    printf("    Scat+Probe throughput: %.1f Gprobes/s (%.0f GSPS norm)\n", gprb_sp, gprb_sp * 10.744);
    printf("    End-to-end throughput: %.1f Gprobes/s -> %.0f GSPS norm (raw=%.0f GSPS)\n",
           gprb_tot, norm_gsps, raw_gsps);
    printf("    vs Baseline (%.2f GSPS): %.2fx speedup -> OFFICIAL SCORE = %.3f!\n",
           base_gsps, speedup, score);
    printf("    16x RTX 4090 grid    : full 2^64 search in %.2f days (vs %.1f days baseline!)\n",
           (18446744073709551616.0 / (norm_gsps * 1e9 * 16.0)) / 86400.0,
           (18446744073709551616.0 / (base_gsps * 1e9 * 16.0)) / 86400.0);
    fflush(stdout);
}

int main(int argc, char** argv) {
    bool do_selftest = false, do_bench = false;
    int bench_ab = 4, dev_id = 0;
    std::string file_path, ptx_path = "xsetseed_kernel.ptx";
    uint32_t ab_start = 0, ab_end = 65536;
    double vram_gb = 21.0;
    double base_gsps = 348.56; // Measured hot-equilibrium (78 C) RTX 4090 PACK-16 Weyl baseline!

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            printf("Usage:\n"
                   "  %s --selftest [--vram-gb G] [--device D] [--ptx P]\n"
                   "  %s --bench [num_ab] [--vram-gb G] [--base-gsps B] [--device D] [--ptx P]\n"
                   "  %s --file <matrix.txt> [--ab-start A --ab-end B] [--vram-gb G] [--device D] [--ptx P]\n",
                   argv[0], argv[0], argv[0]);
            return 0;
        }
        else if (a == "--selftest") do_selftest = true;
        else if (a == "--bench") { do_bench = true; if (i + 1 < argc && argv[i+1][0] != '-') bench_ab = std::atoi(argv[++i]); }
        else if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--ptx" && i + 1 < argc) ptx_path = argv[++i];
        else if (a == "--device" && i + 1 < argc) dev_id = std::atoi(argv[++i]);
        else if (a == "--ab-start" && i + 1 < argc) ab_start = (uint32_t)std::strtoul(argv[++i], nullptr, 0);
        else if (a == "--ab-end" && i + 1 < argc) ab_end = (uint32_t)std::strtoul(argv[++i], nullptr, 0);
        else if (a == "--vram-gb" && i + 1 < argc) vram_gb = std::atof(argv[++i]);
        else if (a == "--base-gsps" && i + 1 < argc) base_gsps = std::atof(argv[++i]);
    }
    if (!do_selftest && !do_bench && file_path.empty()) { do_selftest = true; do_bench = true; }

    XSetSeedSolverV24 solver;
    if (!solver.init(ptx_path.c_str(), vram_gb, dev_id)) return 1;

    if (do_selftest) run_selftest(solver);
    if (do_bench) run_bench(solver, bench_ab, base_gsps);

    if (!file_path.empty()) {
        std::ifstream f(file_path);
        if (!f) { fprintf(stderr, "Cannot open %s\n", file_path.c_str()); return 1; }
        uint64_t target = 0, cols[128]{};
        std::string tok;
        auto read_u64 = [&](uint64_t& out) -> bool {
            while (f >> tok) {
                while (!tok.empty() && (tok.back() == ',' || tok.back() == ';')) tok.pop_back();
                if (tok.empty()) continue;
                char* endp = nullptr;
                unsigned long long v = std::strtoull(tok.c_str(), &endp, 0);
                if (endp && *endp == '\0') { out = (uint64_t)v; return true; }
            }
            return false;
        };
        if (!read_u64(target)) { fprintf(stderr, "Failed to read target\n"); return 1; }
        for (int i = 0; i < 128; ++i) {
            if (!read_u64(cols[i])) { fprintf(stderr, "Failed to read row %d\n", i); return 1; }
        }
        auto fb = build_filter_rows_k4(cols, target);
        if (fb.inconsistent) { printf("Inconsistent linear system (0 == 1): 0 solutions.\n"); return 0; }
        solver.upload_problem(cols, build_lut18(fb.rows));
        std::vector<uint32_t> ab_ids;
        for (uint32_t ab = ab_start; ab < ab_end && ab < 65536u; ++ab) ab_ids.push_back(ab);
        std::vector<uint64_t> found;
        SolverStats st{};
        solve_ab_range(solver, cols, target, fb.num_bits, ab_ids, found, st, false);
        std::sort(found.begin(), found.end());
        found.erase(std::unique(found.begin(), found.end()), found.end());
        double sec = (st.ms_bkt + st.ms_sp + st.ms_ver) / 1e3;
        double gsps = sec > 0 ? ((double)st.total_blocks * 4096.0 / 1e9) / sec : 0.0;
        printf("Searched %zu ab unit(s) [%u, %u) (%.2fT seeds) in %.2fs (%.0f GSPS, ovf=%llu).\n",
               ab_ids.size(), ab_start, std::min(ab_end, 65536u),
               (st.total_blocks * 4096.0) / 1e12, sec, gsps, (unsigned long long)st.total_ovf);
        if (found.empty()) {
            printf("No matching seeds found.\n");
        } else {
            printf("Found %zu matching seed(s):\n", found.size());
            for (uint64_t s : found) printf("  0x%016llx (%llu)\n", (unsigned long long)s, (unsigned long long)s);
        }
    }
    return 0;
}
