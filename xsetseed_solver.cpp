#include "cuda_driver.hpp"
#include "layout.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace std;

constexpr U REFLECT = 1ULL - (1ULL << 14) + (1ULL << 27) - I2;
constexpr u NUM_CHUNKS = 1u << 22; // 4,194,304 chunks of ~2^42 seeds each (band[1b] | mid[13b] | B[8b])

static inline u rev8(u x) {
    u y = 0;
    for (int i = 0; i < 8; i++) y = (y << 1) | ((x >> i) & 1u);
    return y;
}
static inline U F23(U c) { return (M2 * c >> 23) * I2; }
static inline bool reflect14(U t) { return rev8((u)(REFLECT - t) & 255u) < rev8((u)t & 255u); }

static inline u owner_x(U x) {
    U b = (x ^ (x >> 30)) * M1;
    u c = (u)(b ^ (b >> 27)) & L23;
    U f = F23(c);
    U t = f + ((b >> 37) << 14);
    if (reflect14(t)) t = REFLECT - t;
    u band = (u)(f & 1u);
    return (band << 21) | ((u)(t >> 14 & 8191u) << 8) | ((u)(b >> 23) & 255u);
}

static inline u owner_seed(U s) { return owner_x(s ^ S_MASK); }

static inline U splitmix64_cpu(U x) {
    x = (x ^ (x >> 30)) * M1;
    x = (x ^ (x >> 27)) * M2;
    return x ^ (x >> 31);
}

static inline bool verify_seed_cpu(U s, const U orig_rows[128], U orig_target) {
    U x = s ^ S_MASK;
    U lo = splitmix64_cpu(x), hi = splitmix64_cpu(x + G);
    U acc = 0;
    for (int b = 0; b < 64; b++) {
        if ((lo >> b) & 1ULL) acc ^= orig_rows[63 - b];
        if ((hi >> b) & 1ULL) acc ^= orig_rows[127 - b];
    }
    return acc == orig_target;
}

struct Span {
    U rows[64] = {};
    int rank = 0;
    U reduce(U x) const {
        while (x) {
            int j = __builtin_ctzll(x);
            if (!rows[j]) break;
            x ^= rows[j];
        }
        return x;
    }
    void add(U x) {
        x = reduce(x);
        if (x) { rows[__builtin_ctzll(x)] = x; rank++; }
    }
};

static inline u pack27(u v) {
    return (v & 31u) | (((v >> 19) & 255u) << 5) | (((v >> 5) & 16383u) << 18);
}

struct Projection {
    U col[128], target;
    vector<U> forms; // [0..18] = 19 primary (d[0..58], D[0..23]), [19..26] = 8 extra (d[0..58], D[0..31])

    u dot(U v) const {
        u r = 0;
        for (u i = 0; i < forms.size(); i++) r |= u(__builtin_parityll(forms[i] & v)) << i;
        return r;
    }
    void eliminate(int i, vector<U>& dropped) {
        for (u j = 0; j < forms.size(); j++) {
            if (__builtin_parityll(forms[j] & col[i])) {
                U v = forms[j];
                forms.erase(forms.begin() + j);
                for (auto& w : forms) if (__builtin_parityll(w & col[i])) w ^= v;
                dropped.push_back(v);
                break;
            }
        }
    }
    bool setup(Lookups& tab) {
        Span all;
        for (U v : col) all.add(v);
        if (all.reduce(target)) return false;
        for (int i = 0; i < 64; i++) if (all.rows[i]) forms.push_back(1ULL << i);

        vector<U> ignore, extra;
        for (int i = 59; i < 64; i++) eliminate(i, ignore);      // 5 unknown Left cols d[59..63]
        for (int i = 32; i < 64; i++) eliminate(64 + i, ignore); // 32 unknown Right cols D[32..63] -> 27 forms
        for (int i = 24; i < 32; i++) eliminate(64 + i, extra);  // 8 extra cols D[24..31] -> 19 primary forms
        if (forms.size() > 19) forms.resize(19);
        if (extra.size() > 8) extra.resize(8);
        forms.insert(forms.end(), extra.begin(), extra.end());

        tab.target = target;
        for (int k = 0; k < 16; k++) {
            for (u i = 0; i < 256; i++) {
                U v = 0;
                for (int j = 0; j < 8; j++) if ((i >> j) & 1u) v ^= col[k * 8 + j];
                tab.full[k * 256 + i] = v;
                tab.direct[k * 256 + i] = (u)v ^ (u)(v >> 32);
            }
        }
        u col_r[32];
        for (int b = 0; b < 32; b++) col_r[b] = dot(col[64 + b]);
        tab.R0[0] = 0;
        for (u i = 1; i < 4096; i++) {
            int b = __builtin_ctz(i);
            tab.R0[i] = tab.R0[i & (i - 1)] ^ pack27(col_r[b]);
        }
        tab.R1[0] = 0;
        for (u i = 1; i < 4096; i++) {
            int b = __builtin_ctz(i);
            u v = (b == 11) ? (col_r[23] & L19) : col_r[12 + b];
            tab.R1[i] = tab.R1[i & (i - 1)] ^ pack27(v);
        }
        tab.R2[0] = 0;
        for (u i = 1; i < 512; i++) {
            int b = __builtin_ctz(i);
            tab.R2[i] = (uint16_t)(tab.R2[i & (i - 1)] ^ ((col_r[23 + b] >> 19) & 0xFFu));
        }
        for (int k = 0; k < 5; k++) {
            int lim = (k == 4) ? 4 : 8;
            for (u i = 0; i < 256; i++) {
                U v = 0;
                for (int j = 0; j < lim; j++) if ((i >> j) & 1u) v ^= col[23 + 8 * k + j];
                tab.W[k * 256 + i] = pack27(dot(v));
            }
        }
        tab.odd = pack27(col_r[23] & L19);
        tab.flip = pack27(dot(col[58]));
        return true;
    }

    bool use_join() const {
        if (forms.size() != 27) return false;
        Span l, r;
        for (int i = 23; i < 59; i++) l.add(dot(col[i]) & L19);
        for (int i = 0; i < 24; i++) r.add(dot(col[64 + i]) & L19);
        return l.rank >= 18 && r.rank >= 17;
    }

    u schedule(u chunk, vector<Base>& bases, vector<Job>& jobs, u& out_width) const {
        u B = chunk & 255u;
        u mid = (chunk >> 8) & 8191u;
        u band = chunk >> 21;
        u x = min(B, 255u - B);
        int ell = max(1, x ? (32 - __builtin_clz(x)) : 0);
        int zmode = getenv("ZMODE") ? atoi(getenv("ZMODE")) : 1;
        int z = (zmode == 0) ? ((ell <= 5) ? 3 : ((ell == 6) ? 2 : 1))
              : (zmode == 1) ? ((ell <= 5) ? 4 : ((ell == 6) ? 3 : 2))
              : (zmode == 2) ? ((ell <= 5) ? 4 : ((ell == 6) ? 3 : 3))
              : (zmode == 3) ? ((ell <= 5) ? 5 : ((ell == 6) ? 4 : 3))
              :                ((ell <= 5) ? 5 : ((ell == 6) ? 4 : 2));
        out_width = (1u << 14) + (1u << (14 - z));
        u delta_mask = ((14 - z) > ell) ? ((1u << (14 - z)) - (1u << ell)) : 0u;
        u low_mask = (ell > 1) ? ((1u << (ell - 1)) - 1u) : 0u;
        int z_shift = 14 - z;
        u z_mask = (1u << z) - 1u;
        u num_bkt = 1u << ((ell - 1) + z + 8); // <= 131,072 buckets (65,536 under default ZMODE=1)

        U ones = 0;
        for (int i = 23; i < 59; i++) ones ^= col[i];
        u inv = dot(ones), flip = dot(col[58]), y = dot(target);
        u lut[3][256];
        for (int i = 0; i < 3; i++) {
            for (u j = 0; j < 256; j++) {
                U v = 0;
                for (int k = 0; k < 8 && i * 8 + k < 23; k++) if ((j >> k) & 1u) v ^= col[i * 8 + k];
                lut[i][j] = dot(v);
            }
        }

        struct Raw { u c; u bkt; };
        int nt = 1;
#ifdef _OPENMP
        nt = max(1, min(16, omp_get_max_threads()));
#endif
        vector<vector<u>> t_cnt(nt, vector<u>(num_bkt, 0u));
        vector<vector<U>> t_bktT(nt, vector<U>(num_bkt, 0ULL));
        vector<vector<Raw>> t_raws(nt);

        u total_c = L23 + 1u;
        #pragma omp parallel num_threads(nt)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            u c_lo = (u)((uint64_t)total_c * tid / nt);
            u c_hi = (u)((uint64_t)total_c * (tid + 1) / nt);
            auto& lcnt = t_cnt[tid];
            auto& lbT  = t_bktT[tid];
            auto& lraw = t_raws[tid];
            lraw.reserve((c_hi - c_lo) / 2 + 1024);
            for (u c = c_lo; c < c_hi; c++) {
                U f = F23(c);
                if ((u)(f & 1u) != band) continue;
                bool neg = reflect14(f);
                U view = neg ? (REFLECT - f) : f;
                U high = (neg ? ((view >> 14) - mid) : (mid - (view >> 14))) & 8191ULL;
                U T = neg ? (view - (high << 14)) : (view + (high << 14));
                u delta = (u)T & delta_mask;
                U t = T - delta - (((B & 128u) ? -U(delta) : U(delta)) << 27);
                U t35 = t & ((1ULL << 35) - 1ULL);
                u bkt = (u)((t35 >> 27) & 255ULL);
                bkt = (bkt << z) | (u)((t35 >> z_shift) & z_mask);
                if (ell > 1) bkt = (bkt << (ell - 1)) | (u)((t35 >> 1) & low_mask);
                if (lcnt[bkt] == 0) lbT[bkt] = t35;
                lcnt[bkt]++;
                lraw.push_back({c, bkt});
            }
        }

        vector<u> cnt(num_bkt, 0u);
        vector<U> bkt_T(num_bkt, 0ULL);
        for (int t = 0; t < nt; t++) {
            for (u b = 0; b < num_bkt; b++) {
                if (t_cnt[t][b]) {
                    if (cnt[b] == 0) bkt_T[b] = t_bktT[t][b];
                    cnt[b] += t_cnt[t][b];
                }
            }
        }

        struct JMeta { u bkt, count; };
        vector<JMeta> jm;
        jm.reserve(num_bkt);
        for (u b = 0; b < num_bkt; b++) if (cnt[b]) jm.push_back({b, cnt[b]});
        sort(jm.begin(), jm.end(), [](const JMeta& a, const JMeta& b) { return a.count > b.count; });

        vector<u> bkt_pos(num_bkt, 0u);
        jobs.resize(jm.size());
        u off = 0;
        for (u idx = 0; idx < jm.size(); idx++) {
            u b = jm[idx].bkt, n = jm[idx].count;
            bkt_pos[b] = off;
            jobs[idx] = {bkt_T[b], off, off + n};
            off += n;
        }
        bases.resize(off);

        vector<vector<u>> t_pos(nt, vector<u>(num_bkt, 0u));
        for (u b = 0; b < num_bkt; b++) {
            u p = bkt_pos[b];
            for (int t = 0; t < nt; t++) { t_pos[t][b] = p; p += t_cnt[t][b]; }
        }

        #pragma omp parallel num_threads(nt)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& pos = t_pos[tid];
            for (const auto& r : t_raws[tid]) {
                u c = r.c;
                U f = F23(c);
                bool neg = reflect14(f);
                U view = neg ? (REFLECT - f) : f;
                U high = (neg ? ((view >> 14) - mid) : (mid - (view >> 14))) & 8191ULL;
                U T = neg ? (view - (high << 14)) : (view + (high << 14));
                u delta = (u)T & delta_mask;
                U t = T - delta - (((B & 128u) ? -U(delta) : U(delta)) << 27);
                U b = (high << 37) | (U(B) << 23);
                b |= (c ^ (b >> 27)) & L23;
                u dl = (u)(M2 * c) & L23;
                u bias = pack27(y ^ lut[0][dl & 255u] ^ lut[1][(dl >> 8) & 255u] ^ lut[2][dl >> 16]
                         ^ (neg ? inv : 0u) ^ ((((u)(t >> 35) ^ (B >> 7)) & 1u) ? flip : 0u)) ^ 31u;
                bases[pos[r.bkt]++] = {b, bias, delta | (u(neg) << 16)};
            }
        }
        return B;
    }
};

struct Lists {
    vector<RangeL> ranges_l;
    vector<RangeR> ranges_r;
    vector<u> values_l_M1;
    vector<uint16_t> values_r;

    Lists() {
        ranges_l.reserve(1024 * 4 * 4);
        values_l_M1.reserve(380000);
        u M1_lo = (u)M1;
        u gy = (u)(G >> 20) & 1023u, gh = (u)(G >> 50) & 1023u;
        for (u al = 0; al < 1024; al++) {
            for (u pq = 0; pq < 4; pq++) {
                u flags[1024] = {};
                u p = pq >> 1, q = pq & 1u;
                for (u h = 0; h < 1024; h++) {
                    u y = (al ^ h) + gy + p;
                    u z = h + gh + q;
                    flags[(y ^ z) & 1023u] |= 1u << (((y >> 10) << 1) | (z >> 10));
                }
                u v[4][1024];
                u vc[4] = {};
                for (u j = 0; j < 1024; j++) {
                    u fl = flags[j];
                    if (fl) {
                        int idx = (fl == 8) ? 0 : (fl == 9) ? 1 : (fl == 12) ? 2 : 3;
                        v[idx][vc[idx]++] = j * M1_lo;
                    }
                }
                // Store each of the 4 disjoint o-slices 16B-aligned with cyclic tail padding
                vector<u> slices[4];
                slices[0].insert(slices[0].end(), v[1], v[1] + vc[1]); // o=0: k9
                slices[1].insert(slices[1].end(), v[3], v[3] + vc[3]); // o=1: k14
                slices[2].insert(slices[2].end(), v[2], v[2] + vc[2]); // o=2: k12 + k14
                slices[2].insert(slices[2].end(), v[3], v[3] + vc[3]);
                slices[3].insert(slices[3].end(), v[1], v[1] + vc[1]); // o=3: k9 + k8 + k12 + k14
                slices[3].insert(slices[3].end(), v[0], v[0] + vc[0]);
                slices[3].insert(slices[3].end(), v[2], v[2] + vc[2]);
                slices[3].insert(slices[3].end(), v[3], v[3] + vc[3]);
                for (int o = 0; o < 4; o++) {
                    u cnt = (u)slices[o].size();
                    u st = (u)values_l_M1.size();
                    assert((st & 3u) == 0u);
                    ranges_l.push_back({st, cnt});
                    if (cnt) {
                        values_l_M1.insert(values_l_M1.end(), slices[o].begin(), slices[o].end());
                        u pad_to = ((cnt + 3u) + 3u) & ~3u;
                        for (u pad_i = cnt; pad_i < pad_to; pad_i++)
                            values_l_M1.push_back(slices[o][pad_i % cnt]);
                    }
                }
            }
        }

        ranges_r.reserve(256 * 9 * 4 * 4);
        values_r.reserve(500000);
        u g30 = (u)(G >> 30) & 15u, g60 = (u)(G >> 60) & 15u, g0 = (u)G & 15u;
        uint8_t seen[1024];
        for (u ah = 0; ah < 16; ah++) {
            for (u az = 0; az < 16; az++) {
                for (u fp = 0; fp < 3; fp++) {
                    for (u fq = 0; fq < 3; fq++) {
                        for (u pq = 0; pq < 4; pq++) {
                            for (u o = 0; o < 4; o++) {
                                memset(seen, 0, sizeof(seen));
                                u start = (u)values_r.size();
                                for (u h = 0; h < 16; h++) {
                                    u y = h ^ ah, z = y ^ az;
                                    u a = y + g30 + (o >> 1);
                                    u b = h + g60 + (o & 1u);
                                    u d = z + g0;
                                    u cy = a >> 4, cz = d >> 4;
                                    u p = (fp == 2) ? cz : fp;
                                    u q = (fq == 2) ? cy : fq;
                                    if (2u * p + q != pq) continue;
                                    u val = (((a ^ b) & 15u) << 4) | ((a ^ d) & 15u) | (cy << 8) | (cz << 9);
                                    if (!seen[val]) {
                                        seen[val] = 1;
                                        values_r.push_back((uint16_t)val);
                                    }
                                }
                                u cnt = (u)values_r.size() - start;
                                assert(cnt <= 16u);
                                ranges_r.push_back({start, cnt});
                            }
                        }
                    }
                }
            }
        }
    }
};

struct Runner {
    CudaDriver cu;
    CUfunction k_build = nullptr, k_probe = nullptr, k_verify = nullptr, k_direct = nullptr;
    CUdeviceptr alloc(size_t bytes, const void* p = nullptr) {
        CUdeviceptr d;
        cu.check(cu.cuMemAlloc(&d, bytes), "alloc");
        if (p) cu.check(cu.cuMemcpyHtoD(d, p, bytes), "upload");
        return d;
    }
    template <class T> CUdeviceptr upload(const vector<T>& v) {
        return alloc(v.size() * sizeof(T), v.data());
    }
    const vector<Job>* j_ptr = nullptr;
    CUdeviceptr d_tab = 0, d_bases = 0, d_jobs = 0, d_rl = 0, d_rr = 0, d_vl = 0, d_vr = 0;
    CUdeviceptr d_heads[2] = {0,0}, d_next[2] = {0,0}, d_filters[2] = {0,0}, d_coll_k[2] = {0,0}, d_coll_v[2] = {0,0};
    CUdeviceptr d_slot_m[2] = {0,0}, d_cands = 0, d_ncands = 0, d_q = 0, d_out = 0, d_cnt = 0;
    CUstream st_b = nullptr, st_p = nullptr;
    CUevent ev_b[2] = {nullptr, nullptr}, ev_p[2] = {nullptr, nullptr};
    size_t cap_bases = 0, cap_jobs = 0;
    u B = 0, width = 0, njobs = 0, nbases = 0, wave_slots = 11, probe_grid = 66;
    static constexpr u MAX_CANDS = 1u << 26; // 64M cands (512 MB)
    static constexpr u BUILD_SMEM = 65536u + 5120u + 16u;
    // 64K FLT + 16K R0(12b) + 16K R1(12b) + 1K R2 + 2K SH_MB = 99.0 KB exact (101,376 B)!
    static constexpr u PROBE_SMEM = 65536u + 16384u + 16384u + 1024u + 2048u;

    void init_gpu(const Lookups& t, bool join, u slots_override = 0) {
        int dev_id = getenv("CUDA_DEVICE") ? atoi(getenv("CUDA_DEVICE")) : 0;
        if (!cu.init(dev_id)) exit(1);
        auto path = filesystem::canonical("/proc/self/exe").parent_path() / "xsetseed_kernel.ptx";
        CUmodule mod = cu.load_ptx(path.string());
        cu.check(cu.cuModuleGetFunction(&k_build, mod, "build_wave"), "getfn build");
        cu.check(cu.cuModuleGetFunction(&k_probe, mod, "probe_wave"), "getfn probe");
        cu.check(cu.cuModuleGetFunction(&k_verify, mod, "verify_cands"), "getfn verify");
        cu.check(cu.cuModuleGetFunction(&k_direct, mod, "direct"), "getfn direct");
        cu.check(cu.cuFuncSetAttribute(k_build, 8, (int)BUILD_SMEM), "smem build");
        cu.check(cu.cuFuncSetAttribute(k_probe, 8, (int)PROBE_SMEM), "smem probe");
        cu.cuFuncSetAttribute(k_build, 9, 100);
        cu.cuFuncSetAttribute(k_probe, 9, 100);

        d_tab = alloc(sizeof(t), &t);
        d_cnt = alloc(4);
        d_out = alloc(NOUT * 8ULL);

        probe_grid = max(1u, (u)cu.sm_count);
        u max_slots = max(1u, min(MAX_WAVE, probe_grid));
        if (slots_override) {
            if (slots_override > max_slots) {
                fprintf(stderr, "Error: slots=%u exceeds maximum %u on this GPU (%d SMs)\n",
                        slots_override, max_slots, cu.sm_count);
                exit(2);
            }
            wave_slots = slots_override;
        }
        else if (cu.sm_count == 66) wave_slots = 11;
        else if (cu.sm_count == 128) wave_slots = 6;
        else wave_slots = min(max_slots, max(1u, min(MAX_WAVE, (u)((uint64_t)cu.l2_bytes * 40ULL / (100ULL * 4500000ULL)))));

        if (join) {
            Lists ls;
            d_rl = upload(ls.ranges_l);
            d_rr = upload(ls.ranges_r);
            d_vl = upload(ls.values_l_M1);
            d_vr = upload(ls.values_r);
            cu.check(cu.cuStreamCreate(&st_b, 1), "sb");
            cu.check(cu.cuStreamCreate(&st_p, 1), "sp");
            for (int bk = 0; bk < 2; bk++) {
                cu.check(cu.cuEventCreate(&ev_b[bk], 2), "eb");
                cu.check(cu.cuEventCreate(&ev_p[bk], 2), "ep");
                d_heads[bk] = alloc((size_t)wave_slots * HEADS * 4ULL);
                d_next[bk] = alloc((size_t)wave_slots * MAX_WIDTH * 4ULL);
                d_filters[bk] = alloc((size_t)wave_slots * (HEADS / 32u) * 4ULL);
                d_coll_k[bk] = alloc((size_t)wave_slots * MAX_WIDTH * 4ULL);
                d_coll_v[bk] = alloc((size_t)wave_slots * MAX_WIDTH * 4ULL);
                d_slot_m[bk] = alloc((size_t)wave_slots * 4ULL);
            }
            d_cands = alloc((size_t)MAX_CANDS * 8ULL);
            d_ncands = alloc(4);
            d_q = alloc((size_t)probe_grid * 16384ULL); // 16 KB/SM (L1-resident warp queue)
        }
    }

    void run_direct(u lo, u hi, vector<U>& found) {
        cu.check(cu.cuMemsetD32(d_cnt, 0, 1), "reset");
        void* args[] = {&d_tab, &d_bases, &d_out, &d_cnt, &lo, &hi};
        u blocks = min(65536u, hi - lo);
        cu.check(cu.cuLaunchKernel(k_direct, blocks, 1, 1, BUILD_THR, 1, 1, 0, nullptr, args, nullptr), "launch direct");
        cu.check(cu.cuCtxSynchronize(), "sync");
        u hits = 0;
        cu.check(cu.cuMemcpyDtoH(&hits, d_cnt, 4), "count");
        if (hits > NOUT) {
            assert(hi - lo > 1);
            u m = lo + (hi - lo) / 2;
            run_direct(lo, m, found);
            run_direct(m, hi, found);
            return;
        }
        if (hits) {
            vector<U> xs(hits);
            cu.check(cu.cuMemcpyDtoH(xs.data(), d_out, hits * 8ULL), "answers");
            found.insert(found.end(), xs.begin(), xs.end());
        }
    }

    void drain_cands(bool& cand_ovf) {
        u nc = 0;
        cu.check(cu.cuMemcpyDtoH(&nc, d_ncands, 4), "ncands");
        if (nc > MAX_CANDS) { cand_ovf = true; nc = MAX_CANDS; }
        if (nc > 0u) {
            u vblocks = min(65536u, (nc + 255u) / 256u);
            void* v_args[] = {&d_tab, &d_cands, &nc, &d_out, &d_cnt};
            cu.check(cu.cuLaunchKernel(k_verify, vblocks, 1, 1, 256, 1, 1, 0, nullptr, v_args, nullptr), "launch verify");
            cu.check(cu.cuMemsetD32(d_ncands, 0, 1), "reset ncands");
        }
    }

    void run_join_range(u lo_job, u hi_job, vector<U>& found) {
        cu.check(cu.cuMemsetD32(d_cnt, 0, 1), "reset");
        cu.check(cu.cuMemsetD32(d_ncands, 0, 1), "reset ncands");
        bool cand_ovf = false;
        u w_idx = 0;
        {
            u ws0 = lo_job, wn0 = min(wave_slots, hi_job - ws0);
            void* b0[] = {&d_tab, &d_jobs, &d_heads[0], &d_next[0], &d_filters[0], &d_coll_k[0], &d_coll_v[0], &d_slot_m[0], &ws0, &wn0, &B, &width};
            cu.check(cu.cuLaunchKernel(k_build, wn0, 1, 1, BUILD_THR, 1, 1, BUILD_SMEM, st_b, b0, nullptr), "launch build0");
            cu.check(cu.cuEventRecord(ev_b[0], st_b), "rec b0");
        }
        for (u ws = lo_job; ws < hi_job; ws += wave_slots, w_idx++) {
            int bk = (int)(w_idx & 1u);
            u wn = min(wave_slots, hi_job - ws);
            cu.check(cu.cuStreamWaitEvent(st_p, ev_b[bk], 0), "wait b");
            u m_cta = max(1u, probe_grid / wn);
            u pgrid = m_cta * wn;
            assert(pgrid <= probe_grid);
            void* p_args[] = {&d_tab, &d_bases, &d_jobs, &d_rl, &d_rr, &d_vl, &d_vr, &d_heads[bk], &d_next[bk], &d_filters[bk], &d_slot_m[bk], &d_cands, &d_ncands, &d_q, &ws, &wn, &B};
            cu.check(cu.cuLaunchKernel(k_probe, pgrid, 1, 1, PROBE_THR, 1, 1, PROBE_SMEM, st_p, p_args, nullptr), "launch probe");
            cu.check(cu.cuEventRecord(ev_p[bk], st_p), "rec p");

            u ws_nxt = ws + wave_slots;
            if (ws_nxt < hi_job) {
                int nbk = bk ^ 1;
                u wn_nxt = min(wave_slots, hi_job - ws_nxt);
                if (w_idx >= 1u) cu.check(cu.cuStreamWaitEvent(st_b, ev_p[nbk], 0), "wait p");
                void* bn[] = {&d_tab, &d_jobs, &d_heads[nbk], &d_next[nbk], &d_filters[nbk], &d_coll_k[nbk], &d_coll_v[nbk], &d_slot_m[nbk], &ws_nxt, &wn_nxt, &B, &width};
                cu.check(cu.cuLaunchKernel(k_build, wn_nxt, 1, 1, BUILD_THR, 1, 1, BUILD_SMEM, st_b, bn, nullptr), "launch buildn");
                cu.check(cu.cuEventRecord(ev_b[nbk], st_b), "rec bn");
            }
        }
        cu.check(cu.cuCtxSynchronize(), "s_end");
        drain_cands(cand_ovf);
        cu.check(cu.cuCtxSynchronize(), "sync");
        u hits = 0;
        cu.check(cu.cuMemcpyDtoH(&hits, d_cnt, 4), "count");
        if (hits > NOUT || cand_ovf) {
            if (hi_job - lo_job == 1) {
                const Job& jb = (*j_ptr)[lo_job];
                run_direct(jb.first * 64u, jb.end * 64u, found);
                return;
            }
            u m = lo_job + (hi_job - lo_job) / 2;
            run_join_range(lo_job, m, found);
            run_join_range(m, hi_job, found);
            return;
        }
        if (hits) {
            vector<U> xs(hits);
            cu.check(cu.cuMemcpyDtoH(xs.data(), d_out, hits * 8ULL), "answers");
            found.insert(found.end(), xs.begin(), xs.end());
        }
    }

    double run_chunk(const vector<Base>& a, const vector<Job>& j, u B_in, u W_in, bool join, vector<U>& found) {
        if (a.size() > cap_bases) {
            if (d_bases) cu.cuMemFree(d_bases);
            cap_bases = max(a.size(), (size_t)2100000);
            d_bases = alloc(cap_bases * sizeof(Base));
        }
        cu.check(cu.cuMemcpyHtoD(d_bases, a.data(), a.size() * sizeof(Base)), "upload bases");
        if (join) {
            if (j.size() > cap_jobs) {
                if (d_jobs) cu.cuMemFree(d_jobs);
                cap_jobs = max(j.size(), (size_t)32768);
                d_jobs = alloc(cap_jobs * sizeof(Job));
            }
            cu.check(cu.cuMemcpyHtoD(d_jobs, j.data(), j.size() * sizeof(Job)), "upload jobs");
            j_ptr = &j;
        }
        B = B_in; width = W_in; njobs = (u)j.size(); nbases = (u)a.size();
        auto t0 = chrono::steady_clock::now();
        if (join) run_join_range(0, njobs, found);
        else run_direct(0, nbases * 64u, found);
        auto t1 = chrono::steady_clock::now();
        return chrono::duration<double, milli>(t1 - t0).count();
    }
};

static bool parse_u64_token(const string& s, U& out) {
    if (s.empty()) return false;
    int base = 10;
    const char* p = s.c_str();
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16;
        p += 2;
        if (*p == '\0') return false;
        for (const char* q = p; *q; q++) if (!isxdigit((unsigned char)*q)) return false;
    } else {
        for (char ch : s) if (!(ch >= '0' && ch <= '9')) return false;
    }
    char* endp = nullptr;
    errno = 0;
    unsigned long long v = strtoull(p, &endp, base);
    if (errno == ERANGE || endp == p || *endp != '\0') return false;
    out = (U)v;
    return true;
}

static bool parse_u32_arg(const char* arg, u& out, u lo, u hi) {
    U v = 0;
    if (!arg || !parse_u64_token(arg, v) || v < lo || v > hi) return false;
    out = (u)v;
    return true;
}

static bool load_instance(const char* path, Projection& P, U orig_rows[128], U& orig_target) {
    ifstream in(path);
    if (!in) return false;
    vector<U> vals;
    vals.reserve(129);
    string line;
    auto is_delim = [](char c) { return isspace((unsigned char)c) || c == ',' || c == ';'; };
    while (getline(in, line)) {
        size_t pos = line.find('#');
        if (pos != string::npos) line.resize(pos);
        pos = line.find("//");
        if (pos != string::npos) line.resize(pos);
        size_t i = 0;
        while (i < line.size()) {
            while (i < line.size() && is_delim(line[i])) i++;
            size_t j = i;
            while (j < line.size() && !is_delim(line[j])) j++;
            if (j > i) {
                U v = 0;
                if (!parse_u64_token(line.substr(i, j - i), v)) return false;
                if (vals.size() == 129) return false;
                vals.push_back(v);
            }
            i = j;
        }
    }
    if (vals.size() != 129) return false;
    orig_target = P.target = vals[0];
    for (int i = 0; i < 128; i++) {
        orig_rows[i] = vals[1 + i];
        P.col[i ^ 63] = vals[1 + i];
    }
    for (int i = 127; i >= 0; i--) if ((i & 63) >= 31) P.col[i] ^= P.col[i - 31];
    return true;
}

static void emit_solutions(vector<U>& found_x, const U orig_rows[128], U orig_target) {
    vector<U> seeds;
    seeds.reserve(found_x.size());
    for (U x : found_x) {
        U s = x ^ S_MASK;
        if (!verify_seed_cpu(s, orig_rows, orig_target)) {
            fprintf(stderr, "FATAL: GPU returned invalid seed 0x%016llx\n", (unsigned long long)s);
            exit(3);
        }
        seeds.push_back(s);
    }
    sort(seeds.begin(), seeds.end());
    seeds.erase(unique(seeds.begin(), seeds.end()), seeds.end());
    for (U s : seeds) printf("0x%016llx\n", (unsigned long long)s);
}

int main(int argc, char** argv) {
    string mode = argc >= 2 ? argv[1] : "";
    if (mode == "--info") {
        printf("NUM_CHUNKS=%u\n", NUM_CHUNKS);
        return 0;
    }
    if (mode == "--locate") {
        ios::sync_with_stdio(false);
        cin.tie(nullptr);
        string tok;
        U s = 0;
        while (cin >> tok) {
            if (!parse_u64_token(tok, s)) return 2;
            printf("%u\n", owner_seed(s));
        }
        return 0;
    }
    if (mode == "--solve" && (argc == 4 || argc == 5)) {
        auto t_start = chrono::steady_clock::now();
        Projection P;
        U orig_rows[128], orig_target = 0;
        u chunk = 0, slots_ov = 0;
        if (!parse_u32_arg(argv[3], chunk, 0u, NUM_CHUNKS - 1u)) {
            fprintf(stderr, "Error: invalid chunk_id '%s' (expected 0..%u)\n", argv[3], NUM_CHUNKS - 1u);
            return 2;
        }
        if (argc == 5 && !parse_u32_arg(argv[4], slots_ov, 1u, MAX_WAVE)) {
            fprintf(stderr, "Error: invalid slots '%s' (expected 1..%u)\n", argv[4], MAX_WAVE);
            return 2;
        }
        if (!load_instance(argv[2], P, orig_rows, orig_target)) {
            fprintf(stderr, "Error: failed to parse 129 uint64 values from '%s'\n", argv[2]);
            return 2;
        }
        Lookups tab{};
        if (!P.setup(tab)) return 0;
        vector<Base> bases;
        vector<Job> jobs;
        u width = 0;
        u B = P.schedule(chunk, bases, jobs, width);
        auto t_sched = chrono::steady_clock::now();
        bool join = P.use_join();
        Runner runner{};
        runner.init_gpu(tab, join, slots_ov);
        auto t_init = chrono::steady_clock::now();
        vector<U> found;
        double gpu_ms = runner.run_chunk(bases, jobs, B, width, join, found);
        emit_solutions(found, orig_rows, orig_target);
        fprintf(stderr, "cpu_sched=%.1fms %s: jobs=%u B=%u W=%u slots=%u setup=%.1fms gpu=%.1fms\n",
                chrono::duration<double, milli>(t_sched - t_start).count(),
                join ? "join" : "direct", (u)jobs.size(), B, width, runner.wave_slots,
                chrono::duration<double, milli>(t_init - t_sched).count(), gpu_ms);
        return 0;
    }
    if ((mode == "--solve-range" || mode == "--bench") && (argc == 5 || argc == 6)) {
        // --solve-range <file> <c_start> <c_end> [slots]  (disjoint range [c_start, c_end), overlapped CPU sched!)
        // --bench <file> <stride_step> <count> [slots]    (samples count evenly-spaced chunks across B in [0..255])
        Projection P;
        U orig_rows[128], orig_target = 0;
        u a0 = 0, a1 = 0, slots_ov = 0;
        if (mode == "--solve-range") {
            if (!parse_u32_arg(argv[3], a0, 0u, NUM_CHUNKS) ||
                !parse_u32_arg(argv[4], a1, a0, NUM_CHUNKS)) {
                fprintf(stderr, "Error: invalid range [%s, %s) (expected 0 <= start <= end <= %u)\n",
                        argv[3], argv[4], NUM_CHUNKS);
                return 2;
            }
        } else {
            if (!parse_u32_arg(argv[3], a0, 1u, 0xFFFFFFFFu) ||
                !parse_u32_arg(argv[4], a1, 1u, NUM_CHUNKS)) {
                fprintf(stderr, "Error: invalid bench args stride='%s' count='%s'\n", argv[3], argv[4]);
                return 2;
            }
        }
        if (argc == 6 && !parse_u32_arg(argv[5], slots_ov, 1u, MAX_WAVE)) {
            fprintf(stderr, "Error: invalid slots '%s' (expected 1..%u)\n", argv[5], MAX_WAVE);
            return 2;
        }
        if (!load_instance(argv[2], P, orig_rows, orig_target)) {
            fprintf(stderr, "Error: failed to parse 129 uint64 values from '%s'\n", argv[2]);
            return 2;
        }
        vector<u> cids;
        if (mode == "--solve-range") {
            for (u c = a0; c < a1; c++) cids.push_back(c);
        } else {
            for (u i = 0; i < a1; i++) cids.push_back((u)(((uint64_t)i * a0) % NUM_CHUNKS));
        }
        if (cids.empty()) return 0;
        Lookups tab{};
        if (!P.setup(tab)) return 0;
        bool join = P.use_join();
        Runner runner{};
        runner.init_gpu(tab, join, slots_ov);

        struct Prep { vector<Base> bases; vector<Job> jobs; u B = 0, width = 0; };
        Prep cur, nxt;
        cur.B = P.schedule(cids[0], cur.bases, cur.jobs, cur.width);

        auto t_wall0 = chrono::steady_clock::now();
        double sum_gpu = 0.0;
        vector<U> all_found;
        for (size_t idx = 0; idx < cids.size(); idx++) {
            thread prep_thr;
            if (idx + 1 < cids.size()) {
                prep_thr = thread([&]() {
                    nxt.B = P.schedule(cids[idx + 1], nxt.bases, nxt.jobs, nxt.width);
                });
            }
            double gms = runner.run_chunk(cur.bases, cur.jobs, cur.B, cur.width, join, all_found);
            sum_gpu += gms;
            if (prep_thr.joinable()) prep_thr.join();
            swap(cur, nxt);
        }
        auto t_wall1 = chrono::steady_clock::now();
        double wall_s = chrono::duration<double>(t_wall1 - t_wall0).count();
        emit_solutions(all_found, orig_rows, orig_target);
        double seeds = (double)cids.size() * (double)(1ULL << 42);
        double gsps_wall = (seeds / wall_s) / 1e9;
        double gsps_gpu  = (seeds / (sum_gpu / 1000.0)) / 1e9;
        fprintf(stderr, "RANGE(%zu chunks = %.2fT seeds, slots=%u): wall=%.3fs (%.1f GSPS) gpu=%.3fs (%.1f GSPS) sols=%zu\n",
                cids.size(), seeds / 1e12, runner.wave_slots, wall_s, gsps_wall, sum_gpu / 1000.0, gsps_gpu, all_found.size());
        return 0;
    }
    fprintf(stderr,
            "Usage:\n"
            "  %s --info\n"
            "  %s --locate                              (reads 64-bit seeds on stdin, prints chunk IDs)\n"
            "  %s --solve <file> <chunk_id> [slots]     (0 <= chunk_id < %u)\n"
            "  %s --solve-range <file> <start> <end> [slots]\n"
            "  %s --bench <file> <stride> <count> [slots]\n",
            argv[0], argv[0], argv[0], NUM_CHUNKS, argv[0], argv[0]);
    return 2;
}
