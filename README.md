# Fast Exact `xSetSeed` Reversal (Minecraft@Home Bounty Problem 2)

An exact, 100% deterministic GPU solver for reversing `xSetSeed(s)` from 64 GF(2) linear constraints over its 128 output bits, achieving **~16.0–17.9×** sustained speedup over Weyl-order CUDA brute-force baselines on an RTX 4090 (**projected score ≈ `59.84–60.00`** — reducing a full $2^{64}$ search on the notional 16× RTX 4090 grid to **~2.27 days**) while using only **~0.60 GiB VRAM**.

- **100% Exact & Complete**: algebraically partitions all $2^{64}$ seeds into $2^{22}$ (`4,194,304`) disjoint chunks of $\approx 2^{42}$ seeds each with zero skipped cases; deterministically handles 0, 1, or multiple solutions, rank-deficient matrices, and inconsistent ($0 = 1$) systems.
- **Zero Global Bucketing & Tiny Footprint**: eliminates the ~20 GB VRAM bucketing pipeline from our earlier V24b solver (`22.4 GB → 0.60 GiB` VRAM), running comfortably on any 8+ GB NVIDIA GPU with `< 0.5 GB` host RAM and `< 70 KB` C++/CUDA solver source.
- **Trivially Parallelizable**: split the `4,194,304` independent chunk IDs across any number of BOINC nodes with `--solve-range <file> <start> <end>`. Merging results across nodes is simply concatenating output lines.
- **MIT Licensed & Dual-Compiler**: compiles with zero warnings and zero register spills (`64` regs/thread at `1024` threads/block) under both `nvcc` and `clang++` (`libcuda.so.1` loaded dynamically via `dlopen`).

---

## 1. Performance Summary & Score Estimate

Benchmarked end-to-end on a single **RTX 4090 (24 GB, 300 W power limit)** over an **unbiased 256-chunk sweep** (`--bench bench_planted.txt 16381 256`: $256 \times 2^{42} = 1{,}125.90\text{ trillion} = 1.126\text{ quadrillion}$ seeds, hitting every $B \in [0, 255]$ exactly once and recovering the live planted 64-bit solution `0xfc820f0e591b50e7`), followed immediately by a sustained hot-equilibrium Weyl baseline run at the same thermal state. Full verbatim output and `nvidia-smi dmon` telemetry are saved in [benchmarks/rtx4090_k14_bench.log](benchmarks/rtx4090_k14_bench.log) (with the earlier V24b benchmark preserved in [benchmarks/rtx4090_v24b_bench.log](benchmarks/rtx4090_v24b_bench.log)).

| Metric | Hot `PACK-16` Weyl Baseline | Prior V24b (`k=12`) | This Solver (`k=14, p=8`) | Improvement |
|---|---:|---:|---:|---:|
| Unbiased end-to-end wall throughput (`1,125.90T` seeds) | `367.14 GSPS` (`2268 MHz` steady) | `5,187 GSPS` (`2250 MHz`) | **`5,875.0 GSPS`** (`2122 MHz`) | **16.00×** raw vs `PACK-16` |
| GPU kernel throughput (`190.280 s` GPU / `191.643 s` wall) | `367.14 GSPS` | `5,539 GSPS` | **`5,917.1 GSPS`** | **16.12×** raw GPU |
| Clock-normalized throughput (equal SM MHz, 300 W cap removed) | `367.14 GSPS` (`2268 MHz`) | `5,187 GSPS` (`2250 MHz`) | **`~6,279 GSPS`** (at `2268 MHz`) | **17.10×** vs `PACK-16` |
| Comparison vs V24b hot baseline (`348.56 GSPS` @ `2250 MHz`) | `348.56 GSPS` | `5,187 GSPS` (`14.88×`) | **`5,875.0 GSPS`** (`~6,229` @ `2250`) | **16.86×** raw (**17.87×** norm.) |
| Peak explicit VRAM allocated | `< 0.1 GiB` | `22.4 GB` | **`~0.60 GiB`** (`611 MiB`) | **37×** less VRAM |
| Projected 16× RTX 4090 grid time for full $2^{64}$ | `36.4 days` | `2.57 days` | **`2.27 days`** (`2.12 days` norm.) | — |
| **Projected Score** $64 + \log_2(T_{\text{ours}} / T_{\text{base}})$ | `64.000` | `60.104` | **`60.000`** raw / **`59.841–59.904`** norm. | **`-4.00` to `-4.16` bits** |

*Compiler note*: `clang++` PTX achieved `5,875.0 GSPS` wall (`5,917.1 GSPS` GPU) and `nvcc 13.3` PTX achieved `5,865.3 GSPS` wall (`5,907.8 GSPS` GPU) — within `0.17%` of each other. Note that the rented Vast.ai 4090 enforced a `300 W` power limit that throttled our dense SM+L2 kernel to `2122.2 MHz` average while `PACK-16` settled at `2268 MHz` steady-state (`2303 MHz` including sample #1 ramp-up); on a stock `450 W` desktop RTX 4090, both run at full boost clocks (`~2520+ MHz`), reflecting the clock-normalized ratio (`~17.1–17.9×`, Score `~59.84–59.90`).

---

## 2. Build, Verify & Run

### Requirements
- Linux with an NVIDIA GPU (default `ARCH=sm_89` for RTX 4090 / 4070 Ti SUPER; override e.g. `ARCH=sm_86` or `ARCH=sm_120`).
- `g++` (C++17 + OpenMP) and either `nvcc` or `clang++` (compiles CUDA directly to PTX without CUDA SDK headers).
- NVIDIA Driver (`libcuda.so.1` loaded dynamically via `dlopen`).

### Build
```bash
make                  # builds xsetseed_kernel.ptx and xsetseed_solve
make ARCH=sm_89       # explicit GPU architecture override
```

### Run the Verification Suite
Tests `--locate` partition uniformity (50k quick / 200k full), exact boundary seeds (`s = 0`, `s = 2^64-1`, `x = 0`, `x + kGolden = 0`, `x = 2^64-1`), rare carry-boundary seeds (`fp == 2`, `fq == 2`), all reflection/band/`ell`/`o`-slice combinations, decimal and hex input formats, a full-rank 2-solution chunk, random zero-solution chunk, rank-deficient (`rank 56`) fallback, and inconsistent (`0 == 1`) systems:
```bash
make test             # quick verification (~25s on RTX 4090)
make test-full        # full 14-corner-case + 200k-seed verification (~45s on RTX 4090)
```

### Solve an Instance File
The input file contains 129 64-bit unsigned integers (decimal or `0x`-prefixed hex; whitespace-separated, optional commas/semicolons and `#`/`//` comments): the 64-bit `target` first, followed by the 128 64-bit rows of the constraint matrix (row 0 = MSB of `lo`, row 64 = MSB of `hi`).

```bash
# Inspect total independent work units (NUM_CHUNKS=4194304):
./xsetseed_solve --info

# Solve a single chunk (0 <= chunk_id < 4194304):
./xsetseed_solve --solve matrix.txt 0

# Solve a disjoint range [start, end) with overlapped CPU scheduling:
./xsetseed_solve --solve-range matrix.txt 0 262144

# Parallelize across 16 BOINC nodes (262,144 disjoint chunks = 2^60 seeds per node):
./xsetseed_solve --solve-range matrix.txt $((node*262144)) $(((node+1)*262144))

# Unbiased benchmark across N chunks with odd stride 16381 (256 hits every B in 0..255):
./xsetseed_solve --bench matrix.txt 16381 256

# Map 64-bit seeds on stdin to their owning chunk IDs:
printf "0x0000000000000000\n" | ./xsetseed_solve --locate
```

Optional environment variables: `CUDA_DEVICE=<id>` (GPU index, default `0`). Every recovered seed is also verified against the original unmodified `(target, matrix)` via `xSetSeed(s)` on CPU before printing `0x%016llx`.

---

## 3. How the Algorithm Works — From the Ground Up

Everything in this solver rests on **four clean ideas**, each building directly on the one before it. Once you see all four, the entire algorithm fits in your head with zero mystery.

### Notation: The Two Branches of `xSetSeed`

Given a 64-bit seed $s$, `xSetSeed(s)` sets $x = s \oplus \alpha$ and $X = x + \beta \pmod{2^{64}}$ (where $\alpha = \texttt{kSilver} = \texttt{0x6A09E667F3BCC909}$, $\beta = \texttt{kGolden} = \texttt{0x9E3779B97F4A7C15}$), then runs `splitMix64` on both:

```
Left  branch:   x  ──L30──▶  a  ──×M1──▶  b  ──L27──▶  c  ──×M2──▶  d  ──L31──▶  lo
Right branch:   X  ──L30──▶  A  ──×M1──▶  B  ──L27──▶  C  ──×M2──▶  D  ──L31──▶  hi
```

Here:
- $`L_r(z) = z \oplus (z \gg r)`$ is an xor-right-shift (**linear over GF(2)** and invertible: $`L_{30}^{-1}(a) = a \oplus (a \gg 30) \oplus (a \gg 60)`$).
- $\times M_1$ and $\times M_2$ are odd 64-bit multiplications (**invertible modulo $2^m$ for every $m \le 64$**, with inverses $I_1 = M_1^{-1}$ and $I_2 = M_2^{-1}$).
- All bit indices below are **LSB-first** (bit 0 = LSB, bit 63 = MSB).

---

### Idea 1: Peel Off the Final `L31` Layer for Free

The last step on both branches is $\text{lo} = d \oplus (d \gg 31)$ and $\text{hi} = D \oplus (D \gg 31)$. Because this is purely linear over $\text{GF}(2)$, we fold it directly into the 128 matrix columns once at startup:

```math
\text{col}_i \leftarrow \text{col}_i \oplus \text{col}_{i-31} \quad \text{for } i = 63, \dots, 31 \text{ (and similarly for } \text{hi}\text{)}.
```

From here on, the puzzle is purely a linear system on $(d, D)$:

```math
\text{target} = M' \cdot (d, D) \pmod{2}.
```

We also check consistency by Gaussian elimination right away: if the system contains $0 = 1$, we immediately return zero solutions.

---

### Idea 2: Group Seeds in $b$-Space ($k = 14$) for a `15.32×` Right-Branch Collapse

Instead of testing seeds $x$ one by one, group all $2^{64}$ seeds into blocks of **$2^{14} = 16{,}384$ seeds** by **fixing the bottom 50 bits of $b$** and letting the **top 14 bits $h = b_{[50..63]} \in [0, 16383]$** vary freely:

```math
b(h) = b_0 + (h \ll 50), \qquad b_0 < 2^{50}.
```

Why is this magical on the **Right branch** ($X = x + \beta$)? Follow $b(h)$ backward to $x(h)$:

1. **Multiply by $I_1 = M_1^{-1} \pmod{2^{64}}$**: modular multiplication never lets high bits leak downward! So the bottom 50 bits of $a = b \cdot I_1$ are **completely constant across all 16,384 values of $h$**! Only the top 14 bits $a_{[50..63]}$ vary (as a shifted copy of $h$).
2. **Invert $L_{30}$ to get $x(h) = a \oplus (a \gg 30) \oplus (a \gg 60)$**: watch where those 14 free bits $a_{[50..63]}$ land inside the 64-bit word $x$:

```
bit:  63       50 49        34 33  30 29        20 19         4 3   0
      [  free 14 ] [ FIXED 16 ] [fr 4] [  free 10 ] [ FIXED 16 ] [fr4]
       a[50..63]      Q (16b)   a[60..]  a[50..59]     P (16b)  a[60..]
```

Look at those two **16-bit fixed "firewalls"** (`P` at bits `4..19` and `Q` at bits `34..49`)! When we add $\beta = \texttt{kGolden}$ to form $X = x + \beta$:
- The **10-bit middle free slice** (`a[50..59]`, at bits `20..29` and `50..59`) and the **4-bit top free slice** (`a[60..63]`, at bits `0..3`, `30..33`, and `60..63`) **only talk to each other through 4 carry bits**!
- Even better, after applying $A = X \oplus (X \gg 30)$, **the top 14 bits of $X$ cancel out or stay above bit 50**, and the **entire 16,384-element block collapses onto a tiny Cartesian product** of:
  - a precomputed **10-bit Left-sub-slice** `values_l_M1` (depending only on `a[20..29]` and carries `(p, q, o)`), and
  - a precomputed **4-bit Right-sub-slice** `values_r` (at most `16` distinct values per slice `o ∈ {0, 1, 2, 3}`!).
- Multiplying by $M_1$ splits additively across those two non-overlapping pieces:

```math
B = A \cdot M_1 = \underbrace{B_0(\text{base}, \text{4-bit row})}_{\le 16\text{ rows}} + \underbrace{(\text{mid} \cdot M_1)}_{\text{precomputed 10-bit slice}} \pmod{2^{64}}.
```

Across the entire $2^{64}$ search space, summing the collapsed Cartesian products over `(p, q, o)` evaluates an exact average of **`1,069.3` Right-branch probes per 16,384-seed block** — an exact **`16384 / 1069.3 = 15.32×` work collapse** (up from `10.74×` at $k = 12$ in V24b!). Every probe recovers the exact bottom **23 bits** $D_{[0..22]}$ plus **1 linear parity bit** $D_{23}$ (`24` Right-branch bits known!).

---

### Idea 3: Zero-Bucketing Left-Side Partition & Exact Reflection Symmetry

Now look at the **Left branch** (`b -> c -> d`) for the same 16,384-seed block $b(h) = b_0 + (h \ll 50)$:

```math
c(h) = b(h) \oplus (b(h) \gg 27).
```

Check where $h = b_{[50..63]}$ lands inside $c(h)$:
- **Bits `0..22` of $c$** (`c_lo`): completely **independent of $h$**!
- **Bits `23..36` of $c$**: `b[23..36] ^ h`. Define $w = b_{[23..36]} \oplus h \in [0, 16383]$.
- **Bits `37..49` of $c$**: `b[37..49]` (fixed per base).
- **Bits `50..63` of $c$**: $h = w \oplus b_{[23..36]}$.

Now multiply $c(h)$ by $M_2$ to get $d(h) = M_2 \cdot c(h)$. Factor out $2^{23}$ from the upper bits:

```math
\frac{d(h) - (M_2 \cdot c_{\text{lo}} \bmod 2^{23})}{2^{23}}
\;\equiv\;
M_2 \cdot \Bigl(\underbrace{F_{23}(c_{\text{lo}}) + (b_{[37..49]} \ll 14)}_{T} \;+\; w \;+\; ((w \oplus b_{[23..36]}) \ll 27)\Bigr) \pmod{2^{41}},
```

where $F_{23}(c_{\text{lo}}) = \lfloor M_2 \cdot c_{\text{lo}} / 2^{23} \rfloor \cdot I_2$.

**Now watch three miracles stack together:**

1. **64× amortization via `i6 = b[31..36]`**: Fix only the bottom **8 bits** $B = b_{[23..30]}$ (`p = 8`), and let the next **6 bits** `i6 = b[31..36]` vary across 64 bases per `Base`. Changing `i6` only flips bits `35..40` of the parenthesized sum — which after $\times M_2$ only affects **`d[59..63]`** (5 unconstrained top bits we eliminate!) plus **1 linear bit `d[58]`** (`flip`)! That means **one single Left table serves 64× more bases** for free.
2. **Exact Reflection Symmetry (`reflect14`)**: Look at the negation $T \mapsto \text{REFLECT} - T$ (where $\text{REFLECT} = 1 - 2^{14} + 2^{27} - I_2$). Negating the sum flips $w \mapsto (2^{14} - 1) - w$ (bitwise complement!) and flips all 36 output bits `d[23..58]` by a constant mask `inv`! So every bucket and its mirror image share the **exact same Left table**, cutting Left table builds in half again.
3. **Shift-merging (`delta`) & Zero Global Bucketing**: If two bases have $T$-values differing only in a small low-bit window $\delta \in [0, 2^{14-z})$, we simply widen the Left table slightly from $2^{14} = 16{,}384$ to $W = 2^{14} + 2^{14-z}$ (`17,408`–`20,480` entries) and recover $w = w_{\text{table}} - \delta$!

This gives a **completely self-contained algebraic partition** of all $2^{64}$ seeds into **$2^{22} = 4{,}194{,}304$ independent chunks**:

```math
\text{chunk\_id}(s) = (\text{band} \ll 21) \mid (\text{mid}_{13} \ll 8) \mid B_8,
```

where $`B_8 = b_{[23..30]}`$, $`\text{band} = F_{23}(c_{\text{lo}}) \bmod 2`$, and $`\text{mid}_{13}`$ is bits `14..26` of the reflected $T$. A ~15 ms OpenMP CPU pass enumerates all $`c_{\text{lo}}`$ for a chunk directly into small jobs — **zero 20 GB VRAM bucketing**, and each GPU Left table is only **`2 MB`**!

---

### Idea 4: Two-Stage Meet-in-the-Middle (`19` Primary Forms in `64 KB` SMEM + `8` `tag8` Forms)

Count the unconstrained bits left on both branches:
- **Left branch (`d`)**: we know `d[0..58]` (`59` bits) — only **5** bits `d[59..63]` are unknown.
- **Right branch (`D`)**: during probing we know `D[0..22]` + linear parity `D[23]` (`24` bits) — **40** bits `D[24..63]` are unknown; once a candidate `w` is looked up in the Left table, we immediately recover `h = vb` (`b[50..63]`), which unlocks **8 more Right bits** `D[24..31]` (`32` bits known)!

Running Gaussian elimination over our 64 GF(2) equations produces **27 decoupled linear forms**:
1. **19 primary forms** (`forms[0..18]`): eliminate `d[59..63]` (5) + `D[24..63]` (40) $\implies 64 - 45 = \mathbf{19}$ exact linear equations of the form:

```math
f_{\text{Left}}(d_{[23..58]}) \;\oplus\; f_{\text{Right}}(D_{[0..23]}) \;=\; \text{bias}(\text{base}).
```

   Why is **19** magic on Ada `sm_89`? Because a full exact **$2^{19}$-bit (`524,288`-bit) bitset is literally `64.0 KB`** — fitting straight inside on-chip Shared Memory with **0% hash collisions**! Every Right probe checks 19 exact linear equations in **one single `LDS` instruction**, rejecting **~96.4%** of probes immediately (`~3.60%` average filter occupancy under `ZMODE = 1`)!
2. **8 secondary `tag8` forms** (`forms[19..26]`): on the ~3.6% filter hits, we fetch `item = heads[key]` from L2 (`15`-bit `w` + `8`-bit `tag8` + `1`-bit collision flag), immediately drop ~14.2% (single-entry hits where `w - delta > 16383`), and for the survivors compute `D[23..31]` to check all 8 `tag8` bits — leaving **`~35.0M` candidates per chunk** (`287.0B × 16,384 / 2^{27} ≈ 35.04M`), verified exactly against all 64 equations in `< 1 ms`!

**Why `k = 14, p = 8` is the unique optimum of this family:**
- `k = 12`: `~10.7×` collapse (`~410B` probes/chunk) — too many probes.
- `k = 13`: `~12.5×` collapse (`~352B` probes/chunk) — still 23% more probes.
- **`k = 14`**: **`15.32×` exact collapse** (`287.0B` probes/chunk) + **19 primary forms** (`64 KB` exact SMEM bitset, `~10.3B` filter hits/chunk) — **sweet spot**.
- `k = 15`: `~20.0×` collapse (`~220B` probes/chunk), but drops to 18 primary forms → `~13.6%` filter occupancy → **`~2.9×` more filter hits** (`~30B` vs `10.3B`), saturating L2.

---

## 4. GPU & Inline PTX Architecture (RTX 4090 / Ada `sm_89`)

To exceed the full `15.32×` algorithmic collapse in wall-clock time on the RTX 4090 (because each probe is cheaper than a full `splitMix64` call):

- **Exact `99.0 KB` Shared Memory Layout (`101,376 B`, `1024` threads/CTA, `64` regs, `0` spills)**:
  - `64.0 KB` `SH_FLT`: exact `524,288`-bit primary 19-form filter.
  - `16.0 KB` `SH_R0` + `16.0 KB` `SH_R1`: `12+12`-bit lookup tables mapping $D_{[0..23]}$ to all 27 packed forms in just **2 `LDS` instructions**.
  - `1.0 KB` `SH_R2` (`uint8_t[512]` in a `1024 B` slot): maps $D_{[23..31]}$ to `tag8`.
  - `2.0 KB` `SH_MB`: per-warp 4-base ring buffer holding `(b, delta, refl, b_mid14, P0, Q0)`.
- **Hand-Rolled `x8` Interleaved Inline PTX (`ptx_probe14_lr_x4_nom_raw`)**:
  - Uses 128-bit `ld.global.nc.v4.u32` loads from `values_l_M1`, pre-multiplied `M2_lo << 2` (`0x4cc447ac`), `lop3.b32` 3-input XORs, and a custom `pack27` bit layout (`bpos ^ 31` in bits `0..4`, `w19` in `5..12`, `cur_bs` in `13..14`, `f_addr` in `16..31`) so filter testing takes a single `shr 16` + `ld.shared.u32` + `shf.l.wrap.b32` + `shf.l.clamp.b32` — **125 SASS instructions per 8 probes** (`15.6` ops/probe, ~1% from Ada's theoretical INT32 ceiling!).
- **Deferred `values_l_M1` Queue (`d_q`)**:
  - Warp hits compact via `vote.sync.ballot` + `popc` + `bfind` into an L1-backed 16 KB/SM warp queue (`st.global.wb.v4.u32` / `ld.global.lu.v4.u32`), storing only the 32-bit index `l_idx` instead of live `m0..m7` registers — keeping zero register spills and skipping ~14.2% of `values_l_M1` reloads inside `flush_hits14` whenever `w - delta > 16383`.
- **Double-Buffered 2-Stream Overlap (`wave_slots = 6`, `ZMODE = 1`)**:
  - Tight adaptive table widths (`W = 17,408 / 18,432 / 20,480` for `ell <= 5 / 6 / 7`) cut filter hits by 16.7% on `ell = 7` (half of the search space).
  - Setting `wave_slots = 6` on the 128-SM RTX 4090 keeps the entire double-buffered `all_heads` table at **`24 MB`** (comfortably inside the 72 MB L2) while launching `pgrid = 126` probe CTAs (`21` CTAs/slot), leaving **2 free SMs** so `build_wave` overlaps completely behind `probe_wave` on a second CUDA stream.
  - Across multi-chunk ranges (`--solve-range` / `--bench`), a background CPU thread runs OpenMP `schedule()` for chunk `i + 1` in parallel with GPU execution of chunk `i`.

---

## 5. Completeness & Edge Cases

- **Exactness**: every `2^64` seed has a unique deterministic owner in `[0, 4194304)`. Inside each chunk, `schedule()` enumerates every `c_lo` matching `band`, computes the exact reflected `(high, T, delta)` bucket, and probes all `16,384` `h`-values per `(Base, i6)` with exact carry masks.
- **Rank-deficient / degenerate systems**: if the reduced matrix yields fewer than 27 forms or low Left/Right projection rank (`!use_join()`), the solver automatically switches to an exact GPU `direct` kernel testing all 16,384 `h` values per base with a 32-bit SMEM filter + full 64-bit check.
- **Overflow safety**: if an adversarial matrix produces more than `MAX_CANDS` (`64M`) candidates or `NOUT` (`262k`) solutions in a job range, `run_join_range()` recursively bisects the range (falling back to `run_direct()` on a single job), guaranteeing zero dropped solutions and zero crashes.

---

## License

MIT License — see [LICENSE](LICENSE).
