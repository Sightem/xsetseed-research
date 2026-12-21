# Fast Exact `xSetSeed` Reversal (Minecraft@Home Bounty Problem 2)

An exact, 100% deterministic GPU solver for reversing `xSetSeed(s)` from 64 GF(2) linear constraints over its 128 output bits, achieving **~14.9×** sustained speedup over the Weyl-order CUDA brute-force baseline on an RTX 4090 (**projected score ≈ `60.10`** — reducing a full $2^{64}$ search on the notional 16× RTX 4090 grid from **~38.3 days** down to **~2.57 days**).

- **100% Exact & Complete**: partitions all $2^{64}$ seeds into disjoint subsets with zero skipped cases; deterministically handles 0, 1, or multiple solutions, rank-deficient matrices, and inconsistent ($0 = 1$) systems.
- **Trivially Parallelizable**: splits the entire $2^{64}$ space into **65,536 completely independent work units** (`ab` IDs `0..65535`, $2^{48}$ seeds each). Merging results across nodes is just concatenating output lists.
- **Self-Contained & MIT Licensed**: ~1,700 lines of C++/CUDA with inline PTX, zero external data files, `< 100 KB` source, `<= 22.4 GB` VRAM (configurable via `--vram-gb`), `< 1 GB` host RAM.

---

## 1. Performance Summary & Score Estimate

Benchmarked end-to-end on a single **RTX 4090 (24 GB)** running **4 complete `ab` work units** ($4 \times 2^{48} = 1{,}125.90\text{ trillion}$ seeds, including all 9 carry-map rectangles and full exact candidate verification), followed immediately by a sustained Weyl-order brute-force baseline run at the exact same thermal steady-state (`77–78 °C`, `2235–2265 MHz`). Full verbatim output and `nvidia-smi dmon` telemetry are saved in [benchmarks/rtx4090_v24b_bench.log](benchmarks/rtx4090_v24b_bench.log).

| Metric | Weyl CUDA Baseline (`78 °C`) | This Solver (`V24b`, `78 °C`) | Improvement |
|---|---:|---:|---:|
| End-to-end throughput (normalized to global mean `381.22` classes) | `348.56 GSPS` | **`5,187 GSPS`** (`5,461 GSPS` raw on 4-`ab` sample) | **14.88×** (`-3.895` bits) |
| Full 4-`ab` run (`1,125.90T` seeds, `match=1`, `ovf=0`) | `3,230 s` (equiv.) | **`206.18 s`** (`6.3%` bucket, `93.6%` scatter+probe, `0.1%` verify) | **15.67×** raw |
| Projected 16× RTX 4090 grid time for full $2^{64}$ | `38.3 days` | **`2.57 days`** | — |
| **Projected Official Score** $\;64 + \log_2(T_{\text{ours}} / T_{\text{base}})$ | `64.000` | **`60.104`** (`60.211` conservative vs cooler `71 °C` `375.20 GSPS` baseline) | **`-3.90` points** |

**Where the 14.88× comes from:**
- **10.744× ($\approx 3.43$ bits) from pure mathematics/algorithms**: `L30`-inverse blocking + Right-side carry collapse (`4096` seeds $\to$ exact global mean `381.22` classes) + 18-bit bipartite Meet-in-the-Middle + the Left-Phase Collapse Theorem (`64 -> 22` phases).
- **1.39× ($\approx 0.47$ bits) from GPU/PTX architecture**: our probe kernel evaluates `482.8 Gprobes/s` end-to-end (`515.6 Gprobes/s` in overlapped scatter+probe) — faster *per class* than the Weyl baseline evaluates *per seed* (`348.56 GSPS`), so we keep more than 100% of the theoretical $10.744\times$ algorithmic speedup in wall-clock time.

---

## 2. Build, Verify & Run

### Requirements
- Linux with an NVIDIA GPU (tested on RTX 4090 and RTX 4070 Ti SUPER; `ARCH=sm_89` by default, override for other architectures, e.g. `ARCH=sm_86` or `ARCH=sm_120`).
- `g++` (C++17) and either `nvcc` (recommended — tested with CUDA 13.2) or `clang++` (fallback; compiles CUDA straight to PTX with no CUDA SDK headers required).
- NVIDIA Driver (`libcuda.so.1` loaded dynamically via `dlopen`).

### Build
```bash
make                  # auto-detects nvcc (preferred) or clang++, builds xsetseed_kernel.ptx & xsetseed_solve
make ARCH=sm_89       # explicit architecture override
```

### Run the Built-in Exhaustive Self-Test Suite
Verifies all 9 carry-map rectangles (including all 5 thin boundary strips), 4-`ab` pooled warp-compacted bucketing across all 4 slots, rank-deficient matrices (rank 56 and rank 20 multi-solution vs CPU brute force), zero-solution instances, and inconsistent (`0 == 1`) systems:
```bash
make test VRAM_GB=18.0    # use 21.0 on a headless 24 GB RTX 4090, 18.0 on a desktop-attached 4090, 10.0 on 16 GB cards
```

### Solve an Instance File
The input file contains 129 64-bit unsigned integers (decimal or `0x`-prefixed hex; whitespace-separated, optional trailing commas/semicolons): the 64-bit `target` first, followed by the 128 64-bit rows of the constraint matrix (row 0 = MSB of `lo`, row 64 = MSB of `hi`).
```bash
# Search the entire 2^64 space (all 65,536 ab work units) on one GPU:
./xsetseed_solve --file matrix.txt --vram-gb 21.0

# Parallelize across 16 BOINC nodes (each node gets 4,096 disjoint ab units = 2^60 seeds):
# Node k (k = 0..15):
./xsetseed_solve --file matrix.txt --ab-start $((k*4096)) --ab-end $(((k+1)*4096)) --vram-gb 21.0
```
**CLI flags:**
- `--file <path>`: constraint file to solve.
- `--ab-start A --ab-end B`: search disjoint work-unit range $[A, B) \subseteq [0, 65536)$ (each unit covers exactly $2^{48}$ seeds). Merging results across nodes requires no post-processing — simply collect the printed seeds.
- `--vram-gb G`: size of the coarse bucketing buffer in GB (default `21.0`, total VRAM $\approx G + 1.4\text{ GB}$). Use `21.0` on a headless 24 GB RTX 4090 or `18.0` if a display server shares VRAM.
- `--device D`: CUDA GPU index (default `0`).
- `--ptx <path>`: path to `xsetseed_kernel.ptx` (default `./xsetseed_kernel.ptx`).
- `--selftest`: run all 7 correctness self-tests.
- `--bench [N]`: run an end-to-end benchmark over `N` complete `ab` units (default `4` = $1.126 \times 10^{15}$ seeds) with a planted 64-bit solution.

---

## 3. How the Algorithm Works — From the Ground Up

Everything in this solver is built from **five simple observations**, stacked one on top of the other. If you follow each step in order, the entire algorithm clicks into place with zero magic.

### Notation: The Two Branches of `xSetSeed`

Given a 64-bit seed $s$, `xSetSeed(s)` sets $x = s \oplus \alpha$ and $X = x + \beta \pmod{2^{64}}$ (where $\alpha = \texttt{kSilver}$, $\beta = \texttt{kGolden}$), then runs `splitMix64` on both:

```
Left  branch:   x  ──L30──▶  a  ──×M1──▶  b  ──L27──▶  c  ──×M2──▶  d  ──L31──▶  lo
Right branch:   X  ──L30──▶  A  ──×M1──▶  B  ──L27──▶  C  ──×M2──▶  D  ──L31──▶  hi
```

Here:
- $L_r(z) = z \oplus (z \gg r)$ is an xor-right-shift (**linear over GF(2)** — pure XORs of bits).
- $\times M_1$ and $\times M_2$ are odd 64-bit modular multiplications (**invertible modulo $2^k$ for every $k \le 64$**).
- All bit indices below are **LSB-first**: bit $0$ is the least significant bit, bit $63$ is the most significant bit.

---

### Step 1: Peel Off the Final `L31` Layer for Free

The final step on both branches is $\text{lo} = d \oplus (d \gg 31)$ and $\text{hi} = D \oplus (D \gg 31)$. Because this is purely linear over $\text{GF}(2)$, we don't need to wait until the end to apply it: if a matrix row XORs bit $i$ of $\text{lo}$, that's identical to XORing bit $i$ of $d$ **and** (when $i + 31 < 64$) bit $i + 31$ of $d$.

In one line of startup code (`row ^= row << 31`), we push the entire $64 \times 128$ constraint matrix backward through `L31`. From this point on, our problem is strictly on $(d, D)$:

$$\text{target} = M' \cdot (d, D) \pmod{2}.$$

We also run full Gaussian elimination (RREF) once here: if the system contains a contradiction ($0 = 1$), we immediately report 0 solutions and exit.

---

### Step 2: Don't Test 1 Seed at a Time — Group 4,096 Seeds That Barely Move the Left Branch

In ordinary brute force, changing $x \to x + 1$ scrambles every bit after `L30`, $\times M_1$, `L27`, and $\times M_2$.

Instead, ask: **which changes $\Delta(j)$ to $x$ leave the bottom 52 bits of $a = L_{30}(x)$ completely frozen?**

Because $L_{30}$ is linear and invertible, we can just apply $L_{30}^{-1}$ to a 12-bit value $j \in \{0, \dots, 4095\}$ placed in the top 12 bits (`bits 52..63`):

$$\Delta(j) = L_{30}^{-1}(j \ll 52) = (j \ll 52) \oplus (j \ll 22) \oplus (j \gg 8).$$

Verify it in one glance:
$$\Delta(j) \oplus (\Delta(j) \gg 30) = \bigl[(j \ll 52) \oplus (j \ll 22) \oplus (j \gg 8)\bigr] \oplus \bigl[(j \ll 22) \oplus (j \gg 8)\bigr] = j \ll 52.$$
The middle and low copies cancel identically!

So we partition the entire 64-bit input space $x \in [0, 2^{64})$ into $2^{52}$ disjoint **blocks** of $4{,}096$ seeds each:

$$x(j) = x_0 \oplus \Delta(j), \qquad j \in \{0, \dots, 4095\},$$

where $x_0$ has its top 12 bits equal to $0$ (so each 64-bit $x$ appears in **exactly one** pair $(x_0, j)$).

Now watch what happens as $j$ runs across all 4,096 seeds in a single block on the **Left branch**:

1. **$a(j) = a_0 \oplus (j \ll 52)$**: Only the top 12 bits of $a$ change! The bottom 52 bits are frozen.
2. **$b(j) = a(j) \cdot M_1 \pmod{2^{64}}$**: Multiplying by $M_1$ can only carry *upward*. Since bits $0..51$ of $a(j)$ never change, **all 52 bottom bits of $b(j)$ are 100% constant across all 4,096 seeds!** Only the top 12 bits change:
   $$h(j) = \bigl(\text{high} + j \cdot M_1\bigr) \bmod 4096,$$
   where $\text{high} = b_0 \gg 52$. Since $M_1$ is odd, as $j$ sweeps $0..4095$, $h(j)$ visits every 12-bit value **once**.
3. **$c(j) = b(j) \oplus (b(j) \gg 27)$**: Shifting $b$ right by 27 drops the moving top 12 bits (`52..63`) onto bits `25..36`:
   - Bits `0..24` (25 bits): **100% constant!**
   - Bits `25..36` (12 bits): $l(j) = \text{mid} \oplus h(j)$, where $\text{mid} = (b_0 \gg 25) \bmod 4096$. (Also visits every 12-bit value **once**!)
   - Bits `37..51` (15 bits): **100% constant!**
   - Bits `52..63` (12 bits): $h(j)$.
   
   Notice how easy it is to recover $j$ back from $l$:
   $$j = \bigl((\text{mid} \oplus l) - \text{high}\bigr) \cdot M_1^{-1} \bmod 4096.$$
4. **$d(j) = c(j) \cdot M_2 \pmod{2^{64}}$**: Write $c(j) = c_{\text{const}} + (l \ll 25) + (h \ll 52)$ (an exact sum because those bit slices don't overlap) and multiply by $M_2$:
   - **Bits `0..24` of $d(j)$**: **100% constant** across all 4,096 seeds!
   - **Bits `25..55` of $d(j)$ (31 bits!)**: Since $h \ll 52$ enters at bit $52 = 25 + 27$, only the bottom 4 bits $h \bmod 16$ affect bits `25..55` of $d(j)$. Factoring out the odd constant $M_2$:
     $$d_{[25..55]}(j) = \Bigl(\bigl(u_0 + l + ((h \bmod 16) \ll 27)\bigr) \cdot M_2\Bigr) \bmod 2^{31},$$
     where $u_0 \in [0, 2^{31})$ is a single 31-bit number depending only on the block $x_0$!

**Takeaway from Step 2:** Across all 4,096 seeds in a block, the Left branch controls **56 exact bits** ($d_{[0..55]}$) using one simple 31-bit recurrence driven by $l \in [0, 4095]$.

---

### Step 3: Why the Right Branch Collapses 4,096 Seeds into 381.22 Classes (The 10.744× Win!)

Now look at what $\Delta(j)$ looks like across the 64 bits of $x_0$:

```
Bit position:   [63..52]   [51..34]    [33..22]    [21..4]    [3..0]
                 12 bits    18 bits     12 bits    18 bits    4 bits
─────────────────────────────────────────────────────────────────────
x0 layout:          0          t         b_fix        s        a_fix
delta(j):           j          0           j          0        j>>8
```

**Stare at that diagram — this is the heart of the algorithm.**

$\Delta(j)$ only touches three small islands: `a_fix` (4 bits), `b_fix` (12 bits), and the top 12 bits (`j`). Sitting between them are **two huge 18-bit firewalls** (`s` and `t`) where $\Delta(j)$ is **all zeros**!

Now trace what happens when we add $\beta = \texttt{kGolden}$ to compute the Right branch input $X(j) = x(j) + \beta$:

1. **The two 18-bit firewalls trap carries.**
   Let $G_s = (\beta \gg 4) \bmod 2^{18} = 42{,}945$ and $G_t = (\beta \gg 34) \bmod 2^{18} = 122{,}478$, with split points $s_{\text{split}} = (2^{18} - 1) - G_s = 219{,}198$ and $t_{\text{split}} = (2^{18} - 1) - G_t = 139{,}665$.
   - If $s < s_{\text{split}}$, then $s + G_s + c_4 < 2^{18}$ **no matter whether $c_4$ is 0 or 1** — the carry *out* of bit 21 into bit 22 is **always 0**!
   - If $s > s_{\text{split}}$, the carry out of bit 21 is **always 1**!
   - Only at the single boundary value $s = s_{\text{split}}$ does $c_4$ pass straight through.
   
   The exact same rule holds for $t$ vs $t_{\text{split}}$. Splitting $s \in \{<, =, >\} s_{\text{split}}$ and $t \in \{<, =, >\} t_{\text{split}}$ partitions all $2^{36}$ $(s, t)$ pairs into **9 exact carry-map rectangles**:
   - **4 large interiors** covering 99.999% of all seeds: `Rect 0` (`30.61B` blocks, `44.55%`), `Rect 2` (`26.85B`, `39.07%`), `Rect 6` (`6.00B`, `8.73%`), `Rect 8` (`5.26B`, `7.65%`).
   - **5 thin boundary strips** (`Rect 1, 3, 4, 5, 7`) covering the remaining `0.0008%` for 100% completeness.

2. **Inside any `(a_fix, b_fix, rectangle)`, `j` mostly cancels itself out in $A = X \oplus (X \gg 30)$!**
   Because carries across $s$ and $t$ are fixed inside a rectangle, the 16 island bits of $A(j)$ (bits `0..3` and `22..33`) and the 2-bit incoming carry $(c_4, c_{34})$ into the firewalls depend **ONLY on $(a_{\text{fix}}, b_{\text{fix}}, \text{rect}, j)$ — NOT on $s$ or $t$ at all!**

   Even better: look at bits `22..33` of $A(j) = X(j) \oplus (X(j) \gg 30)$. They XOR bits `22..33` of $X(j)$ against bits `52..63` of $X(j)$. **Both positions were XORed with the exact same 12-bit $j$!** Whenever the additions by $\beta$ at bit 22 and bit 52 don't produce differing carries, **$j \oplus j = 0$ cancels out completely!**

   As a result, across all 4,096 values of $j$, the Right-branch tuple $(\text{carry} \in \{0..3\},\; c_{52} \in \{0,1\},\; A_{\text{islands}})$ doesn't take 4,096 distinct values — it collapses to an exact global average of **only `381.22` distinct classes**!
   $$\frac{4096}{381.22} = \mathbf{10.744\times\text{ fewer Right-branch evaluations!}}$$

3. **Each Right class evaluates `B = A * M1` with one single 64-bit add!**
   Since the firewall bits `4..21` and `34..51` of $A(j)$ don't overlap the 16 island bits:
   $$A(j) = \text{gap}(s, t, \text{carry}) + z(\text{class}) + (\text{unknown top 12 bits} \ll 52),$$
   so multiplying by $M_1$:
   $$B(j) = \underbrace{\text{gap}(s, t, \text{carry}) \cdot M_1}_{\text{computed once per carry }(\le 4)} + \underbrace{z(\text{class}) \cdot M_1}_{\text{precomputed in GPU constant memory!}} + (\text{unknown} \ll 52).$$
   Then $C = B \oplus (B \gg 27)$ and $D = C \cdot M_2$ give us **25 exact bottom bits** $D_{[0..24]}$ for each class — plus **1 bonus linear bit $D_{25}$**! Why? Because bit 52 of $B$ (the only top bit shifted down to bit 25 of $C$) is just a constant plus $c_{52} \oplus (\text{LSB of } j)$, and the LSB of $j$ is linear in the Left variable $v$ (`(u0 ^ mid ^ high ^ v) & 1`). Moving that 1-bit parity term cleanly onto the Left/Right tags gives us **26 known bits on the Right ($D_{[0..25]}$)**!

---

### Step 4: Meet-in-the-Middle (Matching All 4,096 `j`s in One Bit Lookup)

Count how many output bits we know on each side of a block:
- **Left branch**: $d_{[0..55]}$ = **56 known bits** (8 unknown top bits).
- **Right branch**: $D_{[0..25]}$ = **26 known bits** (38 unknown top bits).
- Total unknown bits = $8 + 38 = 46$.

We have **64 linear equations** on $(d, D)$. Performing Gaussian elimination once on the CPU to zero out those 46 unknown columns leaves:
$$64 - 46 = \mathbf{18\text{ exact linear equations}}$$
touching **ONLY** the known bits $(d_{[0..55]}, D_{[0..25]})$!

Every linear equation splits cleanly into a Left XOR term and a Right XOR term. Packing all 18 equations into an 18-bit integer gives our **exact Meet-in-the-Middle filter**:

$$\text{Tag}_{\text{left}}(l) \;=\; \text{Tag}_{\text{right}}(\text{class}) \oplus \text{Tag}_{\text{base}}(x_0) \qquad (\text{18-bit equality}).$$

Instead of checking all 4,096 seeds $j$ individually:
1. Build an **18-bit bitset** ($2^{18}\text{ bits} = \mathbf{32\text{ KB}}$, fits cleanly in GPU shared memory!) marking every $\text{Tag}_{\text{left}}(l)$ for $l \in [0, 4095]$.
2. Loop over the ~381 Right classes $e$: compute the 18-bit lookup tag and test **1 bit** in the 32 KB bitset!
3. Only $\approx 1.7\text{--}2.3\%$ of probes hit a 1-bit. On a hit, look up $l$ in a tiny hash table, recover $j = ((\text{mid} \oplus l) - \text{high}) \cdot M_1^{-1} \bmod 4096$, check whether $j$ actually belongs to class $e$ (`keys16[j] == e`), and if so emit the candidate seed $x_0 \oplus \Delta(j)$ for full exact 64-row verification!

---

### Step 5: The Left-Phase Collapse Theorem (Sharing One Left Table Across ~900 Blocks!)

There is one last hurdle: if we had to build a 4,096-entry Left bitset+hash table for *every* block $x_0$, building 4,096 Left entries would cost more than probing 381 Right classes!

**How do we amortize one Left table across ~900 different blocks $x_0$?**

Look again at the Left formula from Step 2:
$$d_{[25..55]}(l) = \Bigl(\bigl(u_0 + l + ((h(l) \bmod 16) \ll 27)\bigr) \cdot M_2\Bigr) \bmod 2^{31}, \qquad h(l) = \text{mid} \oplus l.$$

1. **Band sharing ($S_{\text{lo}}$)**: If ~900 blocks all have $u_0$ falling in the same narrow band $[v_{\text{base}},\, v_{\text{base}} + 511]$, then all of their windows $[u_0,\, u_0 + 4095]$ fit inside ONE shared table of length $4096 + 512 = 4608$ entries ($v = v_{\text{base}} + i$).
2. **The catch**: Even inside the same $v$-band, $h(l) \bmod 16 = ((v - u_0) \oplus \text{mid}) \bmod 16$ depends on $(u_0 \bmod 16,\, \text{mid} \bmod 16)$ — naively **256** (or 64) incompatible patterns! Splitting 900 blocks 64 ways would leave only ~14 blocks per table.
3. **The Left-Phase Collapse Theorem (`256 -> 22` exact phases!)**:
   Define the block constant
   $$\text{base}_h = \bigl((-u_0) \oplus \text{mid}\bigr) \bmod 16, \qquad u_{\text{adj}} = \bigl(u_0 + (\text{base}_h \ll 27)\bigr) \bmod 2^{31}.$$
   Now add and subtract $\text{base}_h \ll 27$ inside $d_{[25..55]}$:
   $$u_0 + l + \bigl((h \bmod 16) \ll 27\bigr) \;\equiv\; \underbrace{\bigl(u_0 + (\text{base}_h \ll 27)\bigr)}_{u_{\text{adj}}} + l + \Bigl(\underbrace{\bigl((h - \text{base}_h) \bmod 16\bigr)}_{h_{\text{lo}}(v)} \ll 27\Bigr) \pmod{2^{31}}.$$
   Because shifting left by 27 modulo $2^{31}$ keeps only the bottom 4 bits, wrapping $(h - \text{base}_h) \bmod 16$ is **100% exact modulo $2^{31}$**! And because $\text{base}_h \ll 27 \equiv 0 \pmod{16}$, setting $v = u_{\text{adj}} + l$ leaves $v \bmod 16 \equiv u_0 + l \pmod{16}$ completely untouched.

   Now check how many distinct sequences $v \mapsto h_{\text{lo}}(v) = ((((v - u_0) \bmod 16) \oplus (\text{mid} \bmod 16)) - \text{base}_h) \bmod 16$ exist across all $256$ pairs $(u_0 \bmod 16,\, \text{mid} \bmod 16)$:
   - Flipping bit 3 of $\text{mid}$ adds/subtracts $8 \pmod{16}$ uniformly, which $\text{base}_h$ cancels completely (cuts $16 \to 8$ values of $\text{mid}$).
   - When $\text{mid} \bmod 8 \in \{0, 7\}$, $u_0$ cancels completely too — **all 32 pairs collapse into just 2 heavy phases** carrying **25% of all blocks!**
   - When $\text{mid} \bmod 8 \in \{1, 6\}$, only the parity $u_0 \bmod 2$ matters — **4 medium phases** carrying **25% of all blocks!**
   - When $\text{mid} \bmod 8 \in \{2, 3, 4, 5\}$, only $u_0 \bmod 4$ matters — **16 light phases** carrying **50% of all blocks!**

   **Total: $2 + 4 + 16 = \mathbf{22}$ canonical phases** (stored in the 98-byte `K4_PID / K4_U_REP / K4_M_REP / K4_B_REP` tables in `xsetseed_kernel.cu`). Every block is bucketed by its linear key `lin = (pid << phase_shift) | (u_adj >> v_hi_shift)`, placing **700–912 blocks into every single shared Left table**!

   And because a Left table depends **only** on `(pid, v_base)` and **NOT** on `(a_fix, b_fix)`, on the two smaller interior rectangles (`Rect 6` at `6.00B` blocks and `Rect 8` at `5.26B` blocks), we **pool 4 `ab` work units together** into the same Left build so they stay right in the ~700–900 blocks/table sweet spot too!

*(Note: We also exhaustively scanned all nearby $(P, N)$ subspaces of this `L30`-carry-collapse family — including $P \in [49..53]$, $N \in [7..13]$, and zero-wrap-around subspaces — and proved $(P = 52, N = 12)$ with $10.744\times$ collapse and 22 phases is the unique global optimum.)*

---

## 4. GPU & PTX Architecture (RTX 4090 Tuning)

The entire solver runs as a **4-stage GPU pipeline** using CUDA Driver API streams:

```
Stage 1 (Warp-Compacted 8B-CS Bucketer)
   │  3-inst a_lo prefilter skips 75-87.5% of u0 math; writes 8B coarse bins in 21 GB VRAM
   ▼
Stage 2 (L2-Resident SMEM Fine Scatter — Stream 0) ══╗  Double-buffered async overlap!
   │  1 CTA = 1 coarse bin -> 128 x M fine lists     ║
   ▼                                                 ║
Stage 3 (Interleaved 4-Probe PTX4 + Packed-H32 — Stream 1) ◀═╝
   │  48 KB SMEM (32 KB bitset + 12 KB rlut + 4 KB warp queues), 2 blk/SM @ 512 thr, 0 spills
   ▼
Stage 4 (Sharded Exact Verification + Lossless Overflow Fallback)
      Full forward xSetSeed + 64-row check on ~0.1% runtime; direct fallback if any bin overflows
```

Key micro-architectural optimizations targeting Ada Lovelace (`sm_89` / RTX 4090):

1. **Interleaved 4-Probe Hand-Crafted Inline PTX (`probe_b18_impl`)**:
   - Computes 4 Right classes per loop iteration (`4× ptx_d4` $\to$ `8× LDS` $\to$ `ptx_shfl4` $\to$ `4× ptx_xor4` $\to$ `4× bitset LDS` $\to$ `ptx_ballot4`), eliminating all `BRA.DIV` warp-sync barriers from the hot loop.
   - `ptx_d4` fuses `w = gap + off; c = w ^ (w >> 27); d4 = c * (M2_LO << 2)` into **5 SASS instructions** (1 `IMAD` instead of 2) and hoists `gap_lo/gap_hi` out of the inner loop.
   - `11 + 10 + SHFL5` Right-LUT decomposition (`8 KB + 4 KB` in SMEM + 5-bit warp shuffle in registers) with **pre-scattered tags** `pack_tag(t) = ((t & ~31) << 13) | (t & 31)` so bitset word addresses compute via a single shift (`pt >> 16`) with zero masking.
   - Right class offsets live in `__constant__` memory (`LDC.64` broadcast). Specialized `M=1` kernels compile to **60 registers, 0 spills**; pooled `M<=4` kernels compile to **64 registers, 0 spills** — sustaining **2 active blocks/SM × 512 threads** in `48.0 KB` dynamic SMEM.
2. **2-Item Packed L2 Hash Table (`h_head32[8192]`)**:
   - Built via 1-cycle shared-memory `atom.shared.exch`, then packed into `h_head32[b] = e0 | (e1 << 16)` in a `512`-slot L2 pool (`48 KB/slot`, `<= 12 MB` active across 128 SMs inside the RTX 4090's `72 MB` L2 cache). Eliminates the secondary `h_next` load on **54–57%** of all bitset hits.
3. **Warp-Compacted `mid_mask` + 8-Byte Streaming Bucketer (`bucket_coarse_k4_vs`)**:
   - Each VRAM slice only covers a small subset of the 22 phases, matching only 1–3 of the 8 possible values of `(a >> 25) & 7` (`K4_M_REP[pid]`).
   - Stepping only the 32-bit `a_lo` word and warp-compacting matches via `__ballot_sync` skips **75–87.5%** of all `u0` arithmetic (including a bit-exact `25×57`-bit strength-reduced `u0`), then writes a single 8-byte `st.global.cs.u64` entry (`6.3%` of total runtime).
4. **LPT-Sorted Pooled `ab`s + Shared-Memory Warp Work-Stealing**:
   - Pooled `Rect 6`/`8` batches sort their 4 `ab` units descending by class count (Longest-Processing-Time-First) and dynamically dispatch warp chunks via a 1-cycle shared-memory `atomicAdd` (`s_next_w`), eliminating warp idling from cross-`ab` class-count variance.
5. **Adaptive $(W, \text{JPP})$ Band Width ($S_{\text{lo}} \in \{8, 4, 2, 1\}$)**:
   - Automatically selects `S8`, `S4`, `S2`, or `S1` per phase group based on probes-per-partition $W$ and jobs-per-partition so both high-class and rare low-class `ab` units (e.g. `cls = 59`) run near peak efficiency.

---

## 5. Repository Layout

```
.
├── xsetseed_kernel.cu              # V24b CUDA + inline PTX kernels (0 warnings, 0 spills on nvcc & clang++)
├── xsetseed_solver.cpp             # Host solver, RREF filter builder, 9-rect partition, CLI, self-tests & benchmark
├── cuda_driver.hpp                 # Minimal zero-dependency CUDA Driver API wrapper (dlopen libcuda.so.1)
├── Makefile                        # One-command build / test / bench (nvcc preferred, clang++ fallback)
├── LICENSE                         # MIT License
├── README.md                       # This document
└── benchmarks/
    ├── rtx4090_v24b_bench.log      # Final RTX 4090 1.126Q-seed run + hot-matched baseline + dmon telemetry
    └── rtx4090_v24_bench.log       # Pre-LPT comparison log on the same RTX 4090
```
