# Results

[← Gaussian Blur](../README.md) · [Design](design.md) · **Results** · [Benchmarking](benchmarking.md) · [Profiling](profiling.md)

**Which CUDA kernel should I use?** For the six [separable kernels measured on
16 December](#filter-size-at-4096-by-4096), ordinary fusion was fastest for every tested
K through 31 at 4096². Two-pass won at K = 63 in both precisions. The persistent
kernel eliminated repeated horizontal work, but still took more than twice as
long as two-pass at K = 63 in FP32.

[Filter size](#k-sweep-at-4096-by-4096) · [Image size](#size-sweep-k--15) · [Roofline](#roofline-including-the-cluster-kernels) ·
[Shared halo](#cluster-comparison) · [Persistent strip](#persistent-strip-comparison) ·
[2, 4 and 8 blocks](#persistent-cluster-size)

The main charts overlay the **16 December cluster results** on the **7 December
baseline**. For comparisons within a single session, use the lower panels with
the 16 December fused and two-pass controls. The
[cluster summary](../benchmarks/cluster_summary.json) records all three run
medians per case and the Nsight Compute counters used in the comparison.

## Baseline measurements

On 2026-12-07 the baseline ran on cuda.0, an RTX 5080 (84 SMs, 64 MiB L2), CUDA toolkit 13.4.92, PyTorch
2.14.1 (CUDA 13.0, cuDNN 9.24), Triton 3.8.0, driver 615.71.09. Clocks were unlocked and no other
compute processes were running. The sweep took 22 minutes and passed its correctness gate first: 1414
tests passed (100 JAX skips), and Compute Sanitizer memcheck, racecheck, synccheck and
initcheck reported 0 errors and 0 hazards over the CUDA and Triton tests.

Each timing is the **median of three run medians**, each from 100 CUDA-event samples after
25 warm-ups, with inputs reused and output allocation included. The separable backends'
factors are memoized per kernel tensor ([benchmarking](benchmarking.md)), so those timings
are the kernels alone; the per-call factorization is measured separately below. Run-median
spread: median 0.2%, max 12.2%, 6 of 424 over 5%. The synced baseline copy recorded no commit.
The baseline measurements are in
[measured_summary.json](../benchmarks/measured_summary.json) and
[precision_summary.json](../benchmarks/precision_summary.json).

**Ceilings (measured).** FFMA: **58.9 TFLOP/s** at a sustained 2842 MHz (conv1d's
fma_peak.py; 61.1 theoretical). Bandwidth: 07's `cuda_vec` copy on a 4096² matrix, **803
GB/s** (FP32) and 796 GB/s (FP16). The memory floor of a 4096² blur, image and output once
at that bandwidth, is 167 µs (FP32) and 84 µs (FP16).

**How to read the cluster lines.** The red diamonds show the independent cluster pair,
the fastest cluster kernel at every tested K and square image size in both
precisions. Purple crosses show the best persistent time for each point, chosen
from the 2-, 4- and 8-block medians. That line can change block count between
points. The lower panels show [all six CUDA configurations](#persistent-cluster-size)
individually. The K sweep uses log latency above and linear latency below.

![FP32 and FP16 latency by filter size for the baseline and the cluster experiments](../figures/k_sweep.svg)

## Answers

These observations refer to the 7 December baseline.

1. **With FP32 intermediates, fusion led the separable kernels through K = 31
   and two-pass won at K = 63.** The [FP16 intermediate](#precision-of-the-low-precision-intermediate)
   made two-pass faster than fusion at K = 31 in FP16 (258 vs 285 µs).
   Fused runs at **174–177 µs in FP32 for K = 3–15**, 96% of the copy ceiling (760–770 GB/s
   of its 8 B/px minimum traffic): it is on the memory floor, and the filter size is free
   there. At K = 31 it is still fastest (279 µs against 336 for two-pass). At K = 63 it loses,
   586 against 421 µs: its halo recompute adds 25% more FMAs (157 against 126 per pixel with
   its 128-row tile), and that tile's 49 KB of shared memory and 56 registers leave 33%
   theoretical occupancy against two-pass's 83%.
2. **With the fused kernel, separable beats every direct kernel from K = 5 in FP32 and from
   K = 3 in FP16.** In FP32 it ties `triton_direct` at K = 3 (174 against 172 µs), then wins
   by 1.1× at K = 5, 4.0× at K = 15 and 13× at K = 63 (19× with two-pass); in FP16 by 1.4×
   already at K = 3. The direct kernels can at best tie it at small K, where
   both are memory-bound; from K ≈ 9–15 the tile kernel's K² FMAs per pixel, at the 12–18
   TFLOP/s it sustains, outgrow its traffic. Against the other separable kernels the
   crossover moves out: `cuda_sep_2pass` (16 B/px) passes the tile kernel only at K = 15, and
   `triton_sep` passes `triton_direct` at K = 7 (FP32) and 5 (FP16).
3. **Past the L2, fused and two-pass part ways as the plan predicted.** In the size sweep
   (K = 15) fused is 1.4× faster than two-pass at 1024² and **1.9–2.0× from 4096²**: it moves
   8 B/px, two-pass 16, and both run near the copy bandwidth (fused 750–815 GB/s, two-pass
   about 400 GB/s of logical traffic, i.e. about 800 of actual). Inside the L2 the gap is
   smaller because two-pass's intermediate partly stays in L2.
4. **What fixed the fused kernel.** The first version staged the image tile and the
   intermediate in shared memory (23–97 KB per block) and ran at 17–67% theoretical
   occupancy; it was the slowest separable kernel from K = 15. Reading the image from global
   memory (L1) and keeping only the intermediate in shared memory (9–12 KB at K ≤ 15) gives
   100% occupancy; a taller tile at large K (64 rows for KH ≤ 47, 128 beyond) cuts the halo
   recompute. Before and after, 4096² µs:

   | | K=3 | K=7 | K=15 | K=31 | K=63 |
   |---|---:|---:|---:|---:|---:|
   | FP32 before | 199 | 242 | 377 | 925 | 1,779 |
   | **FP32 after** | **174** | **174** | **177** | **279** | **586** |
   | FP16 before | 133 | 174 | 311 | 800 | 1,747 |
   | **FP16 after** | **77** | **103** | **172** | **285** | **612** |
   | theoretical occupancy before / after (FP32) | 67 / 100% | 50 / 100% | 33 / 100% | | 17 / 33% |

5. **Triton reproduces the ranking between families but not within them.** `triton_direct`
   (no windows) beats `cuda_direct` at every K and `cuda_direct_const` up to K = 31, by
   1.02–1.27× in FP32 (they tie at K = 63), and is close to the copy ceiling at K = 3 (172 µs
   FP32), but 2–5× behind the tile kernel from K = 7. `triton_sep` matches `cuda_sep_2pass`
   while both are memory-bound (K ≤ 15; in FP16 it takes 22% less time) and falls behind at
   K = 31 (1.4×) and 63 (2.1×), where the column pass needs a register window. Triton has no
   fused variant: without shared memory it would recompute the row pass K times.
6. **cuDNN is never competitive.** FP32 is erratic (11.7 ms at K = 15, 9.8 ms at K = 31);
   FP16 runs 1.2 ms at K = 3 and 203 ms at K = 63, 16–332× slower than `cuda_sep_fused`.
7. **`cuda_sep_2pass_lowp` takes 18–35% less time than two-pass in FP16 at K ≤ 31** for
   about a third more RMS error (below), but the fused kernel, exact to the contract, is
   faster still everywhere except K = 63 (366 against 612 µs there).
8. **At the source's 512² size, overhead dominates.** The separable kernels take 4.7–8.2 µs
   (fused fastest), the GPU span
   of one call 26–35 µs (two `cudaMemcpyToSymbolAsync`s and launch gaps of about 3 µs; 9 µs
   for Triton), and the per-call host factorization adds 50–59 µs: 3.3–4.3× the kernels-only
   time.

## K sweep at 4096 by 4096

These are the baseline timings. The [cluster sweep](#filter-size-at-4096-by-4096)
repeats the same seven filter sizes with the new CUDA configurations.

| FP32 µs, 4096² | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda_direct` | 228 | 363 | 679 | 942 | 2,598 | 10,171 | 39,852 |
| `cuda_direct_const` | 219 | 322 | 583 | 889 | 2,326 | 9,136 | 36,286 |
| `cuda_direct_tile` | 192 | 189 | 219 | 221 | 700 | 1,815 | 7,834 |
| `triton_direct` | 172 | 257 | 479 | 774 | 2,103 | 8,926 | 36,580 |
| `cuda_sep_2pass` | 346 | 344 | 343 | 339 | 336 | 336 | 421 |
| `cuda_sep_2pass_lowp` | 345 | 344 | 344 | 340 | 336 | 336 | 406 |
| `cuda_sep_fused` | 174 | 175 | 174 | 175 | 177 | 279 | 586 |
| `triton_sep` | 338 | 337 | 338 | 338 | 340 | 474 | 884 |
| `pytorch` | 280 | 228 | 346 | 1,073 | 11,719 | 9,770 | 39,395 |
| best direct / best separable | **1.0×** | **1.1×** | **1.3×** | **1.3×** | **4.0×** | **6.5×** | **19.3×** |

| FP16 µs, 4096² | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda_direct` | 206 | 385 | 722 | 1,048 | 2,854 | 11,064 | 43,794 |
| `cuda_direct_const` | 189 | 340 | 613 | 957 | 2,501 | 9,914 | 39,560 |
| `cuda_direct_tile` | 129 | 138 | 199 | 201 | 685 | 1,803 | 7,831 |
| `triton_direct` | 107 | 251 | 471 | 774 | 2,109 | 8,945 | 36,934 |
| `cuda_sep_2pass` | 282 | 281 | 285 | 274 | 286 | 314 | 406 |
| `cuda_sep_2pass_lowp` | 190 | 205 | 219 | 177 | 227 | 258 | 366 |
| `cuda_sep_fused` | 77 | 93 | 103 | 127 | 172 | 285 | 612 |
| `triton_sep` | 221 | 221 | 220 | 221 | 225 | 392 | 754 |
| `pytorch` | 1,227 | 1,997 | 3,214 | 4,845 | 12,189 | 49,712 | 203,116 |
| best direct / best separable | **1.4×** | **1.5×** | **1.9×** | **1.6×** | **4.0×** | **7.0×** | **21.4×** |

Effective bandwidth, logical bytes (image, kernel and output once) over time:

| FP32 GB/s, 4096² | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy `cuda_vec` (ceiling) | 803 | | | | | | |
| `cuda_direct` | 589 | 370 | 198 | 143 | 52 | 13 | 3 |
| `cuda_direct_const` | 614 | 417 | 230 | 151 | 58 | 15 | 4 |
| `cuda_direct_tile` | 699 | 710 | 614 | 609 | 192 | 74 | 17 |
| `triton_direct` | 779 | 521 | 280 | 173 | 64 | 15 | 4 |
| `cuda_sep_2pass` | 388 | 390 | 392 | 395 | 399 | 399 | 319 |
| `cuda_sep_2pass_lowp` | 389 | 391 | 391 | 395 | 399 | 399 | 331 |
| `cuda_sep_fused` | 770 | 769 | 770 | 766 | 760 | 482 | 229 |
| `triton_sep` | 397 | 398 | 397 | 397 | 394 | 283 | 152 |
| `pytorch` | 480 | 589 | 388 | 125 | 11 | 14 | 3 |

| FP16 GB/s, 4096² | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| copy `cuda_vec` (ceiling) | 796 | | | | | | |
| `cuda_direct` | 325 | 175 | 93 | 64 | 24 | 6 | 2 |
| `cuda_direct_const` | 355 | 197 | 110 | 70 | 27 | 7 | 2 |
| `cuda_direct_tile` | 518 | 487 | 337 | 334 | 98 | 37 | 9 |
| `triton_direct` | 629 | 267 | 143 | 87 | 32 | 8 | 2 |
| `cuda_sep_2pass` | 238 | 239 | 235 | 245 | 235 | 214 | 165 |
| `cuda_sep_2pass_lowp` | 353 | 327 | 306 | 380 | 296 | 261 | 184 |
| `cuda_sep_fused` | 870 | 724 | 652 | 527 | 389 | 235 | 110 |
| `triton_sep` | 304 | 303 | 305 | 304 | 299 | 171 | 89 |
| `pytorch` | 55 | 34 | 21 | 14 | 6 | 1 | 0 |

### Crossover by pair

Direct time over separable time; above 1 the separable kernel is faster.

| dtype | pair (direct time / separable time) | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 | separable faster from K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | `cuda_sep_2pass` vs `cuda_direct_tile` | 0.55 | 0.55 | 0.64 | 0.65 | 2.08 | 5.40 | 18.62 | 15 |
| FP32 | `cuda_sep_fused` vs `cuda_direct_tile` | 1.10 | 1.08 | 1.25 | 1.26 | 3.96 | 6.51 | 13.36 | 3 |
| FP32 | `cuda_sep_2pass` vs `cuda_direct_const` | 0.63 | 0.94 | 1.70 | 2.62 | 6.92 | 27.16 | 86.25 | 7 |
| FP32 | `triton_sep` vs `triton_direct` | 0.51 | 0.76 | 1.42 | 2.29 | 6.18 | 18.85 | 41.37 | 7 |
| FP32 | `cuda_sep_fused` vs `pytorch` | 1.61 | 1.31 | 1.98 | 6.13 | 66.36 | 35.05 | 67.20 | 3 |
| FP16 | `cuda_sep_2pass` vs `cuda_direct_tile` | 0.46 | 0.49 | 0.70 | 0.74 | 2.39 | 5.75 | 19.29 | 15 |
| FP16 | `cuda_sep_fused` vs `cuda_direct_tile` | 1.68 | 1.49 | 1.94 | 1.58 | 3.97 | 6.32 | 12.80 | 3 |
| FP16 | `cuda_sep_2pass` vs `cuda_direct_const` | 0.67 | 1.21 | 2.15 | 3.50 | 8.75 | 31.60 | 97.47 | 5 |
| FP16 | `triton_sep` vs `triton_direct` | 0.48 | 1.14 | 2.14 | 3.50 | 9.39 | 22.79 | 48.97 | 5 |
| FP16 | `cuda_sep_fused` vs `pytorch` | 15.90 | 21.55 | 31.23 | 38.02 | 70.67 | 174.35 | 332.06 | 3 |

### Roofline including the cluster kernels

The dashed roof uses the measured copy bandwidth and the 58.9 TFLOP/s FP32
ceiling. The filter sweep above uses 2K² FLOPs per output for the direct
compute floor and 4K for the separable floor. Here each series uses its own
algorithmic work, including the fused halo estimate, divided by logical bytes.
For a 4096² image the independent pair models 2K + K × ⌊K/2⌋ / 128 FMAs
per pixel and the persistent strip models 2K. The fused estimate counts the
rows staged in shared memory. At K = 63 it gives 157.01 FMAs per pixel,
while the [hardware counters](#profiler-check-at-k--63) include the partially
used final group of rows and give 157.50.

![FP32 and FP16 rooflines with the independent pair and fastest persistent configuration](../figures/roofline.svg)

## Size sweep (K = 15)

Both rows use the same 11 square images. Effective GB/s counts the input,
filter and output once. The shaded band marks where three and then two
image buffers reach 64 MiB of L2. The bottom panels use different vertical
scales for FP32 and FP16.

![Effective bandwidth by square image side at K = 15 for baseline and cluster runs](../figures/size_sweep.svg)

### Baseline on 7 December

| FP32 GB/s, K=15 | 1024² | 1448² | 1792² | 2048² | 2304² | 2560² | 2896² | 3584² | 4096² | 5792² | 8192² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| copy `cuda_vec` (ceiling) | 812 | 1372 | 1601 | 2056 | 2110 | 862 | 794 | 800 | 803 | 815 | 817 |
| `cuda_direct` | 49 | 49 | 51 | 51 | 51 | 51 | 51 | 52 | 51 | 51 | 51 |
| `cuda_direct_const` | 54 | 55 | 56 | 57 | 57 | 57 | 57 | 58 | 58 | 58 | 58 |
| `cuda_direct_tile` | 137 | 156 | 177 | 180 | 184 | 186 | 179 | 190 | 191 | 191 | 196 |
| `triton_direct` | 55 | 86 | 61 | 62 | 63 | 63 | 63 | 63 | 63 | 64 | 64 |
| `cuda_sep_2pass` | 243 | 311 | 376 | 407 | 418 | 415 | 413 | 402 | 399 | 392 | 405 |
| `cuda_sep_2pass_lowp` | 243 | 312 | 376 | 407 | 421 | 415 | 414 | 404 | 392 | 392 | 405 |
| `cuda_sep_fused` | 332 | 499 | 614 | 646 | 709 | 727 | 741 | 741 | 751 | 766 | 814 |
| `triton_sep` | 260 | 310 | 438 | 469 | 497 | 500 | 486 | 405 | 395 | 400 | 403 |
| `pytorch` | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 |
| time `cuda_sep_2pass` / `cuda_sep_fused` | 1.37 | 1.60 | 1.63 | 1.59 | 1.70 | 1.75 | 1.79 | 1.84 | 1.88 | 1.95 | 2.01 |

| FP16 GB/s, K=15 | 1024² | 1448² | 1792² | 2048² | 2304² | 2560² | 2896² | 3584² | 4096² | 5792² | 8192² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| copy `cuda_vec` (ceiling) | 409 | 819 | 1056 | 1372 | 1498 | 1622 | 2052 | 922 | 796 | 807 | 815 |
| `cuda_direct` | 22 | 22 | 23 | 23 | 23 | 23 | 23 | 23 | 24 | 23 | 23 |
| `cuda_direct_const` | 24 | 25 | 26 | 26 | 26 | 27 | 26 | 27 | 27 | 27 | 27 |
| `cuda_direct_tile` | 67 | 78 | 88 | 90 | 93 | 93 | 89 | 97 | 98 | 97 | 100 |
| `triton_direct` | 27 | 38 | 30 | 31 | 31 | 31 | 31 | 32 | 32 | 32 | 32 |
| `cuda_sep_2pass` | 118 | 155 | 187 | 203 | 209 | 216 | 215 | 227 | 236 | 228 | 239 |
| `cuda_sep_2pass_lowp` | 133 | 175 | 221 | 242 | 257 | 267 | 242 | 287 | 294 | 274 | 309 |
| `cuda_sep_fused` | 165 | 235 | 293 | 310 | 337 | 349 | 361 | 385 | 389 | 397 | 412 |
| `triton_sep` | 142 | 150 | 247 | 266 | 286 | 296 | 297 | 309 | 287 | 265 | 268 |
| `pytorch` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 6 | 6 | 6 | 6 |
| time `cuda_sep_2pass` / `cuda_sep_fused` | 1.40 | 1.52 | 1.56 | 1.53 | 1.62 | 1.62 | 1.68 | 1.70 | 1.65 | 1.74 | 1.72 |

### CUDA separable kernels on 16 December

Ordinary fusion was fastest at every measured size in both precisions.
At 4096² in FP32 it reached 761 GB/s, compared with 527 for independent
pairs, 399 for two-pass and 336–346 for the persistent variants. The
[width sweep](#image-width-at-height-4096-and-k--63) holds height fixed
and uses a larger filter.

| FP32 GB/s | 1024² | 1448² | 1792² | 2048² | 2304² | 2560² | 2896² | 3584² | 4096² | 5792² | 8192² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda_sep_fused` | 342 | 501 | 616 | 660 | 720 | 740 | 759 | 746 | 761 | 793 | 814 |
| `cuda_sep_2pass` | 249 | 322 | 381 | 412 | 426 | 419 | 422 | 409 | 399 | 394 | 405 |
| `cuda_sep_cluster` | 304 | 400 | 492 | 522 | 599 | 620 | 553 | 516 | 527 | 536 | 561 |
| `cuda_sep_persistent` | 182 | 218 | 289 | 338 | 388 | 432 | 270 | 313 | 339 | 334 | 355 |
| `cuda_sep_persistent_4` | 234 | 245 | 270 | 353 | 355 | 418 | 324 | 371 | 336 | 349 | 373 |
| `cuda_sep_persistent_8` | 223 | 225 | 326 | 358 | 276 | 349 | 348 | 278 | 346 | 348 | 372 |

| FP16 GB/s | 1024² | 1448² | 1792² | 2048² | 2304² | 2560² | 2896² | 3584² | 4096² | 5792² | 8192² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda_sep_fused` | 166 | 241 | 293 | 321 | 341 | 351 | 365 | 390 | 394 | 401 | 413 |
| `cuda_sep_2pass` | 121 | 158 | 188 | 205 | 214 | 217 | 215 | 228 | 237 | 227 | 240 |
| `cuda_sep_cluster` | 141 | 183 | 228 | 238 | 277 | 282 | 285 | 313 | 303 | 269 | 276 |
| `cuda_sep_persistent` | 84 | 101 | 138 | 159 | 184 | 205 | 141 | 165 | 177 | 164 | 173 |
| `cuda_sep_persistent_4` | 111 | 113 | 127 | 165 | 166 | 199 | 168 | 202 | 192 | 172 | 183 |
| `cuda_sep_persistent_8` | 106 | 104 | 149 | 161 | 141 | 165 | 177 | 179 | 192 | 173 | 182 |

## Factorization cost

The real per-call path (`api.separable_factors`: copy the kernel back, FP64 SVD on the host,
copy the factors over) against memoized factors, FP32:

| backend | case | kernels only µs | with per-call factorization µs | overhead µs | slowdown |
|---|---|---:|---:|---:|---:|
| `cuda_sep_2pass` | 512², K=7 | 22.2 | 72.2 | 50.0 | 3.3× |
| `cuda_sep_2pass_lowp` | 512², K=7 | 22.2 | 74.1 | 51.9 | 3.3× |
| `cuda_sep_fused` | 512², K=7 | 15.7 | 67.9 | 52.1 | 4.3× |
| `triton_sep` | 512², K=7 | 23.8 | 82.8 | 59.0 | 3.5× |
| `cuda_sep_2pass` | 4096², K=15 | 336.4 | 400.4 | 64.0 | 1.2× |
| `cuda_sep_2pass_lowp` | 4096², K=15 | 336.3 | 400.1 | 63.8 | 1.2× |
| `cuda_sep_fused` | 4096², K=15 | 175.5 | 241.5 | 66.0 | 1.4× |
| `triton_sep` | 4096², K=15 | 340.4 | 404.2 | 63.8 | 1.2× |

## Precision of the low-precision intermediate

4096², unit-normal image, Gaussian K × K, against FP64 cuDNN on the same inputs. Errors in
units of u·max|exact| (u = 2⁻¹¹ FP16, 2⁻⁸ BF16):

| dtype | K | backend | max | RMS | outputs differing from `cuda_sep_2pass` |
|---|---:|---|---:|---:|---:|
| FP16 | 3 | `cuda_direct_tile` | 0.53 | 0.072 | 4% |
| FP16 | 3 | `cuda_sep_2pass` | 0.53 | 0.072 | 0% |
| FP16 | 3 | `cuda_sep_2pass_lowp` | 1.00 | 0.102 | 31% |
| FP16 | 15 | `cuda_direct_tile` | 0.86 | 0.083 | 29% |
| FP16 | 15 | `cuda_sep_2pass` | 0.91 | 0.094 | 0% |
| FP16 | 15 | `cuda_sep_2pass_lowp` | 1.24 | 0.125 | 41% |
| FP16 | 63 | `cuda_direct_tile` | 0.94 | 0.088 | 41% |
| FP16 | 63 | `cuda_sep_2pass` | 1.06 | 0.119 | 0% |
| FP16 | 63 | `cuda_sep_2pass_lowp` | 1.18 | 0.148 | 42% |
| BF16 | 3 | `cuda_direct_tile` | 0.53 | 0.072 | 1% |
| BF16 | 3 | `cuda_sep_2pass` | 0.53 | 0.072 | 0% |
| BF16 | 3 | `cuda_sep_2pass_lowp` | 1.09 | 0.102 | 31% |
| BF16 | 15 | `cuda_direct_tile` | 0.85 | 0.083 | 39% |
| BF16 | 15 | `cuda_sep_2pass` | 0.96 | 0.109 | 0% |
| BF16 | 15 | `cuda_sep_2pass_lowp` | 1.24 | 0.137 | 41% |
| BF16 | 63 | `cuda_direct_tile` | 0.96 | 0.088 | 41% |
| BF16 | 63 | `cuda_sep_2pass` | 1.07 | 0.121 | 0% |
| BF16 | 63 | `cuda_sep_2pass_lowp` | 1.21 | 0.149 | 42% |

`cuda_sep_fused` equals `cuda_sep_2pass` bit for bit in every case, and the tile kernel's
error statistics are identical to cuDNN's in every case measured here. Full table:
[precision_summary.json](../benchmarks/precision_summary.json).

## Profiles (ncu, 4096²)

One call per report, caches not flushed ([profiling](profiling.md)). FMAs per output are the
algorithm's: K² direct, 2K two-pass, K(H + K)/H + K fused with its H-row tile (32, 64 or
128). The DRAM model is image and output once, plus a write and a read of the intermediate
for two-pass.

| FP32 K=15, 4096² | µs | kernels | DRAM B/px | model B/px | DRAM / model | L2 read hit % | LSU req / warp-FMA | shared ld wavefr / warp-FMA | FMA pipe % | inst / FMA-pipe inst | Regs | Theor. occ. % | Warps active % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda_direct` | 2,717 | 1 | 6.44 | 8 | 0.80 | 76 | 2.013 | 0.000 | 12 | 9.26 | 40 | 100 | 96 |
| `cuda_direct_const` | 2,432 | 1 | 6.43 | 8 | 0.80 | 76 | 1.013 | 0.000 | 12 | 10.16 | 36 | 100 | 94 |
| `cuda_direct_tile` | 726 | 1 | 6.31 | 8 | 0.79 | 67 | 0.633 | 0.603 | 30 | 2.65 | 40 | 50 | 49 |
| `triton_direct` | 2,210 | 1 | 6.10 | 8 | 0.76 | 89 | 1.135 | 0.000 | 8 | 6.30 | 40 | 100 | 97 |
| `cuda_sep_2pass` | 294 | 2 | 12.04 | 16 | 0.75 | 15 | 0.758 | 0.315 | 12 | 3.59 | 40 | 100 | 94 |
| `cuda_sep_2pass_lowp` | 294 | 2 | 12.04 | 16 | 0.75 | 15 | 0.758 | 0.315 | 12 | 3.59 | 40 | 100 | 94 |
| `cuda_sep_fused` | 170 | 1 | 6.33 | 8 | 0.79 | 66 | 0.560 | 0.165 | 26 | 3.47 | 40 | 100 | 97 |
| `triton_sep` | 279 | 2 | 11.85 | 16 | 0.74 | 44 | 0.775 | 0.000 | 9 | 3.91 | 48 | 83 | 78 |

| FP32 K=63, 4096² | µs | kernels | DRAM B/px | model B/px | DRAM / model | L2 read hit % | LSU req / warp-FMA | shared ld wavefr / warp-FMA | FMA pipe % | inst / FMA-pipe inst | Regs | Theor. occ. % | Warps active % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda_direct` | 40,571 | 1 | 6.69 | 8 | 0.84 | 95 | 2.001 | 0.000 | 9 | 11.29 | 40 | 100 | 98 |
| `cuda_direct_const` | 38,049 | 1 | 6.65 | 8 | 0.83 | 95 | 1.001 | 0.000 | 12 | 9.55 | 36 | 100 | 97 |
| `cuda_direct_tile` | 8,208 | 1 | 6.40 | 8 | 0.80 | 92 | 0.265 | 0.254 | 36 | 1.96 | 40 | 17 | 17 |
| `triton_direct` | 38,364 | 1 | 6.44 | 8 | 0.80 | 98 | 1.127 | 0.000 | 8 | 6.37 | 40 | 100 | 97 |
| `cuda_sep_2pass` | 416 | 2 | 12.77 | 16 | 0.80 | 54 | 0.302 | 0.131 | 27 | 2.64 | 44 | 83 | 72 |
| `cuda_sep_2pass_lowp` | 417 | 2 | 12.77 | 16 | 0.80 | 54 | 0.302 | 0.131 | 27 | 2.64 | 44 | 83 | 72 |
| `cuda_sep_fused` | 590 | 1 | 6.30 | 8 | 0.79 | 69 | 0.384 | 0.062 | 23 | 3.08 | 56 | 33 | 33 |
| `triton_sep` | 920 | 2 | 12.60 | 16 | 0.79 | 67 | 0.756 | 0.000 | 13 | 3.77 | 48 | 83 | 81 |

| FP16 K=15, 4096² | µs | kernels | DRAM B/px | model B/px | DRAM / model | L2 read hit % | LSU req / warp-FMA | shared ld wavefr / warp-FMA | FMA pipe % | inst / FMA-pipe inst | Regs | Theor. occ. % | Warps active % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda_direct` | 2,992 | 1 | 1.80 | 4 | 0.45 | 90 | 2.013 | 0.000 | 19 | 5.16 | 40 | 100 | 94 |
| `cuda_direct_const` | 2,623 | 2 | 1.81 | 4 | 0.45 | 95 | 1.013 | 0.000 | 17 | 6.58 | 35 | 100 | 93 |
| `cuda_direct_tile` | 712 | 2 | 1.60 | 4 | 0.40 | 92 | 0.633 | 0.603 | 31 | 2.64 | 40 | 50 | 49 |
| `triton_direct` | 2,205 | 1 | 1.61 | 4 | 0.40 | 95 | 1.126 | 0.000 | 13 | 5.45 | 40 | 100 | 97 |
| `cuda_sep_2pass` | 281 | 2 | 8.82 | 12 | 0.73 | 26 | 0.758 | 0.314 | 14 | 3.63 | 40 | 100 | 94 |
| `cuda_sep_2pass_lowp` | 227 | 2 | 4.27 | 8 | 0.53 | 36 | 0.758 | 0.314 | 19 | 3.32 | 46 | 83 | 75 |
| `cuda_sep_fused` | 173 | 1 | 1.73 | 4 | 0.43 | 83 | 0.560 | 0.163 | 29 | 3.20 | 40 | 100 | 97 |
| `triton_sep` | 214 | 2 | 8.60 | 12 | 0.72 | 51 | 0.775 | 0.000 | 18 | 3.40 | 47 | 83 | 78 |

Other K: [measured_summary.json](../benchmarks/measured_summary.json) (`profiles`, K = 3, 7,
15, 63, FP32 and FP16).

- **Requests per FMA:** `cuda_direct` 2.0 and `cuda_direct_const` 1.0 LSU requests per
  warp-FMA, exactly conv1d's halving; the tile kernel falls from 1.16 (K = 3) to 0.27
  (K = 63). The fused kernel's row pass now loads the image through L1 (0.56 LSU requests
  per warp-FMA at K = 15) instead of shared memory, and its shared loads are only the
  column pass's (0.16 wavefronts per warp-FMA).
- **Occupancy:** fused runs at 100% theoretical occupancy up to K = 15 (9–12 KB per block)
  and 33% at K = 63 (49 KB and 56 registers with the 128-row tile), where two-pass runs at
  83%. The tile kernel's chunked tile reaches 50 KB at K ≥ 33 (17% at K = 63) and still
  sustains 36% of the FMA pipe, the highest of any kernel.
- **DRAM against the model:** 0.7–0.8 in FP32 and 0.4–0.5 in FP16 single-kernel captures:
  with caches not flushed, part of the image is still in L2 from the warm-up call.

### The intermediate across the L2 (FP32, K = 15)

| image | backend | kernel | µs | DRAM read MB | DRAM write MB | L2 read hit % | L2 write hit % |
|---:|---|---|---:|---:|---:|---:|---:|
| 1024² | `cuda_sep_2pass` | `gaussian_blur_tile<float, float, 8>` | 14 | 0.0 | 0.0 | 102 | 102 |
| 1024² | `cuda_sep_2pass` | `column_pass<float, float, 8>` | 9 | 0.0 | 0.0 | 102 | 100 |
| 1024² | `cuda_sep_fused` | `gaussian_blur_fused<float, 4>` | 14 | 0.0 | 0.0 | 101 | 100 |
| 1792² | `cuda_sep_2pass` | `gaussian_blur_tile<float, float, 8>` | 36 | 0.0 | 0.0 | 100 | 81 |
| 1792² | `cuda_sep_2pass` | `column_pass<float, float, 8>` | 23 | 12.7 | 0.0 | 20 | 67 |
| 1792² | `cuda_sep_fused` | `gaussian_blur_fused<float, 4>` | 33 | 0.0 | 0.0 | 102 | 94 |
| 2048² | `cuda_sep_2pass` | `gaussian_blur_tile<float, float, 8>` | 44 | 0.0 | 0.0 | 100 | 82 |
| 2048² | `cuda_sep_2pass` | `column_pass<float, float, 8>` | 30 | 16.8 | 0.0 | 19 | 21 |
| 2048² | `cuda_sep_fused` | `gaussian_blur_fused<float, 4>` | 42 | 0.0 | 0.0 | 101 | 61 |
| 2896² | `cuda_sep_2pass` | `gaussian_blur_tile<float, float, 8>` | 92 | 17.1 | 7.7 | 54 | 83 |
| 2896² | `cuda_sep_2pass` | `column_pass<float, float, 8>` | 58 | 33.6 | 8.0 | 28 | 25 |
| 2896² | `cuda_sep_fused` | `gaussian_blur_fused<float, 4>` | 85 | 16.8 | 9.4 | 84 | 25 |
| 4096² | `cuda_sep_2pass` | `gaussian_blur_tile<float, float, 8>` | 173 | 64.6 | 40.9 | 12 | 81 |
| 4096² | `cuda_sep_2pass` | `column_pass<float, float, 8>` | 123 | 67.1 | 30.0 | 19 | 0 |
| 4096² | `cuda_sep_fused` | `gaussian_blur_fused<float, 4>` | 170 | 64.6 | 41.2 | 65 | 0 |
| 8192² | `cuda_sep_2pass` | `gaussian_blur_tile<float, float, 8>` | 663 | 268.5 | 242.4 | 9 | 82 |
| 8192² | `cuda_sep_2pass` | `column_pass<float, float, 8>` | 616 | 268.6 | 230.1 | 25 | 0 |
| 8192² | `cuda_sep_fused` | `gaussian_blur_fused<float, 4>` | 665 | 268.9 | 243.4 | 64 | 0 |

From 4096² the column pass reads the whole 67 MB intermediate from DRAM, as the model
assumes, and at 1024² nothing reaches DRAM. In between (1792², 2048²) the column pass reads
12.7 and 16.8 MB from DRAM, the size of the intermediate, although it should fit in L2;
ncu's replay restores memory between metric passes, which may leave L2 in a different state
from the timed loop, so these two rows are not conclusive. Fused reads only the image and
writes only the output at every size.

## Launches (nsys, FP32, K = 15, 20 calls)

| backend | case | kernels / call | memcpys / call | kernel µs / call | GPU span µs / call | median gap µs | max gap µs |
|---|---|---:|---:|---:|---:|---:|---:|
| `cuda_direct_tile` | s4096, k15 | 1 | 1 | 675.8 | 677.2 | 0.3 | 0.3 |
| `cuda_direct_tile` | s512, k15 | 1 | 1 | 17.1 | 22.3 | 0.3 | 27.9 |
| `cuda_sep_2pass` | s4096, k15 | 2 | 2 | 323.1 | 328.1 | 0.3 | 22.7 |
| `cuda_sep_2pass` | s512, k15 | 2 | 2 | 8.2 | 34.6 | 3.2 | 80.0 |
| `cuda_sep_2pass_lowp` | s4096, k15 | 2 | 2 | 322.8 | 327.8 | 0.3 | 18.7 |
| `cuda_sep_2pass_lowp` | s512, k15 | 2 | 2 | 8.2 | 26.2 | 3.1 | 39.5 |
| `cuda_sep_fused` | s4096, k15 | 1 | 2 | 164.6 | 168.3 | 0.3 | 14.5 |
| `cuda_sep_fused` | s512, k15 | 1 | 2 | 4.7 | 26.9 | 3.2 | 64.9 |
| `triton_sep` | s4096, k15 | 2 | 0 | 326.1 | 326.5 | 0.3 | 0.3 |
| `triton_sep` | s512, k15 | 2 | 0 | 7.1 | 29.8 | 8.9 | 51.2 |

At 4096² every gap is 0.3 µs and launches cost nothing. At 512² the GPU is idle for most of
each call: kernels take 5–17 µs of a 22–35 µs span. The two "memcpys" per separable call are
the factor uploads to `__constant__` (one for the tile kernel); Triton passes the factors as
pointers but pays about 9 µs between its two kernels.

## SASS (FP32 instantiations)

`c[0x3]` is the bank of user `__constant__` data (`c_w`); kernel parameters live in bank 0.
LDCU loads a weight into a uniform register; LDC loads it into a vector register. When the
address is the same on every lane, as it is for every `c[0x3]` load here, LDC is still one
broadcast from the constant cache per warp: the difference is a vector register and the
uniform datapath, not memory traffic.

| kernel | LDCU c[0x3] (uniform) | LDC c[0x3] (per lane) | LDS | LDG | FFMA | REG | LOCAL (spill) | SHARED |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `column_pass<float, float, 8>` | 8 | 9 | 0 | 32 | 136 | 44 | 0 | 1024 |
| `gaussian_blur_tile<float, float, 2>` | 28 | 0 | 38 | 7 | 56 | 40 | 0 | 1024 |
| `gaussian_blur_tile<float, float, 4>` | 18 | 0 | 49 | 7 | 72 | 40 | 0 | 1024 |
| `gaussian_blur_tile<float, float, 8>` | 12 | 0 | 41 | 7 | 96 | 40 | 0 | 1024 |
| `gaussian_blur_const<float>` | 15 | 0 | 0 | 15 | 15 | 36 | 0 | 1024 |
| `gaussian_blur_fused<float, 16>` | 85 | 0 | 302 | 35 | 1040 | 56 | 0 | 1024 |
| `gaussian_blur_fused<float, 4>` | 49 | 70 | 132 | 47 | 412 | 40 | 0 | 1024 |
| `gaussian_blur_fused<float, 8>` | 69 | 0 | 158 | 35 | 416 | 40 | 0 | 1024 |
| `gaussian_blur_direct<float>` | 0 | 0 | 0 | 30 | 15 | 40 | 0 | 1024 |

- `cuda_direct_const`, `cuda_direct_tile` and the 64- and 128-row fused tiles load every
  weight through LDCU; nothing spills (LOCAL 0 everywhere).
- The 32-row fused tile (70 LDC) and `column_pass` (9) keep their tap counter in a vector
  register, because the same counter also forms the per-lane image or intermediate
  addresses, so the compiler indexes `c[0x3]` with it. Making their control flow uniform
  (no early return; row-pass groups starting at 0) removed the divergence but not these
  LDCs; the 32-row tile still runs at the memory floor, so they cost nothing measurable.
- Every kernel is also instantiated for `double` (`AT_DISPATCH_FLOATING_TYPES_AND2`), which
  the bindings reject: dead code that only costs compile time.

## Cluster comparison

On 2026-12-16 the [two-block cluster](design.md#3-sharing-the-vertical-halo-inside-a-cluster)
removed duplicate horizontal work at each pair's internal boundary. At K = 63 it took
5.2% less time than ordinary fusion in FP16 and 9.1% more in FP32. Two-pass was
faster than both at K = 63. The default stays `cuda_sep_fused`.

These are fresh runs of all three backends on cuda.0 (RTX 5080, SM120, driver
615.71.09, Linux 7.0.0-44, CUDA toolkit 13.4.92, PyTorch 2.14.1+cu130,
`-O3 -lineinfo`). Each cell is the median of three run medians in µs for a 4096²
image and separable K × K Gaussian. Each run used 25 warm-ups and 100 CUDA-event
samples with reused inputs, cached factors, weight uploads and output allocation.
The [reproduction commands](benchmarking.md#cluster-comparison) use the lab runner
and check each case against PyTorch. Raw samples and Nsight reports are kept locally
under `artifacts/gaussian_blur/cluster/`.

| Dtype and backend | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 cluster | 210.0 | 217.7 | 223.8 | 215.5 | 255.1 | 371.2 | 637.1 |
| FP32 fused | 173.1 | 174.5 | 174.5 | 174.5 | 176.4 | 275.8 | 584.1 |
| FP32 two-pass | 345.4 | 344.4 | 341.5 | 339.4 | 336.1 | 336.2 | 403.1 |
| FP16 cluster | 143.8 | 152.0 | 166.3 | 182.4 | 220.9 | 334.6 | 582.1 |
| FP16 fused | 81.3 | 93.6 | 103.9 | 127.0 | 170.2 | 283.9 | 613.7 |
| FP16 two-pass | 279.9 | 280.1 | 284.2 | 271.2 | 283.0 | 311.7 | 398.6 |

**Why the FP32 arithmetic savings did not translate into a speedup.** Nsight Compute
2026.3.1 confirmed a 1 × 2 × 1 launch of `gaussian_blur_cluster` at K = 63.
Both kernels produced 128 × 64 pixels per block. The ordinary fused loop rounds
191 staged rows up to 192 rows of arithmetic per block when its last warp group
executes. The pair computes 318 rows across two blocks. The profile agrees with
the predicted 10.3% reduction in total FFMA instructions.

| FP32, K=63, one profiled call | Fused | Cluster |
|---|---:|---:|
| Executed FP32 FMAs | 2,642,411,520 | 2,369,912,832 |
| FMAs per output | 157.50 | 141.26 |
| Registers per thread | 56 | 56 |
| Dynamic shared memory per block (bytes) | 48,896 | 48,640 |
| Achieved occupancy | 32.55% | 32.77% |
| Barrier stalls per active issue (Nsight ratio) | 0.092 | 0.460 |

The remote stores and cluster barriers add work. The barrier ratio rose about 5×
while occupancy stayed similar. This is consistent with synchronization overhead,
though the counters do not isolate the cost of the stores or explain the FP16 result.
An earlier four-block version with 64 rows per block executed the same number of
FMAs at K = 63 but took 880.3 µs in FP32, with a barrier ratio of 2.084.
The tile height and cluster size changed together, so the comparison cannot
attribute the difference to either parameter alone.

**Checks.** The GPU suite passed 1,530 tests with 100 JAX skips. Memcheck, racecheck,
synccheck and initcheck each passed all 12 cluster boundary tests with zero errors
or hazards. They compare against FP32-intermediate two-pass using signed, asymmetric
factors on a non-default stream, including the KH = 65 limit and KH = 67 fallback.
The same 12 tests passed on the RTX 5080 using an `8.6+PTX` build to exercise the
older-code fallback. A physical pre-SM90 GPU was not tested.

## Persistent strip comparison

**The persistent kernel eliminated all repeated horizontal FMAs.** Nsight Compute
confirmed 2,113,929,216 FP32 FMAs on a 4096² image at K = 63. That is exactly
126 per output, equal to the two-pass count. The [persistent strip](design.md#4-a-persistent-strip-with-no-repeated-horizontal-work)
uses one launch and no global intermediate. It took 817.6 µs in FP32, about twice
the 404.9 µs for two-pass. It remains an opt-in experiment.

This first version used fixed two-block clusters. Runs on 2026-12-16
used the RTX 5080 and the same toolchain and timing
protocol as the [cluster comparison](#cluster-comparison). Times are µs per
4096² Gaussian blur, median of three run medians, 25 warm-ups and 100 CUDA-event
samples per run. The runner includes output allocation and factor uploads, with
factors cached. All timed cases passed the PyTorch check. See the
[commands](benchmarking.md#persistent-strip-comparison). Raw samples, sanitizer logs and
Nsight reports are stored locally under `artifacts/gaussian_blur/persistent/`.

| Dtype and backend | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 persistent | 270.7 | 293.9 | 305.6 | 297.4 | 389.6 | 532.1 | 817.6 |
| FP32 cluster | 209.7 | 219.7 | 222.1 | 215.5 | 254.5 | 372.3 | 636.4 |
| FP32 fused | 174.3 | 174.6 | 174.5 | 174.4 | 176.5 | 274.8 | 583.0 |
| FP32 two-pass | 342.6 | 341.4 | 341.6 | 338.2 | 337.1 | 336.4 | 404.9 |
| FP16 persistent | 219.8 | 239.2 | 264.7 | 285.3 | 371.2 | 514.4 | 781.6 |
| FP16 cluster | 142.8 | 151.9 | 180.7 | 186.8 | 227.9 | 336.0 | 580.2 |
| FP16 fused | 83.5 | 95.6 | 103.6 | 125.3 | 171.3 | 283.2 | 627.0 |
| FP16 two-pass | 280.0 | 280.9 | 283.9 | 270.6 | 283.1 | 310.6 | 398.9 |

| FP32, K=63 | FMAs/pixel | Grid blocks | Achieved occupancy | Barrier stall ratio |
|---|---:|---:|---:|---:|
| Fused | 157.50 | 2,048 | 32.56% | 0.099 |
| Cluster | 141.26 | 2,048 | 32.75% | 0.483 |
| Persistent | 126 | 256 | 26.41% | 0.746 |
| Two-pass (row / column) | 63 / 63 | 8,192 / 8,192 | 95.23% / 72.30% | 1.670 / 0 |

The persistent launch had 128 clusters and 16 steps per cluster. Every pair
synchronized 32 times. It used 64 registers per thread and 32 KiB of shared
memory per block. Compared with independent clusters, it exposed fewer blocks
to the scheduler and had a higher barrier stall ratio. These observations are
consistent with limited parallelism and synchronization overhead. They do not
isolate the cost of each mechanism.

A 64-row version took 965.1 µs in FP32 and 922.2 µs in FP16 at K = 63 with the
same FP32 FMA count. Doubling the tile height halved the number of synchronization
rounds and improved both times. It also doubled the vertical register window
and shared storage, so multiple factors changed together.

The GPU suite passed 1,655 tests with 100 JAX skips. All 21 ring tests passed
under memcheck, racecheck, synccheck and initcheck with zero errors or hazards.
They cover both slot parities, repeated wraps, asymmetric factors, non-default
streams, tails, KH = 129 and the KH = 131 fallback. An 8.6+PTX build passed
the same tests on the RTX 5080. No physical pre-SM90 device was tested.

## Persistent cluster size

**Eight blocks helped narrow strips most.** With a 4096-row image and K = 63,
increasing the cluster size from two to eight cut FP32 time from 328.4 to
126.5 µs at width 512 (2.60×). At width 4096 the two-block configuration
was faster. Two-pass beat all three persistent sizes at every measured width
for K = 63, so the persistent backend remains opt-in with two blocks by default.

The [cluster study](benchmarking.md#persistent-cluster-size) ran on 2026-12-16
on the same RTX 5080, CUDA 13.4.92, PyTorch 2.14.1+cu130 and driver 615.71.09.
Latency is the median of three run medians in µs with 25 warm-ups and 100
CUDA-event samples. All timed cases passed the PyTorch comparison. Factors
were cached, inputs reused and allocation included. The named sizes all run
the same binary, with the size set at launch. These are fresh measurements
of the generalized kernel. The earlier two-block table used a fixed pair.
Local samples and profiles are in `artifacts/gaussian_blur/cluster_sizes/`.

### Filter size at 4096 by 4096

| Dtype and backend | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 2 blocks | 270.9 | 294.4 | 307.6 | 325.2 | 395.6 | 543.2 | 854.6 |
| FP32 4 blocks | 290.3 | 315.3 | 326.2 | 343.5 | 399.9 | 588.2 | 922.2 |
| FP32 8 blocks | 285.2 | 303.7 | 314.7 | 328.2 | 387.5 | 586.2 | 874.9 |
| FP32 two-pass | 343.8 | 343.5 | 342.6 | 340.2 | 336.4 | 336.0 | 404.9 |
| FP32 independent cluster | 210.3 | 219.7 | 223.5 | 215.5 | 256.4 | 375.4 | 638.4 |
| FP32 fused | 174.5 | 174.7 | 174.5 | 174.6 | 176.4 | 275.0 | 586.1 |
| FP16 2 blocks | 215.4 | 242.1 | 270.8 | 301.6 | 373.4 | 520.8 | 815.5 |
| FP16 4 blocks | 205.2 | 227.4 | 244.2 | 282.7 | 371.0 | 491.3 | 797.0 |
| FP16 8 blocks | 209.5 | 230.0 | 271.6 | 285.2 | 371.0 | 501.7 | 810.3 |
| FP16 two-pass | 279.9 | 280.0 | 285.2 | 270.8 | 284.1 | 311.5 | 399.9 |
| FP16 independent cluster | 143.6 | 150.1 | 166.5 | 186.9 | 224.7 | 337.0 | 589.6 |
| FP16 fused | 78.3 | 96.7 | 106.8 | 127.3 | 170.5 | 283.1 | 614.0 |

The same filter sweep expressed as effective bandwidth counts one read of the
image and filter and one write of the output. The independently timed
[square image sweep](#cuda-separable-kernels-on-16-december) also includes 4096²
at K = 15, so those bandwidths can differ slightly.

| FP32 GB/s | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda_sep_fused` | 769 | 768 | 769 | 769 | 761 | 488 | 229 |
| `cuda_sep_2pass` | 390 | 391 | 392 | 394 | 399 | 399 | 331 |
| `cuda_sep_cluster` | 638 | 611 | 600 | 623 | 523 | 358 | 210 |
| `cuda_sep_persistent` | 495 | 456 | 436 | 413 | 339 | 247 | 157 |
| `cuda_sep_persistent_4` | 462 | 426 | 411 | 391 | 336 | 228 | 146 |
| `cuda_sep_persistent_8` | 471 | 442 | 427 | 409 | 346 | 229 | 153 |

| FP16 GB/s | K=3 | K=5 | K=7 | K=9 | K=15 | K=31 | K=63 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda_sep_fused` | 857 | 694 | 628 | 527 | 394 | 237 | 109 |
| `cuda_sep_2pass` | 240 | 240 | 235 | 248 | 236 | 215 | 168 |
| `cuda_sep_cluster` | 467 | 447 | 403 | 359 | 299 | 199 | 114 |
| `cuda_sep_persistent` | 312 | 277 | 248 | 222 | 180 | 129 | 82 |
| `cuda_sep_persistent_4` | 327 | 295 | 275 | 237 | 181 | 137 | 84 |
| `cuda_sep_persistent_8` | 320 | 292 | 247 | 235 | 181 | 134 | 83 |

### Image width at height 4096 and K = 63

Each speedup divides the two-block time by the four- or eight-block time
at the same width and precision. Values above 1 mean a faster strip.

![Latency and speedup over two persistent blocks by width in FP32 and FP16](../figures/cluster_sizes.svg)

| Dtype and backend | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|
| FP32 2 blocks | 328.4 | 326.3 | 432.7 | 844.7 | 1741.6 |
| FP32 4 blocks | 173.7 | 222.1 | 432.6 | 914.0 | 1663.5 |
| FP32 8 blocks | 126.5 | 226.2 | 455.6 | 868.8 | 1669.2 |
| FP32 two-pass | 66.4 | 111.1 | 210.5 | 407.1 | 783.9 |
| FP16 2 blocks | 340.9 | 345.0 | 443.7 | 816.0 | 1548.8 |
| FP16 4 blocks | 181.2 | 232.9 | 427.6 | 804.7 | 1497.6 |
| FP16 8 blocks | 131.9 | 238.3 | 435.2 | 801.2 | 1501.6 |
| FP16 two-pass | 66.3 | 111.4 | 203.1 | 396.8 | 772.6 |

The width and filter sweeps independently measured 4096² at K = 63. In FP16 the 4- and 8-block
ordering switched between runs of the two sweeps, so the small difference
does not establish a consistent winner.

### Profiler check at K = 63

At 4096², sharing the horizontal results within each pair cut the total
from 157.50 to 141.26 FMAs per pixel. Persistent strips brought the count down to
126, matching both passes of two-pass combined. Yet the fastest persistent
configuration took 854.6 µs against 404.9 µs for two-pass. The timing bars
use the FP32 filter sweep above. The FMA bars use separate Nsight Compute
captures of the same workload.

![Executed FMAs per output and latency for six FP32 configurations at K = 63](../figures/cluster_cost.svg)

Nsight Compute confirmed the requested 1 × B × 1 cluster for each persistent
capture, with 64 registers per thread and 32 KiB per block. All three executed
exactly 126 FMAs per pixel at both widths. Each strip has one cluster and
each step advances 128 × B rows. The calculated number of peer transfers
counts complete 62-row prefixes sent over the full height of one strip.

| Blocks B | Steps | Barriers per cluster | Prefix transfers per strip | Max active clusters | Occupancy at width 512 / 4096 | Barrier stall ratio at width 4096 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 16 | 32 | 16 | 84 | 16.66% / 26.19% | 0.711 |
| 4 | 8 | 16 | 24 | 42 | 16.66% / 32.50% | 0.741 |
| 8 | 4 | 8 | 28 | 21 | 25.21% / 32.61% | 1.206 |

At width 512 there are only 16 clusters. Even the eight-block launch fits
within the reported active cluster limit. More blocks can work concurrently
and fewer steps remain per strip. At width 4096 there are 128 clusters.
Nsight's capacity estimate is 168 concurrent blocks for all three sizes
(84 × 2, 42 × 4 or 21 × 8). Increasing the size cannot raise that limit.
The eight-block kernel sends more prefixes and shows more barrier stalls.
These measurements do not isolate scheduling, remote stores and synchronization.

**Validation.** The GPU suite passed 1,909 tests with 100 JAX skips.
All 72 ring cases passed memcheck, racecheck, synccheck and initcheck with
zero errors or hazards. They also passed in an 8.6+PTX build on the RTX 5080,
which exercised fallback. A physical pre-SM90 device was unavailable.

## Next steps

- Measure intermediate filter sizes between K = 31 and 63 before choosing an
  automatic crossover for the CUDA backend. Test a wider fused row window.
- Limit dispatch to FP32, FP16 and BF16.
- Reproduce the cuDNN accuracy margins in [design.md](design.md) on the GPU.
  The original measurement script was lost.
