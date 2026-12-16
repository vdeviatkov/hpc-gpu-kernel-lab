// 10 · Gaussian Blur: CUDA kernels.
//
// Same-size 2-D cross-correlation with zero padding: out[i, j] = sum_{m, n}
// image[i + m - KH/2, j + n - KW/2] * kernel[m, n], products accumulated in FP32 and rounded
// once to the input dtype. Variants:
//
//   0 gaussian_blur_direct  one output pixel per thread, the full KH x KW loop, image and
//                           kernel read from global memory. A warp spans 32 consecutive
//                           columns of one row, so each tap is one coalesced (but
//                           column-misaligned) image load plus one broadcast kernel load;
//                           L1 absorbs the KH*KW-fold reuse, so LSU/L1 requests per FMA, not
//                           DRAM, are the expected limit (conv1d cuda_naive's plateau).
//   1 gaussian_blur_const   the same loop with the kernel converted to FP32 and staged in
//                           __constant__ memory (at most kMaxConstTaps taps). The weight index
//                           is warp-uniform, so each weight is loaded once per warp into a
//                           uniform register and the kernel loads leave the LSU/L1 pipe:
//                           about half the requests per FMA (conv1d cuda_const).
//   2 gaussian_blur_tile    shared tile plus 2-D halo, R outputs per thread with a sliding
//                           register window along x, weights in __constant__ as in variant 1.
//                           conv1d's winning approach in 2-D; see the section below.
//
// Separable variants, launched by launch_gaussian_blur_separable with FP32 factors row (KW)
// and col (KH) that implementation.py takes from api.separable_factors; kernels it rejects
// never reach them (the Python side falls back to variant 2). Both factors sit in c_w: row
// at [0, KW), col at [KW, KW + KH).
//
//   3 sep_2pass             row pass (the tile kernel with KH = 1) into an FP32 intermediate
//                           in global memory, then a column pass with a register window
//                           along y. KH + KW FMAs per output instead of KH KW, plus
//                           one intermediate write and read.
//   4 sep_2pass_lowp        the same with the intermediate stored in the input dtype: half
//                           the intermediate traffic in FP16/BF16, one extra rounding per
//                           intermediate value (outside the FP32-intermediate contract;
//                           identical to variant 3 in FP32).
//   5 sep_fused             one kernel: row pass over the tile's rows and its vertical halo,
//                           read from global memory, into shared memory, sync, column pass. No
//                           intermediate traffic; the halo rows' row pass is recomputed by
//                           every block that needs them. Falls back to variant 3 when its
//                           shared memory exceeds the device's per-block limit.
//
//   6 sep_cluster           two fused tiles exchange horizontal results across internal
//                           boundaries via cluster shared memory. See launch_cluster.
//   7 sep_persistent        a cluster owns a full-height strip and retains the vertical
//                           overlap in a ring. Falls back to variant 3.
//
// Every variant sums each output's products in a fixed order: row-major over the taps for
// 0-2 (chunk by chunk past kTileChunk taps in variant 2), and n then m for 3-7, so variants
// 3, 5, 6 and 7 agree bit for bit.
//
// Variants 0 and 1 run the full KH x KW window with predicated image loads; see blur_pixel.
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#if CUDART_VERSION >= 12000
#include <cooperative_groups.h>
#endif

#include <climits>
#include <cstdint>

namespace {

// 32 x 8 threads: a warp is one row segment of 32 columns, so image loads and output stores
// coalesce along the row.
constexpr int kBlockX = 32;
constexpr int kBlockY = 8;

constexpr int kMaxConstTaps = 16384; // 64 KiB of FP32: the whole __constant__ bank
__constant__ float c_w[kMaxConstTaps];

// One output pixel. The tap loops run over the full KH x KW window with bounds that are the
// same for every lane, and padding is applied by predicating the image load, not by
// clipping the loop per thread: the weight index m * kw + n is then provably warp-uniform,
// which is what lets the __constant__ variant load each weight once per warp into a uniform
// register (LDCU). A per-thread clipped loop (start max(0, -left)) would make the index
// lane-dependent and turn those into per-lane constant loads.
template <typename T, typename W>
__device__ __forceinline__ void blur_pixel(const T *__restrict__ image,
                                           const W *__restrict__ weights, T *__restrict__ out,
                                           int h, int w, int kh, int kw) {
  const int col = blockIdx.x * kBlockX + threadIdx.x;
  const int row = blockIdx.y * kBlockY + threadIdx.y;
  if (row >= h || col >= w)
    return;
  const int top = row - kh / 2;
  const int left = col - kw / 2;
  float acc = 0.0f;
  for (int m = 0; m < kh; ++m) {
    const int r = top + m;
    const bool row_in = r >= 0 && r < h;
    // Row offset only when the row exists: a pointer outside the image is undefined.
    const T *image_row = image + (row_in ? int64_t(r) * w : 0);
    for (int n = 0; n < kw; ++n) {
      const int c = left + n;
      const float x = (row_in && c >= 0 && c < w) ? static_cast<float>(image_row[c]) : 0.0f;
      acc = fmaf(x, static_cast<float>(weights[m * kw + n]), acc);
    }
  }
  out[int64_t(row) * w + col] = static_cast<T>(acc);
}

template <typename T>
__global__ void gaussian_blur_direct(const T *__restrict__ image, const T *__restrict__ kernel,
                                     T *__restrict__ out, int h, int w, int kh, int kw) {
  blur_pixel(image, kernel, out, h, w, kh, kw);
}

template <typename T>
__global__ void gaussian_blur_const(const T *__restrict__ image, T *__restrict__ out, int h, int w,
                                    int kh, int kw) {
  blur_pixel(image, c_w, out, h, w, kh, kw);
}

// --- cuda_direct_tile -----------------------------------------------------------------
//
// A 32 x 8 block computes a tile of kBlockY rows x 32 * R columns: each thread owns R
// consecutive outputs of one row. The block stages the tile plus its 2-D halo in shared
// memory as FP32, (kBlockY + cm - 1) rows x (32 R + cn - 1) columns for a cm x cn chunk of
// the kernel, then each thread walks every kernel row with conv1d's sliding register window:
// per tap one shared load and R FMAs. Weights come from c_w through uniform registers, so
// the LSU serves only the shared tile. Staged elements per output, per chunk:
//   (1 + (cn - 1) / (32 R)) * (1 + (cm - 1) / kBlockY) ~= 1 + (K - 1)(1/tile_w + 1/tile_h).
// The kernel is walked in chunks of at most kTileChunk x kTileChunk taps, so shared memory
// stays bounded for any kernel size.
//
// Bank conflicts: a row is stored with pad<R>(c) = c + c / R, so lane L's window starts at
// L (R + 1) + ...; R + 1 is odd for R a power of two, so a warp's 32 loads hit 32 banks.

constexpr int kTileThreads = kBlockX * kBlockY;
constexpr int kTileChunk = 32;
constexpr int kTileRegOutputs = 8; // default R; must match REG_OUTPUTS in implementation.py

template <int R> __host__ __device__ constexpr int tile_pitch(int width) { // floats per staged row
  return width + width / R + 1;
}

template <int R> __device__ __forceinline__ int pad(int c) { return c + c / R; }

// acc[r] += sum_{j < n} load(r + j) * c_w[w0 + j] for r < R, summed in order j = 0 .. n - 1:
// conv1d's sliding register window. win holds load(j .. j + R - 1); within a group of R taps
// tap s pairs output r with win[(r + s) % R] and then refills win[s] with load(j + R + s), so
// every load feeds R FMAs. The last group's refill reads load(n + R - 1) at most, one past
// what the products need: callers keep that index valid. w0 is warp-uniform, so the weights
// come through uniform registers. Fewer than R leftover taps go through a plain loop.
template <int R, typename Load>
__device__ __forceinline__ void window(Load load, int w0, int n, float (&acc)[R]) {
  float win[R];
#pragma unroll
  for (int q = 0; q < R; ++q)
    win[q] = load(q);
  int j = 0;
  for (; j + R <= n; j += R) {
#pragma unroll
    for (int s = 0; s < R; ++s) {
      const float wj = c_w[w0 + j + s];
#pragma unroll
      for (int r = 0; r < R; ++r)
        acc[r] = fmaf(win[(r + s) % R], wj, acc[r]);
      win[s] = load(j + R + s);
    }
  }
  for (; j < n; ++j) {
    const float wj = c_w[w0 + j];
#pragma unroll
    for (int r = 0; r < R; ++r)
      acc[r] = fmaf(load(r + j), wj, acc[r]);
  }
}

template <int R> __host__ int tile_smem_bytes(int kh, int kw) {
  const int cm = kh < kTileChunk ? kh : kTileChunk, cn = kw < kTileChunk ? kw : kTileChunk;
  return (kBlockY + cm - 1) * tile_pitch<R>(kBlockX * R + cn) * int(sizeof(float));
}

// TO is the output type: T for variant 2, FP32 or T for the row pass of variants 3 and 4.
template <typename T, typename TO, int R>
__global__ void gaussian_blur_tile(const T *__restrict__ image, TO *__restrict__ out, int h, int w,
                                   int kh, int kw) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float *tile = reinterpret_cast<float *>(smem_raw);
  constexpr int kTileW = kBlockX * R;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int col0 = blockIdx.x * kTileW; // first output column of the block
  const int row0 = blockIdx.y * kBlockY;
  const int t0 = tx * R; // this thread's first output column, relative to col0

  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    acc[r] = 0.0f;

  for (int m0 = 0; m0 < kh; m0 += kTileChunk) {
    const int cm = min(kTileChunk, kh - m0);
    const int rows = kBlockY + cm - 1;
    const int top = row0 - kh / 2 + m0; // image row of staged row 0
    for (int n0 = 0; n0 < kw; n0 += kTileChunk) {
      const int cn = min(kTileChunk, kw - n0);
      // kTileW + cn - 1 columns cover every window; the last window refill reads one more.
      const int width = kTileW + cn;
      const int pitch = tile_pitch<R>(width);
      const int left = col0 - kw / 2 + n0; // image column of staged column 0
      // Every thread loads and reaches both barriers, including threads whose outputs fall
      // outside the image: their tile slots are still needed by neighbours.
      for (int rr = ty; rr < rows; rr += kBlockY) {
        const int r = top + rr;
        const bool row_in = r >= 0 && r < h;
        const T *image_row = image + (row_in ? int64_t(r) * w : 0);
        float *tile_row = tile + rr * pitch;
        for (int cc = tx; cc < width; cc += kBlockX) {
          const int c = left + cc;
          tile_row[pad<R>(cc)] =
              (row_in && c >= 0 && c < w) ? static_cast<float>(image_row[c]) : 0.0f;
        }
      }
      __syncthreads();

      for (int m = 0; m < cm; ++m) {
        const float *trow = tile + (ty + m) * pitch;
        window<R>([&](int i) { return trow[pad<R>(t0 + i)]; }, (m0 + m) * kw + n0, cn, acc);
      }
      __syncthreads(); // the next chunk overwrites the tile
    }
  }

  const int row = row0 + ty;
  if (row < h) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int col = col0 + t0 + r;
      if (col < w)
        out[int64_t(row) * w + col] = static_cast<TO>(acc[r]);
    }
  }
}

template <typename T, typename TO, int R>
void launch_tile(const T *image, TO *out, int h, int w, int kh, int kw, cudaStream_t stream) {
  const int smem = tile_smem_bytes<R>(kh, kw);
  if (smem > 48 * 1024) // above the default dynamic limit: opt in (R = 8, both chunks > 29)
    C10_CUDA_CHECK(cudaFuncSetAttribute(gaussian_blur_tile<T, TO, R>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const int64_t grid_x = (int64_t(w) + kBlockX * R - 1) / (kBlockX * R);
  const dim3 grid(static_cast<unsigned>(grid_x),
                  static_cast<unsigned>((h + kBlockY - 1) / kBlockY));
  gaussian_blur_tile<T, TO, R>
      <<<grid, dim3(kBlockX, kBlockY), smem, stream>>>(image, out, h, w, kh, kw);
}

// --- Separable variants ---------------------------------------------------------------
//
// out[i, j] = sum_m col[m] t[i + m - KH/2, j], t[r, j] = sum_n row[n] x[r, j + n - KW/2], with
// t = 0 on rows outside the image (its padding rows are all zero). Both passes accumulate in
// FP32 through window<>, so each output is summed in order n, then m, in every variant.

// Column pass of variants 3 and 4: a 32 x 8 block covers kColumnRows * 8 rows x 32 columns,
// each thread kColumnRows consecutive rows of one column, read from the global intermediate
// with a register window along y: per tap one coalesced load (a warp reads 32 consecutive
// columns of one row) and kColumnRows FMAs. Threads past the image do not return early:
// they run the same tap loop on zeros and skip their stores, so control flow before the
// weight loads is uniform and the col factor comes through uniform registers (LDCU). An early
// return made those loads per lane (LDC).
constexpr int kColumnRows = 8;

template <typename TI, typename T, int R>
__global__ void column_pass(const TI *__restrict__ t, T *__restrict__ out, int h, int w, int kh,
                            int kw) {
  const int col = blockIdx.x * kBlockX + threadIdx.x;
  const int row0 = (blockIdx.y * kBlockY + threadIdx.y) * R;
  const bool col_in = col < w;
  const int base = row0 - kh / 2; // intermediate row of window index 0
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    acc[r] = 0.0f;
  window<R>(
      [&](int i) {
        const int r = base + i;
        return (col_in && r >= 0 && r < h) ? static_cast<float>(t[int64_t(r) * w + col]) : 0.0f;
      },
      kw, kh, acc); // col factor at c_w[kw ..]
#pragma unroll
  for (int r = 0; r < R; ++r)
    if (col_in && row0 + r < h)
      out[int64_t(row0 + r) * w + col] = static_cast<T>(acc[r]);
}

// Fused (variant 5): a 32 x 8 block computes kFusedH x kFusedW outputs, kFusedH = 8 RY.
//  1. Row pass over the kFusedH + KH image rows the tile needs, its vertical halo included,
//     read straight from global memory (L1-cached, coalesced along the row): kFusedR
//     intermediate columns per thread with a register window, into a (kFusedH + KH) x
//     kFusedW FP32 array in shared memory (one row past the halo feeds only the column
//     window's last refill). Halo rows are recomputed by both vertical neighbours: row-pass
//     work per output is KW (1 + KH / kFusedH) instead of KW.
//  2. Column pass: each thread owns kFusedRY consecutive rows of kFusedW / 32 columns, with a
//     register window along y; a warp reads 32 consecutive intermediate columns of one row,
//     which is conflict-free without padding.
// The tile is kBlockY * RY rows tall, RY from fused_rows_per_thread (32, 64 or 128 rows).
// Only the intermediate lives in shared memory, (8 RY + KH) * 256 bytes: 12 KB at K = 15 and
// 48 KB at K = 63, so six and two blocks fit an SM. An earlier version also staged the image
// tile there (34 KB and 97 KB at a 32-row tile) and ran at 33% and 17% theoretical occupancy.
// Every loop that holds weight loads has a trip count that depends only on kernel arguments
// (row-pass groups start at 0, not at threadIdx.y, and the last group clamps its row and
// guards only its store), so the weights come through uniform registers (LDCU).
// FMAs per output: KW (1 + KH / kFusedH) + KH, about 49 at KH = KW = 21 (64-row tile) against
// 441 direct.
constexpr int kFusedR = 2;                 // row-pass columns per thread
constexpr int kFusedW = kBlockX * kFusedR; // 64 output columns per block
constexpr int kFusedQ = kFusedW / kBlockX; // column-pass columns per thread

// RY column-pass rows per thread, kBlockY * RY output rows per block. Taller tiles recompute
// less halo, (8 RY + KH) / (8 RY) row passes per output row, but hold more intermediate in
// shared memory, and below K = 15 the 32-row tile already runs at the memory floor. Measured
// on the RTX 5080 at 4096^2 (FP32 µs, RY = 4 / 8 / 16): K = 15 165 / 169 / 226, K = 31
// 332 / 260 / 315, K = 63 853 / 603 / 566 (docs/results.md).
__host__ int fused_rows_per_thread(int64_t kh) { return kh <= 15 ? 4 : kh <= 47 ? 8 : 16; }

__host__ int64_t fused_smem_bytes(int64_t kh, int ry) {
  return (kBlockY * ry + kh) * kFusedW * int64_t(sizeof(float));
}

template <typename T>
__device__ __forceinline__ void fused_row(const T *image, int h, int w, int r, int c0, int kw,
                                          float (&a)[kFusedR]) {
  const bool row_in = r >= 0 && r < h;
  const T *image_row = image + (row_in ? int64_t(r) * w : 0);
#pragma unroll
  for (int q = 0; q < kFusedR; ++q)
    a[q] = 0.0f;
  window<kFusedR>(
      [&](int i) {
        const int c = c0 + i;
        return (row_in && c >= 0 && c < w) ? static_cast<float>(image_row[c]) : 0.0f;
      },
      0, kw, a);
}

template <typename T, int kFusedRY>
__device__ __forceinline__ void fused_columns(const float *inter, T *out, int h, int w, int kh,
                                              int kw, int row0, int col0) {
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int ry0 = ty * kFusedRY;
#pragma unroll
  for (int q = 0; q < kFusedQ; ++q) {
    const int c = tx + q * kBlockX;
    float acc[kFusedRY];
#pragma unroll
    for (int r = 0; r < kFusedRY; ++r)
      acc[r] = 0.0f;
    window<kFusedRY>([&](int i) { return inter[(ry0 + i) * kFusedW + c]; }, kw, kh, acc);
    const int col = col0 + c;
#pragma unroll
    for (int r = 0; r < kFusedRY; ++r) {
      const int row = row0 + ry0 + r;
      if (row < h && col < w)
        out[int64_t(row) * w + col] = static_cast<T>(acc[r]);
    }
  }
}

template <typename T, int kFusedRY>
__global__ void gaussian_blur_fused(const T *__restrict__ image, T *__restrict__ out, int h, int w,
                                    int kh, int kw) {
  constexpr int kFusedH = kBlockY * kFusedRY;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float *inter = reinterpret_cast<float *>(smem_raw);
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int rows = kFusedH + kh;
  const int col0 = blockIdx.x * kFusedW, row0 = blockIdx.y * kFusedH;
  const int top = row0 - kh / 2;
  const int c0 = col0 - kw / 2 + tx * kFusedR; // image column of this thread's window index 0
  const int t0 = tx * kFusedR;

  for (int rr0 = 0; rr0 < rows; rr0 += kBlockY) {
    const int rr = min(rr0 + ty, rows - 1); // the last group recomputes row rows - 1
    const int r = top + rr;
    float a[kFusedR];
    fused_row(image, h, w, r, c0, kw, a);
    if (rr0 + ty < rows) {
#pragma unroll
      for (int q = 0; q < kFusedR; ++q)
        inter[rr * kFusedW + t0 + q] = a[q];
    }
  }
  __syncthreads();

  fused_columns<T, kFusedRY>(inter, out, h, w, kh, kw, row0, col0);
}

template <typename T, int RY>
void launch_fused(const T *image, T *out, int h, int w, int kh, int kw, int smem,
                  cudaStream_t stream) {
  if (smem > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(gaussian_blur_fused<T, RY>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const dim3 grid(static_cast<unsigned>((int64_t(w) + kFusedW - 1) / kFusedW),
                  static_cast<unsigned>((h + kBlockY * RY - 1) / (kBlockY * RY)));
  gaussian_blur_fused<T, RY>
      <<<grid, dim3(kBlockX, kBlockY), smem, stream>>>(image, out, h, w, kh, kw);
}

#if CUDART_VERSION >= 12000
// A vertical pair owns 2H output rows. Each block computes its H rows plus
// the outer halo (radius rows) and sends its radius rows at the internal seam
// to its peer. Both column passes then use only local shared memory.
constexpr int kPairBlocks = 2;
constexpr int kClusterRY = 16;
constexpr int kClusterH = kBlockY * kClusterRY;

template <typename T>
__global__ void gaussian_blur_cluster(const T *__restrict__ image, T *__restrict__ out, int h,
                                      int w, int kh, int kw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  namespace cg = cooperative_groups;
  const auto cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float *inter = reinterpret_cast<float *>(smem_raw);
  const int row0 = blockIdx.y * kClusterH, col0 = blockIdx.x * kFusedW;
  const int t0 = threadIdx.x * kFusedR;
  const int radius = kh / 2;
  // Even the padded block of the last pair must be alive before any remote store.
  cluster.sync();
  float *peer = cluster.map_shared_rank(inter, rank ^ 1);
  // Walk outward from the seam so peer stores are issued first. Both shared
  // arrays start at the block's row0 - radius, exactly H rows apart.
  for (int d = threadIdx.y; d < kClusterH + radius; d += kBlockY) {
    const int rr = rank == 0 ? kClusterH + radius - 1 - d : radius + d;
    float a[kFusedR];
    fused_row(image, h, w, row0 - radius + rr, col0 - kw / 2 + t0, kw, a);
#pragma unroll
    for (int q = 0; q < kFusedR; ++q) {
      inter[rr * kFusedW + t0 + q] = a[q];
      if (d < radius) {
        const int dest = rank == 0 ? rr - kClusterH : rr + kClusterH;
        peer[dest * kFusedW + t0 + q] = a[q];
      }
    }
  }
  // All remote writes have completed. No block accesses any peer after this barrier.
  cluster.sync();
  fused_columns<T, kClusterRY>(inter, out, h, w, kh, kw, row0, col0);
#else
  // Older device images may be part of the same fat binary. Never launch this stub.
  __trap();
#endif
}

// A cluster owns 32 columns for the entire image. A block produces H rows per
// step, keeping two H-row slots. Reverse rank order each step so the last
// block becomes the first and already owns the overlap from the previous step.
constexpr int kStripW = kBlockX;
constexpr int kStripRY = 16;
constexpr int kStripH = kBlockY * kStripRY;
constexpr int kRingRows = 2 * kStripH;

// A half warp produces one row, two adjacent columns per thread. Padding rows
// enter the ring as zero without running the horizontal filter.
template <typename T>
__device__ __forceinline__ void strip_row(const T *image, int h, int w, int r, int col, int kw,
                                          float *dst, float *peer) {
  float a[kFusedR] = {};
  if (r >= 0 && r < h && col < w) {
    if (col + 1 < w) {
      fused_row(image, h, w, r, col - kw / 2, kw, a);
    } else {
      // Odd image width: compute just the final valid column.
      for (int i = 0; i < kw; ++i) {
        const int x = col - kw / 2 + i;
        const float v = x >= 0 && x < w ? static_cast<float>(image[int64_t(r) * w + x]) : 0.0f;
        a[0] = fmaf(v, c_w[i], a[0]);
      }
    }
  }
#pragma unroll
  for (int q = 0; q < kFusedR; ++q) {
    dst[q] = a[q];
    if (peer)
      peer[q] = a[q];
  }
}

template <typename T>
__global__ void gaussian_blur_persistent(const T *__restrict__ image, T *__restrict__ out, int h,
                                         int w, int kh, int kw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const auto cluster = cooperative_groups::this_cluster();
  const int rank = cluster.block_rank();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float *ring = reinterpret_cast<float *>(smem_raw);
  const int blocks = cluster.num_blocks();
  const int radius = kh / 2, overlap = kh - 1;
  const int col0 = blockIdx.x * kStripW;
  const int tid = threadIdx.y * kBlockX + threadIdx.x;
  constexpr int lanes = kStripW / kFusedR;
  const int x = (tid % lanes) * kFusedR;
  const int y = tid / lanes;
  constexpr int stride = kTileThreads / lanes;

  // Prime the last S = KH - 1 rows of slot 0 with image rows [-radius, radius).
  if (rank == 0) {
    for (int i = y; i < overlap; i += stride)
      strip_row(image, h, w, i - radius, col0 + x, kw, ring + (kStripH - overlap + i) * kStripW + x,
                nullptr);
  }
  for (int base = 0, phase = 0; base < h; base += blocks * kStripH, phase ^= 1) {
    const int tile = phase == 0 ? rank : blocks - 1 - rank;
    const int top = base + tile * kStripH;
    const int old = phase * kStripH;
    const int fresh = kStripH - old;
    // Wait for every preceding reader before reusing slots. All ranks remain
    // in the loop even if this step's final tiles are outside the image.
    cluster.sync();
    // Each interior block receives the prefix in its old slot and sends the
    // tail of its fresh slot independently. The last keeps its own tail.
    const int next = rank + (phase == 0 ? 1 : -1);
    float *other = tile + 1 < blocks ? cluster.map_shared_rank(ring, next) : nullptr;
    for (int d = y; d < kStripH; d += stride) {
      const int i = kStripH - 1 - d;
      // New rows [top+r, top+H+r). The last S rows are the next tile's prefix.
      float *peer = other && d < overlap ? other + (old + i) * kStripW + x : nullptr;
      strip_row(image, h, w, top + radius + i, col0 + x, kw, ring + (fresh + i) * kStripW + x,
                peer);
    }
    cluster.sync(); // all peer writes complete, including on the final iteration

    const int col = col0 + threadIdx.x;
    const int offset = threadIdx.y * kStripRY;
    const int row = top + offset;
    if (row < h && col < w) {
      const int start = old + kStripH - overlap + offset;
      auto load = [&](int i) { return ring[((start + i) % kRingRows) * kStripW + threadIdx.x]; };
      if (row + kStripRY <= h) {
        float a[kStripRY] = {};
        window<kStripRY>(load, kw, kh, a);
#pragma unroll
        for (int j = 0; j < kStripRY; ++j)
          out[int64_t(row + j) * w + col] = static_cast<T>(a[j]);
      } else {
        for (int j = 0; row + j < h; ++j) {
          float a = 0.0f;
          for (int i = 0; i < kh; ++i)
            a = fmaf(load(j + i), c_w[kw + i], a);
          out[int64_t(row + j) * w + col] = static_cast<T>(a);
        }
      }
    }
  }
#else
  __trap();
#endif
}

template <typename T>
bool launch_cluster(const T *image, T *out, int h, int w, int kh, int kw, int device,
                    cudaStream_t stream, bool persistent, unsigned blocks) {
  // The persistent ring retains up to H overlap rows. The independent pair
  // stays within the default 48 KiB per block. The KH limits are 129 and 65, respectively.
  if (persistent ? kh - 1 > kStripH : (kClusterH + kh - 1) * kFusedW * sizeof(float) > 48 * 1024)
    return false;
  const auto kernel = persistent ? gaussian_blur_persistent<T> : gaussian_blur_cluster<T>;
  int supported = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, device));
  if (!supported)
    return false;
  cudaFuncAttributes attrs{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
  if (attrs.ptxVersion < 90)
    return false;
  cudaLaunchConfig_t config{};
  config.blockDim = dim3(kBlockX, kBlockY);
  if (persistent) {
    config.gridDim = dim3((int64_t(w) + kStripW - 1) / kStripW, blocks);
    config.dynamicSmemBytes = kRingRows * kStripW * sizeof(float);
  } else {
    constexpr int group = kPairBlocks * kClusterH;
    config.gridDim =
        dim3((int64_t(w) + kFusedW - 1) / kFusedW, ((h + group - 1) / group) * kPairBlocks);
    config.dynamicSmemBytes = (kClusterH + kh - 1) * kFusedW * sizeof(float);
  }
  config.stream = stream;
  int max_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&max_blocks, kernel, &config));
  if (max_blocks < static_cast<int>(blocks))
    return false;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {1, blocks, 1};
  config.attrs = &attr;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, image, out, h, w, kh, kw));
  return true;
}
#endif

// Variants 3 and 4: the tile kernel with KH = 1 is the row pass (weights c_w[0 .. KW)).
template <typename T, typename TI>
void launch_two_pass(const T *image, TI *inter, T *out, int h, int w, int kh, int kw,
                     cudaStream_t stream) {
  launch_tile<T, TI, kTileRegOutputs>(image, inter, h, w, 1, kw, stream);
  const dim3 grid(static_cast<unsigned>((int64_t(w) + kBlockX - 1) / kBlockX),
                  static_cast<unsigned>((h + kBlockY * kColumnRows - 1) / (kBlockY * kColumnRows)));
  column_pass<TI, T, kColumnRows>
      <<<grid, dim3(kBlockX, kBlockY), 0, stream>>>(inter, out, h, w, kh, kw);
}

} // namespace

void launch_gaussian_blur(const at::Tensor &image, const at::Tensor &kernel, at::Tensor out,
                          int64_t variant, int64_t reg_outputs) {
  const c10::cuda::CUDAGuard guard(image.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(image.get_device()).stream();
  const int64_t h = image.size(0), w = image.size(1);
  const int64_t kh = kernel.size(0), kw = kernel.size(1);
  // h - top and w - left in the kernel reach h + kh/2 and w + kw/2.
  TORCH_CHECK(h + kh <= INT_MAX && w + kw <= INT_MAX && kh * kw <= INT_MAX,
              "gaussian_blur: dimensions exceed INT_MAX");
  const int64_t grid_y = (h + kBlockY - 1) / kBlockY;
  TORCH_CHECK(grid_y <= 65535, "gaussian_blur: more than ", 65535 * kBlockY, " rows");
  const dim3 block(kBlockX, kBlockY);
  const dim3 grid(static_cast<unsigned>((w + kBlockX - 1) / kBlockX),
                  static_cast<unsigned>(grid_y));
  TORCH_CHECK(variant >= 0 && variant <= 2, "gaussian_blur: invalid variant");
  TORCH_CHECK(reg_outputs == 2 || reg_outputs == 4 || reg_outputs == 8,
              "gaussian_blur: reg_outputs must be 2, 4 or 8");

  if (variant >= 1) {
    TORCH_CHECK(kh * kw <= kMaxConstTaps, "gaussian_blur: the __constant__ variants hold at most ",
                kMaxConstTaps, " kernel taps in __constant__ memory");
    // Converted on the current stream (no copy for contiguous FP32); the caching allocator
    // keeps the temporary alive until the stream has consumed it. Stream-ordered, so a later
    // call's upload cannot overwrite the weights before this launch has read them.
    const at::Tensor w32 = kernel.to(at::kFloat).contiguous();
    C10_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_w, w32.data_ptr<float>(), kh * kw * sizeof(float), 0,
                                           cudaMemcpyDeviceToDevice, stream));
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, image.scalar_type(), "gaussian_blur", [&] {
        const auto *ip = image.data_ptr<scalar_t>();
        auto *op = out.data_ptr<scalar_t>();
        const int h32 = static_cast<int>(h), w32 = static_cast<int>(w);
        const int kh32 = static_cast<int>(kh), kw32 = static_cast<int>(kw);
        if (variant == 0)
          gaussian_blur_direct<scalar_t><<<grid, block, 0, stream>>>(
              ip, kernel.data_ptr<scalar_t>(), op, h32, w32, kh32, kw32);
        else if (variant == 1)
          gaussian_blur_const<scalar_t><<<grid, block, 0, stream>>>(ip, op, h32, w32, kh32, kw32);
        else if (reg_outputs == 2)
          launch_tile<scalar_t, scalar_t, 2>(ip, op, h32, w32, kh32, kw32, stream);
        else if (reg_outputs == 4)
          launch_tile<scalar_t, scalar_t, 4>(ip, op, h32, w32, kh32, kw32, stream);
        else
          launch_tile<scalar_t, scalar_t, 8>(ip, op, h32, w32, kh32, kw32, stream);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_gaussian_blur_separable(const at::Tensor &image, const at::Tensor &row,
                                    const at::Tensor &col, at::Tensor out, int64_t variant,
                                    int64_t cluster_blocks) {
  const c10::cuda::CUDAGuard guard(image.device());
  const int device = image.get_device();
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device).stream();
  const int64_t h = image.size(0), w = image.size(1);
  const int64_t kh = col.numel(), kw = row.numel();
  TORCH_CHECK(variant >= 3 && variant <= 7, "gaussian_blur: invalid separable variant");
  TORCH_CHECK(h + kh <= INT_MAX && w + kw <= INT_MAX, "gaussian_blur: dimensions exceed INT_MAX");
  TORCH_CHECK((h + kBlockY - 1) / kBlockY <= 65535, "gaussian_blur: more than ", 65535 * kBlockY,
              " rows");
  TORCH_CHECK(kh + kw <= kMaxConstTaps, "gaussian_blur: the separable variants hold at most ",
              kMaxConstTaps, " factor taps (KH + KW) in __constant__ memory");
  // Stream-ordered, as in launch_gaussian_blur: row at c_w[0, KW), col at c_w[KW, KW + KH).
  C10_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_w, row.data_ptr<float>(), kw * sizeof(float), 0,
                                         cudaMemcpyDeviceToDevice, stream));
  C10_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_w, col.data_ptr<float>(), kh * sizeof(float),
                                         kw * sizeof(float), cudaMemcpyDeviceToDevice, stream));

  int smem_limit = 0;
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&smem_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  const int ry = fused_rows_per_thread(kh);
  const int64_t fused_smem = fused_smem_bytes(kh, ry);
  const bool fused = (variant == 5 || variant == 6) && fused_smem <= smem_limit; // else variant 3
  const bool lowp = variant == 4;

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, image.scalar_type(), "gaussian_blur", [&] {
        const auto *ip = image.data_ptr<scalar_t>();
        auto *op = out.data_ptr<scalar_t>();
        const int h32 = static_cast<int>(h), w32 = static_cast<int>(w);
        const int kh32 = static_cast<int>(kh), kw32 = static_cast<int>(kw);
#if CUDART_VERSION >= 12000
        if ((variant == 6 || variant == 7) &&
            launch_cluster(ip, op, h32, w32, kh32, kw32, device, stream, variant == 7,
                           static_cast<unsigned>(cluster_blocks)))
          return;
#endif
        if (fused) {
          const int sm = static_cast<int>(fused_smem);
          if (ry == 16)
            launch_fused<scalar_t, 16>(ip, op, h32, w32, kh32, kw32, sm, stream);
          else if (ry == 8)
            launch_fused<scalar_t, 8>(ip, op, h32, w32, kh32, kw32, sm, stream);
          else
            launch_fused<scalar_t, 4>(ip, op, h32, w32, kh32, kw32, sm, stream);
        } else if (lowp) {
          // Allocated on the current stream: the caching allocator reuses it only after the
          // column pass, queued behind it, has run.
          at::Tensor inter = at::empty({h, w}, image.options());
          launch_two_pass<scalar_t, scalar_t>(ip, inter.data_ptr<scalar_t>(), op, h32, w32, kh32,
                                              kw32, stream);
        } else {
          at::Tensor inter = at::empty({h, w}, image.options().dtype(at::kFloat));
          launch_two_pass<scalar_t, float>(ip, inter.data_ptr<float>(), op, h32, w32, kh32, kw32,
                                           stream);
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t max_const_taps() { return kMaxConstTaps; }
