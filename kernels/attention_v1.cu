// Causal attention forward pass, version v1 (TILED). float32, forward only, no dropout.
//
// Same interface and semantics as attention_v0.cu:
//     out[b,h,i,:] = sum_{j<=i} softmax_j( q[b,h,i,:] . k[b,h,j,:] / sqrt(Dh) ) * v[b,h,j,:]
// for contiguous q, k, v of shape (B, H, T, Dh = 64).
//
// WHAT CHANGED vs v0: v0 gave every query row its own block, so each block streamed K and V
// from global memory for ONE row. v1 gives a block BR = 8 query rows and streams K and V
// through shared memory in TILES of BC = 32 keys. Each tile, once loaded, is used by all 8
// query rows, so K and V are requested from global memory about 8x less often per output row.
// The softmax is still EXACT and non-streaming (same as v0): the block keeps the full score
// rows in shared memory, subtracts the row max, normalizes. (Online softmax is v2.)
//
// Block layout: 256 threads = 8 warps. WARP r OWNS QUERY ROW i0 + r, where i0 = blockIdx.x * 8.
// Lane c of warp r handles the key j0 + c of each tile (phases 1-2) and output dims c and
// c + 32 (phase 3). Because a warp owns a whole row, the row max and row sum need only
// warp-shuffle reductions: no block-wide barrier and no shared scratch for them.
//
// Phases (tiles are visited in order j0 = 0, 32, 64, ... up to the last row of the block;
// tiles entirely above the causal diagonal are never loaded or computed):
//   Phase 1  for each K tile: all threads load it into shared memory (coalesced), then
//            thread (r, c) computes score(i0+r, j0+c) = q . k * scale (only if j <= i)
//            and stores it in the score row in shared memory. Running max per thread.
//   Phase 2  warp-reduce the max (xor-shuffle: every lane gets it), then each lane turns
//            ITS OWN scores (j = c, c+32, ...) into exp(score - max) and the warp
//            reduces the sum. Rows that stay in the same lane need no synchronization.
//   Phase 3  for each V tile: load it, then every lane accumulates weight * V[j][dim] for
//            its 2 output dims over the keys j <= i of the tile. Finally multiply by 1/sum.
//
// SHARED MEMORY LAYOUT (dynamic, floats; one allocation per block):
//   | q_s [BR*64] | tile [BC*65] | scores [BR*T] |
//     query rows     K or V tile    the 8 score rows (row-major, row r at r*T)
//   The tile has row stride 65, not 64, for K: thread (r, c) reads K row c at address
//   c*65 + d. With stride 64 every lane of a warp would hit the same bank at the same d
//   (32-way bank conflict); with 65 the banks are (c + d) % 32, all different. V tiles are
//   stored with stride 64 in the same buffer and read as tile[jj*64 + lane]: consecutive
//   lanes read consecutive addresses, also conflict-free.
//   Bytes = 4 * (BR*64 + BC*65 + BR*T) = 10,368 + 32*T. The default limit per block is
//   48 KB (49,152 B), so T <= (49,152 - 10,368) / 32 = 1212. We cap at MAX_T = 1200, leaving
//   about 384 bytes of margin. T = 1024 (GPT-2's context) needs 43,136 bytes.
//
// Likely limits on speed (hypotheses, NOT measured; see LEARN.md): about 43 KB of shared
// memory per block at T = 1024 allows only one block per SM (low occupancy); the dot product
// reads 2 values from shared memory per FMA (no register blocking); blocks near the end of the
// sequence do far more work than blocks near the start; every block loads its Q rows, so
// rows beyond the first tile re-read K/V tiles that neighbouring blocks also read (that
// reuse is only through the L2 cache); no tensor cores; T is capped at MAX_T = 1200.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math.h>

constexpr int HEAD_DIM = 64;                 // Dh, GPT-2 small. Hard-coded.
constexpr int BR = 8;                        // query rows per block (= warps per block)
constexpr int BC = 32;                       // keys per tile (= lanes per warp)
constexpr int WARP_SIZE = 32;
constexpr int THREADS = BR * WARP_SIZE;      // 256
constexpr int K_STRIDE = HEAD_DIM + 1;       // padded row length of the K tile (see above)

constexpr int Q_FLOATS = BR * HEAD_DIM;      // 512
constexpr int TILE_FLOATS = BC * K_STRIDE;   // 2080
constexpr int SMEM_LIMIT_BYTES = 48 * 1024;  // default max dynamic shared memory per block
// Largest T whose score rows still fit: floor((48 KB - q - tile) / (BR * 4)) = 1212,
// rounded down to 1200 for a small safety margin.
constexpr int MAX_T = 1200;
static_assert((Q_FLOATS + TILE_FLOATS + BR * MAX_T) * 4 <= SMEM_LIMIT_BYTES, "MAX_T does not fit in 48 KB");
static_assert(BC == WARP_SIZE, "lane c handles key j0 + c: BC must equal the warp size");
static_assert(HEAD_DIM == 2 * WARP_SIZE, "each lane owns 2 output dims in phase 3");

// ---- warp-wide reductions (xor-shuffle butterfly: EVERY lane ends with the result) -----

struct SumOp {
    __device__ static float apply(float a, float b) { return a + b; }
};
struct MaxOp {
    __device__ static float apply(float a, float b) { return fmaxf(a, b); }
};

template <typename Op>
__device__ __forceinline__ float warp_allreduce(float val) {
    // Lane i combines with lane i^offset. After offsets 16, 8, 4, 2, 1 every lane has
    // combined all 32 values. (layernorm_v1 / attention_v0 used shfl_down, which leaves the
    // result only in lane 0; here all 32 lanes need it, so xor saves a broadcast.)
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = Op::apply(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

// ---- the kernel ----------------------------------------------------------------------

__global__ void attention_v1_kernel(const float* __restrict__ q,
                                    const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    float* __restrict__ out,
                                    int T, float scale) {
    extern __shared__ float smem[];
    float* q_s = smem;                    // (BR, 64)
    float* tile = q_s + Q_FLOATS;         // K tile (BC rows, stride 65) or V tile (stride 64)
    float* scores = tile + TILE_FLOATS;   // (BR, T)

    const int tid = threadIdx.x;
    const int r = tid / WARP_SIZE;        // warp index = which query row of the block
    const int c = tid % WARP_SIZE;        // lane index
    const int i0 = blockIdx.x * BR;       // first query row of this block
    const int i = i0 + r;                 // this warp's query row
    const bool valid = i < T;             // the last block may have fewer than BR real rows
    const int limit = valid ? i : -1;     // last key this row may attend to (-1: none)
    const int i_last = min(i0 + BR - 1, T - 1);
    const int n_tiles = i_last / BC + 1;  // tiles that contain at least one key <= i_last

    // blockIdx.y = batch*H + head; each head is a contiguous (T, 64) matrix.
    const long long head_off = static_cast<long long>(blockIdx.y) * T * HEAD_DIM;
    const float* q_head = q + head_off;
    const float* k_head = k + head_off;
    const float* v_head = v + head_off;
    float* my_scores = scores + static_cast<long long>(r) * T;

    // Load the block's BR query rows (zeros past the end of the sequence).
    for (int idx = tid; idx < Q_FLOATS; idx += THREADS) {
        const int gi = i0 + idx / HEAD_DIM;
        q_s[idx] = (gi < T) ? q_head[static_cast<long long>(gi) * HEAD_DIM + idx % HEAD_DIM] : 0.0f;
    }

    // ---- Phase 1: scores, tile by tile, and the running max ----------------------------
    float m = -INFINITY;
    for (int t = 0; t < n_tiles; ++t) {
        const int j0 = t * BC;
        __syncthreads();  // everyone finished with the previous tile (and q_s is written)
        for (int idx = tid; idx < BC * HEAD_DIM; idx += THREADS) {  // coalesced global read
            const int row = idx / HEAD_DIM, d = idx % HEAD_DIM;
            const int gj = j0 + row;
            tile[row * K_STRIDE + d] = (gj < T) ? k_head[static_cast<long long>(gj) * HEAD_DIM + d] : 0.0f;
        }
        __syncthreads();  // tile fully loaded
        const int j = j0 + c;
        if (j <= limit) {  // causal mask: keys above the diagonal are never computed
            const float* qr = q_s + r * HEAD_DIM;  // same address for all lanes: broadcast
            const float* kr = tile + c * K_STRIDE;
            float dot = 0.0f;
            for (int d = 0; d < HEAD_DIM; ++d) dot += qr[d] * kr[d];
            dot *= scale;
            my_scores[j] = dot;
            m = fmaxf(m, dot);
        }
    }
    const float row_max = warp_allreduce<MaxOp>(m);  // all 32 lanes of the warp agree

    // ---- Phase 2: exp(score - max) and its sum -------------------------------------------
    // Lane c reads back exactly the scores it wrote itself (j = c, c+32, ...): no sync needed.
    float sum = 0.0f;
    for (int j = c; j <= limit; j += BC) {
        const float e = expf(my_scores[j] - row_max);  // <= 1: cannot overflow
        my_scores[j] = e;
        sum += e;
    }
    sum = warp_allreduce<SumOp>(sum);
    const float inv_sum = 1.0f / sum;  // sum >= 1 for valid rows (the max key gives exp(0))

    // ---- Phase 3: out = (1/sum) * sum_j weight_j * V[j] ---------------------------------
    // Lane c owns output dims c and c + 32. Phase 3 reads weights written by OTHER lanes of
    // the warp, and reuses the tile buffer: the __syncthreads at the top of the first
    // iteration orders both (all of phase 2 happens before any thread starts loading V).
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int t = 0; t < n_tiles; ++t) {
        const int j0 = t * BC;
        __syncthreads();
        for (int idx = tid; idx < BC * HEAD_DIM; idx += THREADS) {
            const int row = idx / HEAD_DIM, d = idx % HEAD_DIM;
            const int gj = j0 + row;
            tile[row * HEAD_DIM + d] = (gj < T) ? v_head[static_cast<long long>(gj) * HEAD_DIM + d] : 0.0f;
        }
        __syncthreads();
        #pragma unroll 4
        for (int jj = 0; jj < BC; ++jj) {
            const int j = j0 + jj;
            if (j <= limit) {                      // uniform across the warp: no divergence
                const float w = my_scores[j];      // same address for all lanes: broadcast
                acc0 += w * tile[jj * HEAD_DIM + c];
                acc1 += w * tile[jj * HEAD_DIM + c + WARP_SIZE];
            }
        }
    }
    if (valid) {
        float* o = out + head_off + static_cast<long long>(i) * HEAD_DIM;
        o[c] = acc0 * inv_sum;
        o[c + WARP_SIZE] = acc1 * inv_sum;
    }
}

// q, k, v: (B, H, T, 64) contiguous float32 CUDA tensors. Returns (B, H, T, 64).
torch::Tensor attention_v1_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k, v must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                    v.scalar_type() == torch::kFloat32,
                "attention v1 supports float32 only");
    TORCH_CHECK(q.dim() == 4, "q must be 4-D (B, H, T, Dh)");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "q, k, v must have the same shape (B, H, T, Dh)");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "q, k, v must be contiguous (call .contiguous() first)");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "q, k, v must be on the same device");
    const int64_t B = q.size(0), H = q.size(1), T = q.size(2), Dh = q.size(3);
    TORCH_CHECK(Dh == HEAD_DIM, "attention v1 only supports head size Dh = ", HEAD_DIM,
                " (GPT-2 small), got Dh = ", Dh);
    TORCH_CHECK(T <= MAX_T, "sequence length T = ", T, " is too large for attention v1: it keeps ", BR,
                " full rows of scores in shared memory, which limits T to ", MAX_T,
                " (v2 with online softmax removes this limit)");
    TORCH_CHECK(B * H <= 65535, "B*H = ", B * H, " exceeds the grid's y dimension (65535)");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto out = torch::empty_like(q);
    if (q.numel() == 0) return out;

    const size_t smem_bytes = (static_cast<size_t>(Q_FLOATS) + TILE_FLOATS + static_cast<size_t>(BR) * T) * sizeof(float);
    const dim3 grid(static_cast<unsigned int>((T + BR - 1) / BR), static_cast<unsigned int>(B * H));
    attention_v1_kernel<<<grid, THREADS, smem_bytes, c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
        static_cast<int>(T), 1.0f / sqrtf(static_cast<float>(HEAD_DIM)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &attention_v1_forward, "Causal attention v1 (tiled, exact softmax), forward only");
}
