// Causal attention forward pass, version v0 (NAIVE). float32, forward only, no dropout.
//
// Computes, for q, k, v of shape (B, H, T, Dh) with Dh = 64:
//     out[b,h,i,:] = sum_{j<=i} softmax_j( q[b,h,i,:] . k[b,h,j,:] / sqrt(Dh) ) * v[b,h,j,:]
// i.e. the core of model/attention.py (scores, causal mask, softmax, weights @ V), WITHOUT
// the q/k/v/output projections. The T x T score matrix is never written to global memory:
// one row of scores lives in shared memory for the lifetime of one block.
//
// Design of v0 (deliberately simple, and slow on purpose; v1 and v2 will fix it):
//   * ONE BLOCK PER (batch, head, query row i): grid = B*H*T blocks of 256 threads.
//   * Phase 1, scores: thread t computes the scores of keys j = t, t+256, ... (only j <= i;
//     the causal mask is "never compute j > i", not "compute then set to -inf") and stores
//     them in shared memory `scores[j]`. Block-wide MAX of the scores (for stability).
//   * Phase 2, softmax: scores[j] = exp(scores[j] - max). Block-wide SUM of those.
//     Subtracting the max keeps exp() from overflowing for large scores. The division by
//     the sum is postponed to the very end (one multiply per output element instead of
//     one divide per score).
//   * Phase 3, weighted sum over V: output dim d = t % 64 and key subset t / 64 (4 subsets,
//     since 256 = 4 * 64). The 4 partial results per dim are added through shared memory.
//   * Block reductions use the warp-shuffle pattern from layernorm_v1.cu.
//
// Why it is slow (the point of v0 as a baseline):
//   * Every block re-reads K[0..i] and V[0..i] from global memory. Query rows i and i+1
//     of the same head read almost the same K and V, but nothing is shared between blocks.
//     Total K/V traffic is O(T^2 * Dh) per head instead of O(T * Dh).
//   * In phase 1 each thread reads a whole 64-float key row, so neighbouring threads read
//     addresses 256 bytes apart: no coalescing.
//   * Early rows (small i) have few keys, so most of the 256 threads idle; and the work is
//     uneven between blocks (row 1023 does 1024x the work of row 0).
//   * No tiling, no use of tensor cores, 1 FMA per loaded float.
//
// Shared memory layout (dynamic, bytes): see the SMEM_* constants and the figure below.
//   | q_s[64] | out_part[4*64] | warp_sums[8] | s_stat[2] | scores[T] |
//   Everything except scores is a fixed 332 floats (1328 bytes). scores needs T floats.
//   The limit MAX_T is explicit below and checked on the host, with a clear error.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math.h>

constexpr int HEAD_DIM = 64;                      // Dh, GPT-2 small. Hard-coded for v0.
constexpr int BLOCK_SIZE = 256;                   // threads per block
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE; // 8
constexpr int KEY_GROUPS = BLOCK_SIZE / HEAD_DIM; // 4: threads split the keys in phase 3

// Shared memory budget. Default max dynamic shared memory per block is 48 KB on all
// NVIDIA GPUs (more needs an opt-in call). 1328 bytes of fixed use + 4*MAX_T bytes of
// scores must stay below that: MAX_T = 8192 gives 32768 + 1328 = 34096 bytes, well inside.
// GPT-2's context is 1024, so this is generous. Larger T needs a different design (v2
// processes keys in tiles and never holds a full row).
constexpr int MAX_T = 8192;
constexpr int FIXED_SMEM_FLOATS = HEAD_DIM + KEY_GROUPS * HEAD_DIM + NUM_WARPS + 2;  // 332

// ---- block reductions (warp shuffle, same pattern as layernorm_v1.cu) ----------------

struct SumOp {
    __device__ static float identity() { return 0.0f; }
    __device__ static float apply(float a, float b) { return a + b; }
};
struct MaxOp {
    __device__ static float identity() { return -INFINITY; }
    __device__ static float apply(float a, float b) { return fmaxf(a, b); }
};

// Reduce `val` across the 32 lanes of a warp; the result is valid in lane 0 only.
template <typename Op>
__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = Op::apply(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

// Reduce `val` across the whole block; the result is valid in thread 0 only.
// warp_sums: shared memory, NUM_WARPS floats.
template <typename Op>
__device__ __forceinline__ float block_reduce(float val, float* warp_sums) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    val = warp_reduce<Op>(val);
    if (lane == 0) warp_sums[warp] = val;
    __syncthreads();  // all warp results written before warp 0 reads them
    float total = Op::identity();
    if (warp == 0) {
        total = warp_reduce<Op>(lane < NUM_WARPS ? warp_sums[lane] : Op::identity());
    }
    return total;
}

// ---- the kernel ----------------------------------------------------------------------

__global__ void attention_v0_kernel(const float* __restrict__ q,
                                    const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    float* __restrict__ out,
                                    int T, float scale) {
    extern __shared__ float smem[];
    float* q_s = smem;                                  // (64)   this block's query row
    float* out_part = q_s + HEAD_DIM;                   // (4,64) partial outputs per key group
    float* warp_sums = out_part + KEY_GROUPS * HEAD_DIM;  // (8)  scratch for block_reduce
    float* s_stat = warp_sums + NUM_WARPS;              // (2)    [0] = row max, [1] = 1/sum
    float* scores = s_stat + 2;                         // (T)    scores, then exp weights

    const int tid = threadIdx.x;
    // blockIdx.x enumerates (b, h, i) in memory order, so it is also the row index into
    // the flattened (B*H*T, 64) q/out matrices. bh * T is the first row of this head in k/v.
    const long long row = blockIdx.x;
    const int i = static_cast<int>(row % T);                   // query position
    const long long kv_base = (row - i) * HEAD_DIM;            // start of this head's K and V
    const float* q_row = q + row * HEAD_DIM;
    const float* k_head = k + kv_base;
    const float* v_head = v + kv_base;

    if (tid < HEAD_DIM) q_s[tid] = q_row[tid];
    __syncthreads();

    // ---- Phase 1: scores for keys j <= i, and the row max ----------------------------
    float local_max = -INFINITY;
    for (int j = tid; j <= i; j += BLOCK_SIZE) {
        const float* k_row = k_head + static_cast<long long>(j) * HEAD_DIM;
        float dot = 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) dot += q_s[d] * k_row[d];
        dot *= scale;  // scale = 1/sqrt(Dh), applied as in model/attention.py
        scores[j] = dot;
        local_max = fmaxf(local_max, dot);
    }
    float m = block_reduce<MaxOp>(local_max, warp_sums);
    if (tid == 0) s_stat[0] = m;
    __syncthreads();  // publishes the max AND makes all scores[] writes visible to everyone
    const float row_max = s_stat[0];

    // ---- Phase 2: exp(score - max) and its sum -----------------------------------------
    // Each thread re-reads exactly the scores[j] it wrote itself (same j pattern).
    float local_sum = 0.0f;
    for (int j = tid; j <= i; j += BLOCK_SIZE) {
        float e = expf(scores[j] - row_max);  // <= 1, so it cannot overflow
        scores[j] = e;
        local_sum += e;
    }
    float s = block_reduce<SumOp>(local_sum, warp_sums);
    if (tid == 0) s_stat[1] = 1.0f / s;  // s >= 1: the max element contributes exp(0) = 1
    __syncthreads();  // publishes 1/sum AND all the exp weights written to scores[]
    const float inv_sum = s_stat[1];

    // ---- Phase 3: out[d] = (1/sum) * sum_j scores[j] * V[j][d] -----------------------
    // Thread t owns output dim d and key group g. Keys j = g, g+4, g+8, ... <= i.
    // Neighbouring threads (consecutive d) read consecutive floats of one V row: coalesced.
    const int d = tid % HEAD_DIM;
    const int g = tid / HEAD_DIM;
    float acc = 0.0f;
    for (int j = g; j <= i; j += KEY_GROUPS) {
        acc += scores[j] * v_head[static_cast<long long>(j) * HEAD_DIM + d];
    }
    out_part[g * HEAD_DIM + d] = acc;
    __syncthreads();
    if (tid < HEAD_DIM) {
        float total = 0.0f;
        for (int gg = 0; gg < KEY_GROUPS; ++gg) total += out_part[gg * HEAD_DIM + tid];
        out[row * HEAD_DIM + tid] = total * inv_sum;
    }
}

// q, k, v: (B, H, T, 64) contiguous float32 CUDA tensors. Returns (B, H, T, 64).
torch::Tensor attention_v0_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k, v must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                    v.scalar_type() == torch::kFloat32,
                "attention v0 supports float32 only");
    TORCH_CHECK(q.dim() == 4, "q must be 4-D (B, H, T, Dh)");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "q, k, v must have the same shape (B, H, T, Dh)");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "q, k, v must be contiguous (call .contiguous() first)");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "q, k, v must be on the same device");
    const int64_t B = q.size(0), H = q.size(1), T = q.size(2), Dh = q.size(3);
    TORCH_CHECK(Dh == HEAD_DIM, "attention v0 only supports head size Dh = ", HEAD_DIM,
                " (GPT-2 small), got Dh = ", Dh);
    TORCH_CHECK(T <= MAX_T, "sequence length T = ", T, " is too large for attention v0: it keeps a full row of ",
                "scores in shared memory, which limits T to ", MAX_T, " (", MAX_T * 4, " bytes of scores)");
    TORCH_CHECK(B * H * T <= INT32_MAX, "B*H*T too large for one grid");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto out = torch::empty_like(q);
    if (q.numel() == 0) return out;

    const size_t smem_bytes = (FIXED_SMEM_FLOATS + static_cast<size_t>(T)) * sizeof(float);
    attention_v0_kernel<<<static_cast<unsigned int>(B * H * T), BLOCK_SIZE, smem_bytes,
                          c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
        static_cast<int>(T), 1.0f / sqrtf(static_cast<float>(HEAD_DIM)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &attention_v0_forward, "Causal attention v0 (naive), forward only");
}
