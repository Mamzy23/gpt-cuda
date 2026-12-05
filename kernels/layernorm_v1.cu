// Fused LayerNorm, version v1: WARP-SHUFFLE reductions. Forward pass only, float32 only.
//
// Same math, same launch shape (one block of 256 threads per row), same three passes
// and same two-pass variance as layernorm_v0.cu. The ONLY change is how the 256
// per-thread partial sums are added up, so a speed difference between v0 and v1 can be
// attributed to the reduction.
//
// v0: every thread writes its partial to shared memory, then thread 0 adds all 256 in a
//     serial loop while the other 255 threads wait.
// v1: a warp is 32 threads that execute in lock-step. `__shfl_down_sync` lets a thread
//     read a register of another thread in the same warp directly, without shared memory
//     or a barrier. Summing 32 values then takes 5 steps (halving the distance each time:
//     16, 8, 4, 2, 1) instead of 31 serial additions, and all 32 threads work in parallel.
//     A block of 256 threads is 8 warps, so:
//       1. each warp reduces its 32 values with shuffles          (5 steps, in registers)
//       2. lane 0 of each warp writes its warp sum to shared memory (8 floats)
//       3. after a barrier, the first warp reads those 8 values and reduces them again
//          with shuffles (lanes 8..31 contribute 0)
//     The serial part shrinks from 255 additions to none.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 256;                 // threads per block (= per row)
constexpr int WARP_SIZE = 32;                   // threads per warp on every NVIDIA GPU so far
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;  // 8

// Sum `val` across the 32 lanes of a warp. After the call, LANE 0 holds the total
// (other lanes hold partial garbage and must not use the result).
__device__ __forceinline__ float warp_reduce_sum(float val) {
    // 0xffffffff = all 32 lanes take part. Every lane of the warp MUST reach this call
    // (no divergence around it), otherwise the program hangs or reads undefined values.
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        // Lane i receives the value held by lane i+offset. Lanes that would read past
        // lane 31 get their own value back, which only pollutes lanes whose result we
        // never use (only lane 0 is read at the end).
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Sum `val` across the whole block. Result is valid in thread 0 only.
// `warp_sums` is shared memory with NUM_WARPS floats.
__device__ __forceinline__ float block_reduce_sum(float val, float* warp_sums) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);          // step 1: each warp reduces its own 32 values
    if (lane == 0) warp_sums[warp] = val;  // step 2: one value per warp into shared memory
    __syncthreads();                     // all warp sums written before the first warp reads

    // Step 3: the first warp reduces the NUM_WARPS warp sums. The branch is on the
    // WARP index (uniform across a warp), so the whole of warp 0 enters together.
    float total = 0.0f;
    if (warp == 0) {
        val = (lane < NUM_WARPS) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(val);
    }
    return total;  // valid in thread 0
}

__global__ void layernorm_v1_kernel(const float* __restrict__ x,
                                    const float* __restrict__ scale,
                                    const float* __restrict__ shift,
                                    float* __restrict__ y,
                                    int D, float eps) {
    __shared__ float warp_sums[NUM_WARPS];  // scratch for block_reduce_sum
    __shared__ float s_mean;                // row statistics, broadcast to the block
    __shared__ float s_rstd;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x_row = x + static_cast<long long>(row) * D;
    float* y_row = y + static_cast<long long>(row) * D;

    // ---- Pass 1: mean ------------------------------------------------------
    float sum = 0.0f;
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        sum += x_row[i];
    }
    float total = block_reduce_sum(sum, warp_sums);
    if (tid == 0) s_mean = total / D;
    // This barrier also guarantees every thread has finished reading warp_sums, so the
    // next block_reduce_sum may overwrite it.
    __syncthreads();
    const float mean = s_mean;

    // ---- Pass 2: variance (biased: divide by D, like GPT-2 / our LayerNorm) ----
    float sq = 0.0f;
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        float d = x_row[i] - mean;
        sq += d * d;
    }
    total = block_reduce_sum(sq, warp_sums);
    if (tid == 0) s_rstd = rsqrtf(total / D + eps);
    __syncthreads();
    const float rstd = s_rstd;

    // ---- Pass 3: normalize and apply the learned scale and shift -----------
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        y_row[i] = scale[i] * ((x_row[i] - mean) * rstd) + shift[i];
    }
}

// x: (rows, D) contiguous float32 CUDA tensor. scale, shift: (D,) same device/dtype.
torch::Tensor layernorm_v1_forward(torch::Tensor x, torch::Tensor scale,
                                   torch::Tensor shift, double eps) {
    TORCH_CHECK(x.is_cuda() && scale.is_cuda() && shift.is_cuda(), "tensors must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && scale.scalar_type() == torch::kFloat32 &&
                    shift.scalar_type() == torch::kFloat32,
                "v1 supports float32 only");
    TORCH_CHECK(x.dim() == 2, "x must be 2-D (rows, D); flatten leading dims first");
    TORCH_CHECK(x.is_contiguous() && scale.is_contiguous() && shift.is_contiguous(),
                "tensors must be contiguous");
    const int64_t rows = x.size(0);
    const int64_t D = x.size(1);
    TORCH_CHECK(D > 0 && D <= INT32_MAX, "D out of range");
    TORCH_CHECK(scale.numel() == D && shift.numel() == D, "scale and shift must have D elements");
    TORCH_CHECK(x.device() == scale.device() && x.device() == shift.device(),
                "tensors must be on the same device");

    const c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    if (rows == 0) return y;

    layernorm_v1_kernel<<<static_cast<unsigned int>(rows), BLOCK_SIZE, 0,
                          c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), scale.data_ptr<float>(), shift.data_ptr<float>(),
        y.data_ptr<float>(), static_cast<int>(D), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &layernorm_v1_forward, "Fused LayerNorm v1 (warp shuffle), forward only");
}
