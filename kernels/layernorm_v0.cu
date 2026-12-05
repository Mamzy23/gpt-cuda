// Fused LayerNorm, version v0 (NAIVE). Forward pass only, float32 only.
//
// Computes, for every row x of a (rows, D) matrix:
//     y = scale * (x - mean(x)) / sqrt(var(x) + eps) + shift
// This is the same math as model/layers.py::LayerNorm (biased variance, divide by D),
// but in ONE kernel instead of the ~7 separate PyTorch ops (mean, var, sub, add, sqrt,
// div, mul, add), each of which reads and writes the whole tensor in GPU memory.
//
// Design of v0 (deliberately simple; v1 will replace the reductions with warp shuffles):
//   * One thread BLOCK per row. Block `r` only ever touches row `r`.
//   * The BLOCK_SIZE threads of a block split the row's D elements in a strided loop:
//     thread t handles elements t, t+BLOCK_SIZE, t+2*BLOCK_SIZE, ...
//   * Reductions (sum for the mean, sum of squares for the variance): every thread
//     first sums its own elements into a private partial sum and writes it to shared
//     memory. Then thread 0 adds up the BLOCK_SIZE partials with a plain serial loop.
//     That serial loop is the slow, naive part: BLOCK_SIZE-1 additions by one thread
//     while the other threads wait. v1 fixes it.
//   * Two passes over the data for the variance: first the mean, then
//     sum((x - mean)^2). This is numerically safer than E[x^2] - E[x]^2, which can lose
//     all precision when the mean is large compared to the spread.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

constexpr int BLOCK_SIZE = 256;  // threads per block (= per row)

__global__ void layernorm_v0_kernel(const float* __restrict__ x,
                                    const float* __restrict__ scale,
                                    const float* __restrict__ shift,
                                    float* __restrict__ y,
                                    int D, float eps) {
    // Shared memory lives on the chip and is visible to all threads of ONE block.
    __shared__ float partial[BLOCK_SIZE];  // one partial sum per thread
    __shared__ float s_mean;               // row statistics, broadcast to the block
    __shared__ float s_rstd;               // rstd = 1 / sqrt(var + eps)

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x_row = x + static_cast<long long>(row) * D;
    float* y_row = y + static_cast<long long>(row) * D;

    // ---- Pass 1: mean ------------------------------------------------------
    float sum = 0.0f;
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        sum += x_row[i];
    }
    partial[tid] = sum;
    __syncthreads();  // all partials must be written before thread 0 reads them
    if (tid == 0) {
        float total = 0.0f;
        for (int t = 0; t < BLOCK_SIZE; ++t) total += partial[t];  // naive serial reduction
        s_mean = total / D;
    }
    __syncthreads();  // everyone waits for the mean
    const float mean = s_mean;

    // ---- Pass 2: variance (biased: divide by D, like GPT-2 / our LayerNorm) ----
    float sq = 0.0f;
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        float d = x_row[i] - mean;
        sq += d * d;
    }
    partial[tid] = sq;  // safe to reuse: the barrier above means nobody still reads it
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int t = 0; t < BLOCK_SIZE; ++t) total += partial[t];
        s_rstd = rsqrtf(total / D + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;

    // ---- Pass 3: normalize and apply the learned scale and shift -----------
    for (int i = tid; i < D; i += BLOCK_SIZE) {
        y_row[i] = scale[i] * ((x_row[i] - mean) * rstd) + shift[i];
    }
}

// x: (rows, D) contiguous float32 CUDA tensor. scale, shift: (D,) same device/dtype.
torch::Tensor layernorm_v0_forward(torch::Tensor x, torch::Tensor scale,
                                   torch::Tensor shift, double eps) {
    TORCH_CHECK(x.is_cuda() && scale.is_cuda() && shift.is_cuda(), "tensors must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && scale.scalar_type() == torch::kFloat32 &&
                    shift.scalar_type() == torch::kFloat32,
                "v0 supports float32 only");
    TORCH_CHECK(x.dim() == 2, "x must be 2-D (rows, D); flatten leading dims first");
    TORCH_CHECK(x.is_contiguous() && scale.is_contiguous() && shift.is_contiguous(),
                "tensors must be contiguous");
    const int64_t rows = x.size(0);
    const int64_t D = x.size(1);
    TORCH_CHECK(D > 0 && D <= INT32_MAX, "D out of range");
    TORCH_CHECK(scale.numel() == D && shift.numel() == D, "scale and shift must have D elements");
    TORCH_CHECK(x.device() == scale.device() && x.device() == shift.device(),
                "tensors must be on the same device");

    // Launch on the device that owns x (matters with two GPUs, as on Kaggle).
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    if (rows == 0) return y;

    // Grid = number of rows (one block per row). CUDA allows up to 2^31-1 blocks in x.
    layernorm_v0_kernel<<<static_cast<unsigned int>(rows), BLOCK_SIZE, 0,
                          c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), scale.data_ptr<float>(), shift.data_ptr<float>(),
        y.data_ptr<float>(), static_cast<int>(D), static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();  // surfaces launch errors as Python exceptions
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &layernorm_v0_forward, "Fused LayerNorm v0 (naive), forward only");
}
