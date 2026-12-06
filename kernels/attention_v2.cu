// Causal attention forward pass, version v2 (ONLINE SOFTMAX, register-blocked).
// float32 on CUDA cores (no tensor cores), forward only, no dropout.
//
// Same semantics as attention_v0.cu / attention_v1.cu:
//     out[b,h,i,:] = sum_{j<=i} softmax_j( q[b,h,i,:] . k[b,h,j,:] / sqrt(Dh) ) * v[b,h,j,:]
// for contiguous q, k, v of shape (B, H, T, Dh = 64).
//
// WHAT CHANGED vs v1: v1 stored every score row of the block in shared memory (8 * T floats)
// so the softmax could be computed exactly in three passes; that capped T at 1200. v2 never
// stores more than ONE TILE of scores. It keeps, per query row, a running maximum m, a running
// sum l and an output accumulator O, and updates them tile by tile (the "online softmax"
// of FlashAttention). So there is no T limit from shared memory.
//
// ONLINE SOFTMAX, per query row, after seeing tile t with scores s_j (j in the tile):
//     m_new = max(m_old, max_j s_j)
//     alpha = exp(m_old - m_new)              // rescales everything accumulated so far
//     p_j   = exp(s_j - m_new)
//     l     = alpha * l + sum_j p_j
//     O     = alpha * O + sum_j p_j * V[j]
// and at the very end out = O / l. Exact: after the last tile, O and l equal
// sum_j exp(s_j - m_final) * V[j] and sum_j exp(s_j - m_final), the same numbers the
// three-pass softmax computes, because every earlier contribution was multiplied by
// exp(m_then - m_final) = product of the alphas since then (see LEARN.md for a worked example).
//
// BLOCK AND THREAD LAYOUT. BR = 64 query rows per block, tiles of BC = 32 keys, 256 threads
// arranged as 16 x 16: tid = ty * 16 + tx.
//   scores S = Q K^T tile (64 x 32): thread (ty, tx) computes a 4 x 2 patch:
//        rows ty*4 .. ty*4+3, keys tx*2 .. tx*2+1.          (8 accumulators in registers)
//   output O (64 x 64):              thread (ty, tx) owns a 4 x 4 patch:
//        rows ty*4 .. ty*4+3, dims tx*4 .. tx*4+3.          (16 accumulators in registers)
// This is REGISTER BLOCKING: one inner-loop step loads 4 q values and 2 k values from shared
// memory (6 loads) and does 8 FMAs (1.33 FMA per load; v1 did 0.5), and the P*V step loads 4
// probabilities and one float4 of V (5 load instructions) for 16 FMAs.
// The 16 threads that share a ty hold different columns of the same 4 rows, so the row max is
// a reduction across 16 lanes = half a warp (xor-shuffle with offsets 8, 4, 2, 1). The row
// SUM is not reduced per tile: each thread keeps a partial sum over its own columns (rescaled
// by the same alpha as everything else) and the 16 partials are added once at the end.
//
// SHARED MEMORY (static, floats; 41,600 bytes < 48 KB):
//   q_s [64 x 65]  = 4,160 floats  query rows, row stride 65 (padding: no bank conflicts)
//   k_s [32 x 65]  = 2,080 floats  K tile, row stride 65
//   v_s [32 x 64]  = 2,048 floats  V tile, row stride 64, read as float4
//   p_s [64 x 33]  = 2,112 floats  probabilities of the tile, row stride 33
//   Fixed size, independent of T. Not tuned: see LEARN.md for what could be changed.
//
// REGISTERS (estimate, not measured; check with --ptxas-options=-v): 8 scores + 16 O + 4 m
// + 4 l + a dozen temporaries and addresses, roughly 60 to 80 per thread.
//
// Remaining limits: Dh = 64 only, float32 only, B*H <= 65535 (grid y dimension), T < 2^31/64
// for the int arithmetic in the host code (far beyond any shared-memory or GPU-memory limit).

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math.h>

constexpr int HEAD_DIM = 64;                  // Dh, GPT-2 small. Hard-coded.
constexpr int BR = 64;                        // query rows per block
constexpr int BC = 32;                        // keys per tile
constexpr int TPB_X = 16;                     // threads along "columns" (keys / output dims)
constexpr int TPB_Y = 16;                     // threads along rows
constexpr int THREADS = TPB_X * TPB_Y;        // 256
constexpr int RT = BR / TPB_Y;                // 4 rows per thread
constexpr int CT = BC / TPB_X;                // 2 score columns per thread
constexpr int DT = HEAD_DIM / TPB_X;          // 4 output dims per thread
constexpr int QS = HEAD_DIM + 1;              // q_s row stride (padded)
constexpr int KS = HEAD_DIM + 1;              // k_s row stride (padded)
constexpr int PS = BC + 1;                    // p_s row stride (padded)

constexpr int Q_FLOATS = BR * QS;             // 4160
constexpr int K_FLOATS = BC * KS;             // 2080
constexpr int V_FLOATS = BC * HEAD_DIM;       // 2048
constexpr int P_FLOATS = BR * PS;             // 2112
constexpr int SMEM_FLOATS = Q_FLOATS + K_FLOATS + V_FLOATS + P_FLOATS;  // 10400
static_assert(SMEM_FLOATS * 4 <= 48 * 1024, "static shared memory must fit in 48 KB");
// v_s is read as float4, so its offset must be a multiple of 4 floats (16 bytes).
static_assert((Q_FLOATS + K_FLOATS) % 4 == 0, "v_s must be 16-byte aligned");
static_assert(BR % TPB_Y == 0 && BC % TPB_X == 0 && HEAD_DIM % TPB_X == 0, "tile sizes must divide evenly");
static_assert(DT == 4, "the P*V loop below is written out for 4 output dims per thread (one float4)");
static_assert(TPB_X == 16, "the row reductions below assume 16 lanes per row group (half a warp)");

// Max over the 16 lanes that share the same ty (half a warp). All 16 get the result.
__device__ __forceinline__ float rowgroup_max(float v) {
    for (int offset = TPB_X / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}
__device__ __forceinline__ float rowgroup_sum(float v) {
    for (int offset = TPB_X / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void __launch_bounds__(THREADS)
attention_v2_kernel(const float* __restrict__ q, const float* __restrict__ k,
                    const float* __restrict__ v, float* __restrict__ out,
                    int T, float scale) {
    __shared__ __align__(16) float smem[SMEM_FLOATS];
    float* q_s = smem;
    float* k_s = q_s + Q_FLOATS;
    float* v_s = k_s + K_FLOATS;
    float* p_s = v_s + V_FLOATS;

    const int tid = threadIdx.x;
    const int ty = tid / TPB_X;           // 0..15: which group of 4 rows
    const int tx = tid % TPB_X;           // 0..15: which 2 keys / which 4 output dims
    // Blocks with LARGE row index do the most work (more tiles). The hardware starts blocks
    // roughly in blockIdx order, so give the heaviest rows the smallest blockIdx.x.
    const int row_block = gridDim.x - 1 - blockIdx.x;
    const int i0 = row_block * BR;                       // first query row of this block
    const int i_last = min(i0 + BR - 1, T - 1);          // last real row of this block
    const int n_tiles = i_last / BC + 1;                 // tiles with a key <= i_last

    const long long head_off = static_cast<long long>(blockIdx.y) * T * HEAD_DIM;
    const float* q_head = q + head_off;
    const float* k_head = k + head_off;
    const float* v_head = v + head_off;

    // Load the 64 query rows once (zeros past the end of the sequence). float4 global
    // loads (coalesced), scalar shared stores (the padded stride 65 is not 16-byte aligned).
    for (int idx = tid; idx < BR * (HEAD_DIM / 4); idx += THREADS) {
        const int row = idx / (HEAD_DIM / 4), d4 = idx % (HEAD_DIM / 4);
        const int gi = i0 + row;
        float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gi < T) val = *reinterpret_cast<const float4*>(q_head + static_cast<long long>(gi) * HEAD_DIM + d4 * 4);
        float* dst = q_s + row * QS + d4 * 4;
        dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
    }

    // Per-thread state: output patch, running max and partial running sum for 4 rows.
    float o[RT][DT];
    float m[RT], l[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
        #pragma unroll
        for (int e = 0; e < DT; ++e) o[r][e] = 0.0f;
    }

    for (int t = 0; t < n_tiles; ++t) {
        const int j0 = t * BC;
        __syncthreads();  // previous tile fully consumed (and q_s written, on the first pass)

        // Load K and V tiles (zeros past the end of the sequence).
        for (int idx = tid; idx < BC * (HEAD_DIM / 4); idx += THREADS) {
            const int row = idx / (HEAD_DIM / 4), d4 = idx % (HEAD_DIM / 4);
            const int gj = j0 + row;
            float4 kv4 = make_float4(0.f, 0.f, 0.f, 0.f), vv4 = kv4;
            if (gj < T) {
                const long long off = static_cast<long long>(gj) * HEAD_DIM + d4 * 4;
                kv4 = *reinterpret_cast<const float4*>(k_head + off);
                vv4 = *reinterpret_cast<const float4*>(v_head + off);
            }
            float* kd = k_s + row * KS + d4 * 4;
            kd[0] = kv4.x; kd[1] = kv4.y; kd[2] = kv4.z; kd[3] = kv4.w;
            *reinterpret_cast<float4*>(v_s + row * HEAD_DIM + d4 * 4) = vv4;
        }
        __syncthreads();  // tiles ready

        // ---- scores: S[r][c] = q[ty*4+r] . k[tx*2+c], a 4 x 2 patch per thread --------
        float s[RT][CT];
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            #pragma unroll
            for (int c = 0; c < CT; ++c) s[r][c] = 0.0f;
        }
        const float* qp = q_s + (ty * RT) * QS;
        const float* kp = k_s + (tx * CT) * KS;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            float qv[RT], kv[CT];
            #pragma unroll
            for (int r = 0; r < RT; ++r) qv[r] = qp[r * QS + d];
            #pragma unroll
            for (int c = 0; c < CT; ++c) kv[c] = kp[c * KS + d];
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                #pragma unroll
                for (int c = 0; c < CT; ++c) s[r][c] += qv[r] * kv[c];
            }
        }

        // ---- online softmax update ----------------------------------------------------
        float alpha[RT];
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int i = i0 + ty * RT + r;                 // this patch row's query position
            float tmax = -INFINITY;
            #pragma unroll
            for (int c = 0; c < CT; ++c) {
                const int j = j0 + tx * CT + c;             // this patch column's key position
                // Causal mask (j <= i) and padding mask (i < T; j <= i < T implies j < T).
                s[r][c] = (j <= i && i < T) ? s[r][c] * scale : -INFINITY;
                tmax = fmaxf(tmax, s[r][c]);
            }
            tmax = rowgroup_max(tmax);                      // max over all 32 keys of the tile
            const float m_new = fmaxf(m[r], tmax);
            // First tile a row sees: m_old = -inf, and O, l are 0, so any finite alpha works;
            // use 0 to avoid exp(-inf - -inf) = NaN. Rows with no unmasked key in this tile
            // keep m_new = m_old (finite, or -inf for padding rows) and get alpha = 1 (or 0).
            alpha[r] = (m[r] == -INFINITY) ? 0.0f : expf(m[r] - m_new);
            m[r] = m_new;
            float psum = 0.0f;
            #pragma unroll
            for (int c = 0; c < CT; ++c) {
                // A masked score is -inf: its probability is exactly 0 (and exp(-inf - -inf)
                // is never evaluated).
                const float p = (s[r][c] == -INFINITY) ? 0.0f : expf(s[r][c] - m_new);
                p_s[(ty * RT + r) * PS + tx * CT + c] = p;
                psum += p;
            }
            l[r] = l[r] * alpha[r] + psum;                  // this thread's partial sum only
            #pragma unroll
            for (int e = 0; e < DT; ++e) o[r][e] *= alpha[r];   // rescale what we had
        }
        __syncthreads();  // p_s complete: PV reads probabilities written by other threads

        // ---- O += P V: thread owns a 4 x 4 patch (rows ty*4.., dims tx*4..) ------------
        // Only keys up to i_last matter; later columns of the tile have probability 0.
        const int jn = min(BC, i_last - j0 + 1);
        for (int j = 0; j < jn; ++j) {
            float pv[RT];
            #pragma unroll
            for (int r = 0; r < RT; ++r) pv[r] = p_s[(ty * RT + r) * PS + j];
            const float4 vv = *reinterpret_cast<const float4*>(v_s + j * HEAD_DIM + tx * DT);
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                o[r][0] += pv[r] * vv.x;
                o[r][1] += pv[r] * vv.y;
                o[r][2] += pv[r] * vv.z;
                o[r][3] += pv[r] * vv.w;
            }
        }
    }

    // ---- finish: add the 16 partial sums of each row, divide, write ----------------------
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        const float l_total = rowgroup_sum(l[r]);   // >= 1 for real rows (the max key gives exp(0))
        const float inv = 1.0f / l_total;
        const int i = i0 + ty * RT + r;
        if (i < T) {
            float4 res = make_float4(o[r][0] * inv, o[r][1] * inv, o[r][2] * inv, o[r][3] * inv);
            *reinterpret_cast<float4*>(out + head_off + static_cast<long long>(i) * HEAD_DIM + tx * DT) = res;
        }
    }
}

// q, k, v: (B, H, T, 64) contiguous float32 CUDA tensors. Returns (B, H, T, 64).
torch::Tensor attention_v2_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k, v must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                    v.scalar_type() == torch::kFloat32,
                "attention v2 supports float32 only");
    TORCH_CHECK(q.dim() == 4, "q must be 4-D (B, H, T, Dh)");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "q, k, v must have the same shape (B, H, T, Dh)");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "q, k, v must be contiguous (call .contiguous() first)");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "q, k, v must be on the same device");
    const int64_t B = q.size(0), H = q.size(1), T = q.size(2), Dh = q.size(3);
    TORCH_CHECK(Dh == HEAD_DIM, "attention v2 only supports head size Dh = ", HEAD_DIM,
                " (GPT-2 small), got Dh = ", Dh);
    TORCH_CHECK(B * H <= 65535, "B*H = ", B * H, " exceeds the grid's y dimension (65535)");
    TORCH_CHECK(T <= INT32_MAX / HEAD_DIM, "T = ", T, " is too large for the int indexing in attention v2");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto out = torch::empty_like(q);
    if (q.numel() == 0) return out;

    const dim3 grid(static_cast<unsigned int>((T + BR - 1) / BR), static_cast<unsigned int>(B * H));
    attention_v2_kernel<<<grid, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
        static_cast<int>(T), 1.0f / sqrtf(static_cast<float>(HEAD_DIM)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &attention_v2_forward, "Causal attention v2 (online softmax, register-blocked), forward only");
}
