/*
 * Phase 5: MegaKernel Multi-Block — 40 SMs 全覆盖
 *
 * 对比 megakernel.cu (单 block):
 *   1 block → 40 blocks (cooperative groups)
 *   shared memory → global memory (L2 cached) for activations
 *   __syncthreads() → grid.sync() for inter-block sync
 *   serial attention → 9 blocks 并行 (一 head 一 block)
 *
 * 和 SVE 的对照:
 *   单 block  ←→  单核跑 GEMM, 带宽 1/40
 *   多 block  ←→  全部核并行, 带宽打满
 *   grid.sync() ←→  全核 barrier (类似 MPI_Barrier)
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <torch/extension.h>

namespace cg = cooperative_groups;

#define H 576
#define I 1536
#define NH 9
#define NK 3
#define HD 64
#define KV 192
#define NL 30
#define VOCAB 49152
#define MAX_SEQ 2048
#define EPS 1e-5f
#define N_BLOCKS 40
#define N_THREADS 128

// Per-block shared memory (仅 attention 用, 远小于单 block 版本)
__shared__ float s_scores[MAX_SEQ];
__shared__ float s_reduce[32];

// ============================================================
// Grid-wide RMSNorm: atomicAdd 做跨 block 归约
// ============================================================
__device__ void rms_norm_grid(half* x, const half* weight, half* normed,
                              float* g_sum, int n, cg::grid_group grid) {
    int bid = blockIdx.x, tid = threadIdx.x;
    int gid = bid * N_THREADS + tid;
    int total = N_BLOCKS * N_THREADS;

    if (bid == 0 && tid == 0) *g_sum = 0.0f;
    grid.sync();

    // 每线程算 partial sum(x^2)
    float local = 0.0f;
    for (int i = gid; i < n; i += total)
        local += __half2float(x[i]) * __half2float(x[i]);

    // warp 归约
    for (int off = 16; off > 0; off >>= 1)
        local += __shfl_down_sync(0xffffffff, local, off);
    int lane = tid % 32, warp = tid / 32;
    if (lane == 0) atomicAdd(g_sum, local);
    grid.sync();

    float rms = sqrtf(*g_sum / (float)n + EPS);

    // 归一化
    for (int i = gid; i < n; i += total)
        normed[i] = __float2half(__half2float(x[i]) / rms * __half2float(weight[i]));
    grid.sync();
}

// ============================================================
// Multi-block GEMV: 每个 block 算 M/N_BLOCKS 个输出
// 对比单 block: gemv() 每线程算 ≥1 个输出, 全部在 1 SM
// ============================================================
__device__ void gemv_mb(const half* weight, const half* input, half* output,
                        int M, int K) {
    int bid = blockIdx.x, tid = threadIdx.x;
    int m_per = (M + N_BLOCKS - 1) / N_BLOCKS;
    int m_start = bid * m_per;
    int m_end = min(m_start + m_per, M);

    for (int m = m_start + tid; m < m_end; m += N_THREADS) {
        float sum = 0.0f;
        const half* wrow = weight + (long long)m * K;
        for (int k = 0; k < K; k++)
            sum += __half2float(wrow[k]) * __half2float(input[k]);
        output[m] = __float2half(sum);
    }
}

// FP32 输出版本 (lm_head 用)
__device__ void gemv_mb_f32(const half* weight, const half* input, float* output,
                            int M, int K) {
    int bid = blockIdx.x, tid = threadIdx.x;
    int m_per = (M + N_BLOCKS - 1) / N_BLOCKS;
    int m_start = bid * m_per;
    int m_end = min(m_start + m_per, M);

    for (int m = m_start + tid; m < m_end; m += N_THREADS) {
        float sum = 0.0f;
        const half* wrow = weight + (long long)m * K;
        for (int k = 0; k < K; k++)
            sum += __half2float(wrow[k]) * __half2float(input[k]);
        output[m] = sum;
    }
}

// ============================================================
// RoPE (rotate_half, 同单 block 版)
// ============================================================
__device__ void apply_rope_grid(half* vec, int n_heads, int position,
                                 const float* cos_tbl, const float* sin_tbl) {
    int gid = blockIdx.x * N_THREADS + threadIdx.x;
    int total = N_BLOCKS * N_THREADS;
    const float* cos_row = cos_tbl + position * (HD / 2);
    const float* sin_row = sin_tbl + position * (HD / 2);

    for (int h = gid; h < n_heads; h += total) {
        for (int i = 0; i < HD / 2; i++) {
            int i1 = h * HD + i, i2 = i1 + HD / 2;
            float x1 = __half2float(vec[i1]), x2 = __half2float(vec[i2]);
            float c = cos_row[i], s = sin_row[i];
            vec[i1] = __float2half(x1 * c - x2 * s);
            vec[i2] = __float2half(x1 * s + x2 * c);
        }
    }
}

// ============================================================
// Attention: blocks 0..8 各算一个 Q head (并行)
// 对比单 block: thread 0 串行算 9 个 head
// ============================================================
__device__ void attention_grid(int layer, int seq_len,
                               const half* g_q, half* g_attn,
                               const half* k_cache, const half* v_cache) {
    int bid = blockIdx.x, tid = threadIdx.x;
    float scale = 1.0f / sqrtf((float)HD);

    if (bid < NH) {
        int h = bid;
        int kv_head = h / (NH / NK);
        const half* q_h = g_q + h * HD;

        // 1. 并行算 scores
        float local_max = -1e30f;
        for (int pos = tid; pos < seq_len; pos += N_THREADS) {
            const half* k_p = k_cache + ((layer * NK + kv_head) * MAX_SEQ + pos) * HD;
            float score = 0.0f;
            for (int d = 0; d < HD; d++)
                score += __half2float(q_h[d]) * __half2float(k_p[d]);
            s_scores[pos] = score * scale;
            if (s_scores[pos] > local_max) local_max = s_scores[pos];
        }

        // block-level max 归约
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, local_max, off);
            if (other > local_max) local_max = other;
        }
        int lane = tid % 32, warp = tid / 32;
        if (lane == 0) s_reduce[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            local_max = (lane < (N_THREADS / 32)) ? s_reduce[lane] : -1e30f;
            for (int off = 16; off > 0; off >>= 1) {
                float other = __shfl_down_sync(0xffffffff, local_max, off);
                if (other > local_max) local_max = other;
            }
            if (lane == 0) s_reduce[0] = local_max;
        }
        __syncthreads();
        float max_score = s_reduce[0];

        // 2. Softmax (并行 exp + sum)
        float local_sum = 0.0f;
        for (int pos = tid; pos < seq_len; pos += N_THREADS) {
            s_scores[pos] = expf(s_scores[pos] - max_score);
            local_sum += s_scores[pos];
        }
        for (int off = 16; off > 0; off >>= 1)
            local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
        if (lane == 0) s_reduce[warp] = local_sum;
        __syncthreads();
        if (warp == 0) {
            local_sum = (lane < (N_THREADS / 32)) ? s_reduce[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1)
                local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
            if (lane == 0) s_reduce[0] = local_sum;
        }
        __syncthreads();
        float sum_exp = s_reduce[0];

        // 3. 加权求 V (每线程算几个 output 维度)
        for (int d = tid; d < HD; d += N_THREADS) {
            float out = 0.0f;
            for (int pos = 0; pos < seq_len; pos++) {
                const half* v_p = v_cache + ((layer * NK + kv_head) * MAX_SEQ + pos) * HD;
                out += s_scores[pos] * __half2float(v_p[d]);
            }
            g_attn[h * HD + d] = __float2half(out / sum_exp);
        }
    }
}

// ============================================================
// SiLU + mul, 残差加 (element-wise, 多 block 并行)
// ============================================================
__device__ void silu_mul_grid(half* gate, const half* up, int n) {
    int gid = blockIdx.x * N_THREADS + threadIdx.x;
    int total = N_BLOCKS * N_THREADS;
    for (int i = gid; i < n; i += total) {
        float g = __half2float(gate[i]), u = __half2float(up[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        gate[i] = __float2half(g * sig * u);
    }
}

__device__ void residual_add_grid(half* x, const half* delta, int n) {
    int gid = blockIdx.x * N_THREADS + threadIdx.x;
    int total = N_BLOCKS * N_THREADS;
    for (int i = gid; i < n; i += total)
        x[i] = __float2half(__half2float(x[i]) + __half2float(delta[i]));
}

// ============================================================
// MegaKernel Multi-Block: 完整 forward (40 SMs)
// ============================================================
__global__ void megakernel_multi_forward(
    const half* __restrict__ q_w, const half* __restrict__ k_w,
    const half* __restrict__ v_w, const half* __restrict__ o_w,
    const half* __restrict__ gate_w, const half* __restrict__ up_w,
    const half* __restrict__ down_w,
    const half* __restrict__ norm_w, const half* __restrict__ fnorm_w,
    const half* __restrict__ lm_w, const half* __restrict__ emb_w,
    half* __restrict__ k_cache, half* __restrict__ v_cache,
    float* __restrict__ logits,
    half* __restrict__ ws,       // workspace [H*4 + KV*2 + I*2]
    float* __restrict__ g_sum,   // RMSNorm 归约 [1]
    int token_id, int position, int seq_len,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl
) {
    cg::grid_group grid = cg::this_grid();
    int bid = blockIdx.x;
    int gid = bid * N_THREADS + threadIdx.x;
    int total = N_BLOCKS * N_THREADS;

    // 解包 workspace
    half* g_x = ws;
    half* g_normed = g_x + H;
    half* g_q = g_normed + H;
    half* g_k = g_q + H;
    half* g_v = g_k + KV;
    half* g_attn = g_v + KV;
    half* g_mlp = g_attn + H;
    half* g_up = g_mlp + I;

    // --- 1. 加载 embedding ---
    for (int i = gid; i < H; i += total)
        g_x[i] = emb_w[token_id * H + i];
    grid.sync();

    // --- 2. 30 层 ---
    for (int layer = 0; layer < NL; layer++) {
        // RMSNorm (input)
        rms_norm_grid(g_x, norm_w + layer * 2 * H, g_normed, g_sum, H, grid);

        // QKV GEMV (40 blocks 并行加载权重)
        gemv_mb(q_w + (long long)layer * H * H, g_normed, g_q, H, H);
        gemv_mb(k_w + (long long)layer * KV * H, g_normed, g_k, KV, H);
        gemv_mb(v_w + (long long)layer * KV * H, g_normed, g_v, KV, H);
        grid.sync();

        // RoPE
        apply_rope_grid(g_q, NH, position, cos_tbl, sin_tbl);
        apply_rope_grid(g_k, NK, position, cos_tbl, sin_tbl);
        grid.sync();

        // KV cache store (block 0 写, 各 head 64 维)
        if (bid == 0 && threadIdx.x < HD) {
            for (int hh = 0; hh < NK; hh++) {
                int ci = ((layer * NK + hh) * MAX_SEQ + position) * HD;
                int vi = hh * HD;
                k_cache[ci + threadIdx.x] = g_k[vi + threadIdx.x];
                v_cache[ci + threadIdx.x] = g_v[vi + threadIdx.x];
            }
        }
        grid.sync();

        // Attention (blocks 0..8 各算一个 head)
        attention_grid(layer, seq_len, g_q, g_attn, k_cache, v_cache);
        grid.sync();

        // O GEMV + residual
        gemv_mb(o_w + (long long)layer * H * H, g_attn, g_normed, H, H);
        grid.sync();
        residual_add_grid(g_x, g_normed, H);
        grid.sync();

        // RMSNorm (post)
        rms_norm_grid(g_x, norm_w + layer * 2 * H + H, g_normed, g_sum, H, grid);

        // Gate + Up GEMV
        gemv_mb(gate_w + (long long)layer * I * H, g_normed, g_mlp, I, H);
        gemv_mb(up_w + (long long)layer * I * H, g_normed, g_up, I, H);
        grid.sync();

        // SiLU + mul
        silu_mul_grid(g_mlp, g_up, I);
        grid.sync();

        // Down GEMV + residual
        gemv_mb(down_w + (long long)layer * H * I, g_mlp, g_normed, H, I);
        grid.sync();
        residual_add_grid(g_x, g_normed, H);
        grid.sync();
    }

    // --- 3. Final RMSNorm ---
    rms_norm_grid(g_x, fnorm_w, g_normed, g_sum, H, grid);

    // --- 4. lm_head GEMV → FP32 logits ---
    gemv_mb_f32(lm_w, g_normed, logits, VOCAB, H);
}

// ============================================================
// PyTorch binding (cooperative kernel launch)
// ============================================================
void launch_megakernel_multi(
    torch::Tensor q_w, torch::Tensor k_w, torch::Tensor v_w, torch::Tensor o_w,
    torch::Tensor gate_w, torch::Tensor up_w, torch::Tensor down_w,
    torch::Tensor norm_w, torch::Tensor fnorm_w, torch::Tensor lm_w,
    torch::Tensor emb_w,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor logits,
    int64_t token_id, int64_t position, int64_t seq_len,
    torch::Tensor cos_tbl, torch::Tensor sin_tbl
) {
    int64_t ws_size = H * 4 + KV * 2 + I * 2;
    auto ws = torch::empty({ws_size}, torch::dtype(torch::kHalf).device(torch::kCUDA));
    auto g_sum = torch::zeros({1}, torch::dtype(torch::kFloat).device(torch::kCUDA));

    const half* q_p  = (const half*)q_w.data_ptr<at::Half>();
    const half* k_p  = (const half*)k_w.data_ptr<at::Half>();
    const half* v_p  = (const half*)v_w.data_ptr<at::Half>();
    const half* o_p  = (const half*)o_w.data_ptr<at::Half>();
    const half* g_p  = (const half*)gate_w.data_ptr<at::Half>();
    const half* u_p  = (const half*)up_w.data_ptr<at::Half>();
    const half* d_p  = (const half*)down_w.data_ptr<at::Half>();
    const half* n_p  = (const half*)norm_w.data_ptr<at::Half>();
    const half* f_p  = (const half*)fnorm_w.data_ptr<at::Half>();
    const half* l_p  = (const half*)lm_w.data_ptr<at::Half>();
    const half* e_p  = (const half*)emb_w.data_ptr<at::Half>();
    half* kc_p = (half*)k_cache.data_ptr<at::Half>();
    half* vc_p = (half*)v_cache.data_ptr<at::Half>();
    float* lo_p = logits.data_ptr<float>();
    half* ws_p = (half*)ws.data_ptr<at::Half>();
    float* gs_p = g_sum.data_ptr<float>();
    const float* c_p = cos_tbl.data_ptr<float>();
    const float* s_p = sin_tbl.data_ptr<float>();
    int tid = (int)token_id, pos = (int)position, sl = (int)seq_len;

    void* args[] = {
        &q_p, &k_p, &v_p, &o_p, &g_p, &u_p, &d_p,
        &n_p, &f_p, &l_p, &e_p,
        &kc_p, &vc_p, &lo_p, &ws_p, &gs_p,
        &tid, &pos, &sl, &c_p, &s_p
    };

    cudaError_t err = cudaLaunchCooperativeKernel(
        (void*)megakernel_multi_forward,
        dim3(N_BLOCKS), dim3(N_THREADS), args, 0, 0
    );
    if (err != cudaSuccess) {
        printf("cudaLaunchCooperativeKernel failed: %s\n", cudaGetErrorString(err));
    }
    cudaDeviceSynchronize();
}

PYBIND11_MODULE(megakernel_multi, m) {
    m.def("launch", &launch_megakernel_multi, "SmolLM2-135M MegaKernel Multi-Block");
}
