/*
 * Phase 5: MegaKernel — SmolLM2-135M 完整 forward, 单次 kernel launch
 *
 * 1 block, 1024 threads. 全部激活值在 shared memory, 权重从 HBM 流式加载.
 *
 * 和 SVE GEMM 的对照:
 *   shared memory  ←→  L1 cache / registers
 *   HBM            ←→  main memory (DRAM)
 *   __syncthreads  ←→  DMB/DSB barrier
 *   warp shuffle   ←→  NEON cross-lane操作
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

// SmolLM2-135M 常量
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

// ============================================================
// Shared Memory (约 18KB, T4 有 64KB/SM)
// ============================================================
__shared__ half s_x[H];           // 当前激活
__shared__ half s_normed[H];       // RMSNorm 输出
__shared__ half s_q[H];            // Q 向量
__shared__ half s_k[KV];           // K 向量
__shared__ half s_v[KV];           // V 向量
__shared__ half s_attn[H];        // 注意力输出
__shared__ half s_up[I];          // up projection (gate 用 s_mlp)
__shared__ half s_mlp[I];         // MLP 中间结果
__shared__ float s_scores[MAX_SEQ]; // attention scores (单头)
__shared__ float s_reduce[32];    // 归约工作区

// ============================================================
// RMSNorm: x_normed = x / sqrt(mean(x^2) + eps) * weight
// ============================================================
__device__ void rms_norm(half* x, const half* weight, int n) {
    int tid = threadIdx.x;
    int n_threads = blockDim.x;

    // 1. 计算 sum(x^2), 每线程处理一部分
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += n_threads)
        local_sum += __half2float(x[i]) * __half2float(x[i]);

    // 2. 跨线程归约 (warp shuffle + shared memory)
    int lane = tid % 32;
    int warp = tid / 32;
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    if (lane == 0) s_reduce[warp] = local_sum;
    __syncthreads();

    if (warp == 0) {
        local_sum = (lane < (n_threads / 32)) ? s_reduce[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
        if (lane == 0) s_reduce[0] = local_sum;
    }
    __syncthreads();

    float rms = sqrtf(s_reduce[0] / (float)n + EPS);

    // 3. 归一化 + 缩放
    for (int i = tid; i < n; i += n_threads) {
        float xi = __half2float(x[i]);
        s_normed[i] = __float2half(xi / rms * __half2float(weight[i]));
    }
    __syncthreads();
}

// ============================================================
// GEMV: output[M] = weight[M,K] @ input[K]
// 每线程算 ≥1 个输出, 串行 dot product
// 简化实现 — 后续可优化为 tiled + warp reduce
// ============================================================
__device__ void gemv(const half* weight, const half* input, half* output, int M, int K) {
    int tid = threadIdx.x;
    int n_threads = blockDim.x;
    for (int m = tid; m < M; m += n_threads) {
        float sum = 0.0f;
        const half* wrow = weight + (long long)m * K;
        for (int k = 0; k < K; k++)
            sum += __half2float(wrow[k]) * __half2float(input[k]);
        output[m] = __float2half(sum);
    }
    __syncthreads();
}

// ============================================================
// RoPE (rotate_half convention, 匹配 HF Llama)
// 对 q 或 k 向量施加旋转位置编码
// vec: [NH_or_NK, HD] in shared memory
// cos/sin: [MAX_SEQ, HD/2] in global memory
// ============================================================
__device__ void apply_rope(half* vec, int n_heads, int position,
                           const float* cos_tbl, const float* sin_tbl) {
    int tid = threadIdx.x;
    const float* cos_row = cos_tbl + position * (HD / 2);
    const float* sin_row = sin_tbl + position * (HD / 2);

    for (int h = tid; h < n_heads; h += blockDim.x) {
        for (int i = 0; i < HD / 2; i++) {
            int idx1 = h * HD + i;
            int idx2 = h * HD + i + HD / 2;
            float x1 = __half2float(vec[idx1]);
            float x2 = __half2float(vec[idx2]);
            float c = cos_row[i];
            float s = sin_row[i];
            vec[idx1] = __float2half(x1 * c - x2 * s);
            vec[idx2] = __float2half(x1 * s + x2 * c);
        }
    }
    __syncthreads();
}

// ============================================================
// Attention (batch=1, with KV cache, GQA)
// Q: [NH, HD] in shared memory
// K_cache: [NL, NK, MAX_SEQ, HD] in global memory
// output: [NH * HD] = [H] in shared memory (s_attn)
// ============================================================
__device__ void attention(int layer, int seq_len,
                          const half* k_cache, const half* v_cache) {
    int tid = threadIdx.x;
    int n_threads = blockDim.x;
    float scale = 1.0f / sqrtf((float)HD);

    for (int h = 0; h < NH; h++) {
        int kv_head = h / (NH / NK);  // 0, 1, 2

        // 1. 计算 scores: Q_h · K_cache[seq] / sqrt(d)
        if (tid == 0) {
            float max_score = -1e30f;
            const half* q_h = s_q + h * HD;
            for (int pos = 0; pos < seq_len; pos++) {
                const half* k_p = k_cache + ((layer * NK + kv_head) * MAX_SEQ + pos) * HD;
                float score = 0.0f;
                for (int d = 0; d < HD; d++)
                    score += __half2float(q_h[d]) * __half2float(k_p[d]);
                score *= scale;
                s_scores[pos] = score;
                if (score > max_score) max_score = score;
            }

            // 2. Softmax
            float sum_exp = 0.0f;
            for (int pos = 0; pos < seq_len; pos++) {
                s_scores[pos] = expf(s_scores[pos] - max_score);
                sum_exp += s_scores[pos];
            }

            // 3. 加权求和 V
            for (int d = 0; d < HD; d++) {
                float out = 0.0f;
                for (int pos = 0; pos < seq_len; pos++) {
                    const half* v_p = v_cache + ((layer * NK + kv_head) * MAX_SEQ + pos) * HD;
                    out += s_scores[pos] * __half2float(v_p[d]);
                }
                s_attn[h * HD + d] = __float2half(out / sum_exp);
            }
        }
        __syncthreads();
    }
}

// ============================================================
// SiLU + element-wise multiply: out = silu(gate) * up
// silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
// ============================================================
__device__ void silu_mul(half* gate, const half* up, int n) {
    int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x) {
        float g = __half2float(gate[i]);
        float u = __half2float(up[i]);
        float sig = 1.0f / (1.0f + expf(-g));
        gate[i] = __float2half(g * sig * u);
    }
    __syncthreads();
}

// ============================================================
// 残差加: x = x + delta
// ============================================================
__device__ void residual_add(half* x, const half* delta, int n) {
    int tid = threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x)
        x[i] = __float2half(__half2float(x[i]) + __half2float(delta[i]));
    __syncthreads();
}

// ============================================================
// MegaKernel: 完整 SmolLM2-135M forward (batch=1, 单 token decode)
// ============================================================
__global__ void megakernel_forward(
    const half* __restrict__ q_w,       // [NL, H, H]
    const half* __restrict__ k_w,       // [NL, KV, H]
    const half* __restrict__ v_w,       // [NL, KV, H]
    const half* __restrict__ o_w,       // [NL, H, H]
    const half* __restrict__ gate_w,    // [NL, I, H]
    const half* __restrict__ up_w,      // [NL, I, H]
    const half* __restrict__ down_w,    // [NL, H, I]
    const half* __restrict__ norm_w,    // [NL, 2, H]
    const half* __restrict__ fnorm_w,   // [H]
    const half* __restrict__ lm_w,      // [VOCAB, H]
    const half* __restrict__ emb_w,    // [VOCAB, H]
    half* __restrict__ k_cache,         // [NL, NK, MAX_SEQ, HD]
    half* __restrict__ v_cache,         // [NL, NK, MAX_SEQ, HD]
    float* __restrict__ logits,         // [VOCAB]
    int token_id,
    int position,
    int seq_len,                       // position + 1
    const float* __restrict__ cos_tbl,  // [MAX_SEQ, HD/2]
    const float* __restrict__ sin_tbl   // [MAX_SEQ, HD/2]
) {
    int tid = threadIdx.x;

    // --- 1. 加载 token embedding 到 shared memory ---
    const half* emb = emb_w + (long long)token_id * H;
    for (int i = tid; i < H; i += blockDim.x)
        s_x[i] = emb[i];
    __syncthreads();

    // --- 2. 30 层 forward ---
    for (int layer = 0; layer < NL; layer++) {
        // === Pre-attention ===
        // RMSNorm (input_layernorm)
        rms_norm(s_x, norm_w + layer * 2 * H, H);  // s_normed = norm(s_x, iln)

        // QKV GEMV
        gemv(q_w + (long long)layer * H * H, s_normed, s_q, H, H);
        gemv(k_w + (long long)layer * KV * H, s_normed, s_k, KV, H);
        gemv(v_w + (long long)layer * KV * H, s_normed, s_v, KV, H);

        // RoPE on Q and K
        apply_rope(s_q, NH, position, cos_tbl, sin_tbl);
        apply_rope(s_k, NK, position, cos_tbl, sin_tbl);

        // 存 K, V 到 cache (每个线程写一个元素, tid < HD)
        if (tid < HD) {
            for (int h = 0; h < NK; h++) {
                int cache_idx = ((layer * NK + h) * MAX_SEQ + position) * HD;
                int vec_idx = h * HD;
                k_cache[cache_idx + tid] = s_k[vec_idx + tid];
                v_cache[cache_idx + tid] = s_v[vec_idx + tid];
            }
        }
        __syncthreads();

        // Attention (with KV cache)
        attention(layer, seq_len, k_cache, v_cache);

        // O GEMV + residual
        gemv(o_w + (long long)layer * H * H, s_attn, s_normed, H, H);
        residual_add(s_x, s_normed, H);

        // === Post-attention (MLP) ===
        // RMSNorm (post_attention_layernorm)
        rms_norm(s_x, norm_w + layer * 2 * H + H, H);

        // Gate + Up GEMV
        gemv(gate_w + (long long)layer * I * H, s_normed, s_mlp, I, H);
        gemv(up_w + (long long)layer * I * H, s_normed, s_up, I, H);

        // SiLU + mul: s_mlp = silu(s_mlp) * s_up
        silu_mul(s_mlp, s_up, I);

        // Down GEMV + residual
        gemv(down_w + (long long)layer * H * I, s_mlp, s_normed, H, I);
        residual_add(s_x, s_normed, H);
    }

    // --- 3. Final RMSNorm ---
    rms_norm(s_x, fnorm_w, H);

    // --- 4. lm_head GEMV → logits ---
    // output FP32 logits
    int n_threads = blockDim.x;
    for (int v = tid; v < VOCAB; v += n_threads) {
        float sum = 0.0f;
        const half* wrow = lm_w + (long long)v * H;
        for (int k = 0; k < H; k++)
            sum += __half2float(wrow[k]) * __half2float(s_normed[k]);
        logits[v] = sum;
    }
}

// ============================================================
// PyTorch binding
// ============================================================
void launch_megakernel(
    torch::Tensor q_w, torch::Tensor k_w, torch::Tensor v_w, torch::Tensor o_w,
    torch::Tensor gate_w, torch::Tensor up_w, torch::Tensor down_w,
    torch::Tensor norm_w, torch::Tensor fnorm_w, torch::Tensor lm_w,
    torch::Tensor emb_w,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor logits,
    int64_t token_id, int64_t position, int64_t seq_len,
    torch::Tensor cos_tbl, torch::Tensor sin_tbl
) {
    megakernel_forward<<<1, 1024>>>(
        (const half*)q_w.data_ptr<at::Half>(),
        (const half*)k_w.data_ptr<at::Half>(),
        (const half*)v_w.data_ptr<at::Half>(),
        (const half*)o_w.data_ptr<at::Half>(),
        (const half*)gate_w.data_ptr<at::Half>(),
        (const half*)up_w.data_ptr<at::Half>(),
        (const half*)down_w.data_ptr<at::Half>(),
        (const half*)norm_w.data_ptr<at::Half>(),
        (const half*)fnorm_w.data_ptr<at::Half>(),
        (const half*)lm_w.data_ptr<at::Half>(),
        (const half*)emb_w.data_ptr<at::Half>(),
        (half*)k_cache.data_ptr<at::Half>(),
        (half*)v_cache.data_ptr<at::Half>(),
        logits.data_ptr<float>(),
        (int)token_id, (int)position, (int)seq_len,
        cos_tbl.data_ptr<float>(),
        sin_tbl.data_ptr<float>()
    );
}

PYBIND11_MODULE(megakernel, m) {
    m.def("launch", &launch_megakernel, "SmolLM2-135M MegaKernel forward");
}
