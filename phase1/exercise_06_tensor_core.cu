/*
 * Exercise 1.6: Tensor Core — 一条指令算 4096 次 FMA
 * ===================================================
 *
 * T4 的 Tensor Core 是专门为矩阵乘设计的电路。
 * 一个 warp (32 线程) 协作执行一条 wmma (warp matrix multiply-accumulate):
 *
 *   C[16][16] += A[16][16] × B[16][16]     (FP16 输入, FP32 累加)
 *
 *   4096 次 FMA = 1 条指令 ≈ 4 cycles  ← vs CUDA Core 需要 ~100 cycles
 *
 * 关键概念:
 *   fragment — 一个 warp 内的寄存器分布, 每个线程持有一部分矩阵元素
 *   你不需要关心"哪个线程持有哪些元素" — 硬件通过 wmma API 自动管理
 *
 * T4 (SM 7.5) 支持的 wmma 配置:
 *   - 16×16×16 FP16 → FP32 accumulate
 *   - 8×32×16 INT8 → INT32 accumulate
 *   - 不支持 FP64, 不支持 TF32 (那是 Ampere+)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>     // half 类型
#include <mma.h>            // wmma API
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// 用一个 warp 算一个 16×16 的输出 tile
// Grid: (N/16, M/16) blocks, 每个 block 只有一个 warp
#define WARP_SIZE     32
#define WMMA_M        16
#define WMMA_N        16
#define WMMA_K        16

// 矩阵维度 (16 的倍数, 适配 wmma tile)
#define M 1024
#define N 1024
#define K 1024

using namespace nvcuda;

// ============================================================
// Tensor Core wmma GEMM
// ============================================================
__global__ void gemm_wmma(const half *A, const half *B, float *C,
                          int m, int n, int k) {
    // 一个 block = 一个 warp, 负责 C 的一个 16×16 tile
    int warp_m = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    int warp_n = blockIdx.y;

    int c_row = warp_m * WMMA_M;
    int c_col = warp_n * WMMA_N;

    // 声明 fragment — 每个线程持有一部分矩阵元素
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // 累加器清零
    wmma::fill_fragment(c_frag, 0.0f);

    // 沿 K 维度滑动
    for (int kk = 0; kk < k; kk += WMMA_K) {
        // 从 global memory 加载 A tile (FP16, row-major)
        wmma::load_matrix_sync(a_frag, A + c_row * k + kk, k);
        // 从 global memory 加载 B tile (FP16, col-major)
        wmma::load_matrix_sync(b_frag, B + kk, n);

        // ⚡ 一条指令: 16×16×16 = 4096 FMA
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // 写回 C (FP32)
    wmma::store_matrix_sync(C + c_row * n + c_col, c_frag, n, wmma::mem_row_major);
}

// ============================================================
// CUDA Core GEMM (float, 用于对比)
// ============================================================
#define TILE_SIZE 16
__global__ void gemm_cuda_core_tiled(const float *A, const float *B, float *C,
                                      int m, int n, int k) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < k; t += TILE_SIZE) {
        if (row < m && (t + threadIdx.x) < k)
            As[threadIdx.y][threadIdx.x] = A[row * k + (t + threadIdx.x)];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        if ((t + threadIdx.y) < k && col < n)
            Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * n + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();
        for (int i = 0; i < TILE_SIZE; i++)
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }
    if (row < m && col < n) C[row * n + col] = sum;
}

// ============================================================
// CPU 参考 (FP32)
// ============================================================
void matmul_cpu_f32(const float *A, const float *B, float *C, int m, int n, int k) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int p = 0; p < k; p++)
                s += A[i * k + p] * B[p * n + j];
            C[i * n + j] = s;
        }
}

int main() {
    printf("=== Exercise 1.6: Tensor Core wmma GEMM ===\n");
    printf("M=%d N=%d K=%d\n\n", M, N, K);

    // ---- 准备数据 (FP16 for Tensor Core, FP32 for CUDA Core) ----
    size_t bytes_f16 = M * K * sizeof(half);
    size_t bytes_f32 = M * K * sizeof(float);

    half *h_A_f16 = (half*)malloc(bytes_f16);
    half *h_B_f16 = (half*)malloc(K * N * sizeof(half));
    float *h_C_f32 = (float*)malloc(M * N * sizeof(float));
    float *h_A_f32 = (float*)malloc(bytes_f32);
    float *h_B_f32 = (float*)malloc(K * N * sizeof(float));
    float *h_C_ref = (float*)malloc(M * N * sizeof(float));

    for (int i = 0; i < M * K; i++) {
        float v = (float)(rand() % 100) / 100.0f;
        h_A_f16[i] = __float2half(v);
        h_A_f32[i] = v;
    }
    for (int i = 0; i < K * N; i++) {
        float v = (float)(rand() % 100) / 100.0f;
        h_B_f16[i] = __float2half(v);
        h_B_f32[i] = v;
    }

    // ---- Tensor Core: 分配 device + 运行 ----
    half *d_A_f16, *d_B_f16;
    float *d_C_tc;
    CUDA_CHECK(cudaMalloc(&d_A_f16, bytes_f16));
    CUDA_CHECK(cudaMalloc(&d_B_f16, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C_tc, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A_f16, h_A_f16, bytes_f16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_f16, h_B_f16, K * N * sizeof(half), cudaMemcpyHostToDevice));

    // wmma: 一个 warp 算一个 16×16 output tile
    // 需要 M/16 × N/16 个 warp = 64×64 = 4096
    dim3 tc_blocks(N / WMMA_N, M / WMMA_M);  // 64 × 64
    dim3 tc_threads(WARP_SIZE);

    printf("Tensor Core grid: %d x %d blocks, %d threads\n",
           tc_blocks.x, tc_blocks.y, tc_threads.x);

    // Warmup
    gemm_wmma<<<tc_blocks, tc_threads>>>(d_A_f16, d_B_f16, d_C_tc, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    gemm_wmma<<<tc_blocks, tc_threads>>>(d_A_f16, d_B_f16, d_C_tc, M, N, K);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float tc_ms;
    cudaEventElapsedTime(&tc_ms, s, e);

    double tc_gflops = (2.0 * M * N * K) / (tc_ms / 1000.0) / 1e9;
    printf("Tensor Core (FP16): %.2f ms  (%.1f TFLOPs)\n", tc_ms, tc_gflops / 1000.0);

    // ---- CUDA Core: 对比 ----
    float *d_A_f32, *d_B_f32, *d_C_cc;
    CUDA_CHECK(cudaMalloc(&d_A_f32, bytes_f32));
    CUDA_CHECK(cudaMalloc(&d_B_f32, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_cc, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A_f32, h_A_f32, bytes_f32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_f32, h_B_f32, K * N * sizeof(float), cudaMemcpyHostToDevice));

    dim3 cc_threads(TILE_SIZE, TILE_SIZE);
    dim3 cc_blocks((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

    gemm_cuda_core_tiled<<<cc_blocks, cc_threads>>>(d_A_f32, d_B_f32, d_C_cc, M, N, K);
    CUDA_CHECK(cudaEventRecord(s));
    gemm_cuda_core_tiled<<<cc_blocks, cc_threads>>>(d_A_f32, d_B_f32, d_C_cc, M, N, K);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float cc_ms;
    cudaEventElapsedTime(&cc_ms, s, e);

    double cc_gflops = (2.0 * M * N * K) / (cc_ms / 1000.0) / 1e9;
    printf("CUDA Core (FP32):  %.2f ms  (%.1f GFLOPs)\n", cc_ms, cc_gflops);
    printf("Tensor Core vs CUDA Core: %.1fx\n\n", cc_ms / tc_ms);

    // ---- 验证 ----
    CUDA_CHECK(cudaMemcpy(h_C_f32, d_C_tc, M * N * sizeof(float), cudaMemcpyDeviceToHost));
    matmul_cpu_f32(h_A_f32, h_B_f32, h_C_ref, M, N, K);

    float max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        // FP16 精度有限, 允许 0.01 的误差
        float e = fabsf(h_C_f32[i] - h_C_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("Max error (FP16 vs FP32 ref): %f\n", max_err);

    // ---- 分析 ----
    printf("\n=== 分析 ===\n");
    printf("Tensor Core 一条 wmma::mma_sync 算了 16×16×16 = 4096 次 FMA\n");
    printf("vs CUDA Core 一条 FFMA 算 1 次 FMA\n");
    printf("4096:1 的指令效率, 加上 FP16 翻倍的内存带宽\n");
    printf("T4 Tensor Core 峰值: 65 TFLOPS (FP16), 我们跑出: %.1f TFLOPS\n", tc_gflops / 1000.0);
    printf("T4 CUDA Core 峰值:   8.1 TFLOPS (FP32)\n");

    // Cleanup
    cudaFree(d_A_f16); cudaFree(d_B_f16); cudaFree(d_C_tc);
    cudaFree(d_A_f32); cudaFree(d_B_f32); cudaFree(d_C_cc);
    free(h_A_f16); free(h_B_f16); free(h_C_f32); free(h_A_f32); free(h_B_f32); free(h_C_ref);
    return 0;
}
