/*
 * Exercise 1.7: CUTLASS GEMM — 一行配置, 接近峰值
 * ================================================
 *
 * CUTLASS 是 NVIDIA 官方开源的 CUDA C++ 模板库,
 * 把 GEMM 的所有优化 (tiling, shared mem, double buffer, warp-level MMA, bank padding)
 * 全部封装在 C++ 模板参数里。你只需要声明配置, 编译器替你生成优化后的 kernel。
 *
 * 这就是"一行配置"的含义:
 *   using Gemm = cutlass::gemm::device::Gemm<half_t, RowMajor, half_t, RowMajor, float, RowMajor>;
 *
 * 背后: 数千行模板展开 → 寄存器分块 → shared memory padding → warp tiling → Tensor Core wmma
 *
 * 对比:
 *   我们手写的 1.3:  16 ms, 512 GFLOPs  (TILE_SIZE=16, 无寄存器分块)
 *   我们手写的 1.6:   1.5 ms, 1.4 TFLOPs (wmma, 但 occupancy 极低)
 *   CUTLASS:          ? ms,   ? TFLOPs   (全部优化)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <vector>

#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// CUTLASS 头文件
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/half.h"

// M=N=K=2048, 让计算量大一点以展示性能差异
#define M 1024
#define N 1024
#define K 1024

// ============================================================
// CUTLASS FP16 GEMM — 核心只有这段配置
// ============================================================
cudaError_t cutlass_gemm_fp16(
    int m, int n, int k,
    const cutlass::half_t *A, int lda,
    const cutlass::half_t *B, int ldb,
    float *C, int ldc)
{
    // 配置: FP16 输入, FP32 累加, RowMajor 布局
    // T4 上默认走 Tensor Core (wmma)
    using Gemm = cutlass::gemm::device::Gemm<
        cutlass::half_t,                    // ElementA (FP16)
        cutlass::layout::RowMajor,          // LayoutA
        cutlass::half_t,                    // ElementB (FP16)
        cutlass::layout::RowMajor,          // LayoutB
        float,                              // ElementC (FP32 accumulate)
        cutlass::layout::RowMajor           // LayoutC
    >;

    Gemm gemm_op;

    typename Gemm::Arguments args(
        {m, n, k},            // GEMM problem size
        {A, lda},             // A matrix
        {B, ldb},             // B matrix
        {C, ldc},             // C matrix (input, for beta*C)
        {C, ldc},             // D matrix (output)
        {1.0f, 0.0f}          // alpha=1, beta=0
    );

    cutlass::Status status = gemm_op(args);

    if (status != cutlass::Status::kSuccess)
        return cudaErrorUnknown;
    return cudaSuccess;
}

// ============================================================
// CUDA Core 朴素 GEMM (FP32, 用于对比)
// ============================================================
#define TILE 16
__global__ void gemm_cuda_core(const float *A, const float *B, float *C,
                                int m, int n, int k) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0;
    for (int t = 0; t < k; t += TILE) {
        As[threadIdx.y][threadIdx.x] = (row < m && t+threadIdx.x < k) ? A[row*k+t+threadIdx.x] : 0;
        Bs[threadIdx.y][threadIdx.x] = (t+threadIdx.y < k && col < n) ? B[(t+threadIdx.y)*n+col] : 0;
        __syncthreads();
        for (int i = 0; i < TILE; i++) sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }
    if (row < m && col < n) C[row*n+col] = sum;
}

void cpu_gemm_f32(const float *A, const float *B, float *C, int m, int n, int k) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int p = 0; p < k; p++) s += A[i*k+p] * B[p*n+j];
            C[i*n+j] = s;
        }
}

int main() {
    printf("=== Exercise 1.7: CUTLASS GEMM ===\n");
    printf("M=%d N=%d K=%d\n", M, N, K);
    printf("Total: %.1f GFLOPs\n\n", 2.0*M*N*K/1e9);

    // ---- CUTLASS FP16 ----
    size_t bytes_f16_A = M * K * sizeof(cutlass::half_t);
    size_t bytes_f16_B = K * N * sizeof(cutlass::half_t);
    size_t bytes_C = M * N * sizeof(float);

    std::vector<float> h_A_f32(M*K), h_B_f32(K*N), h_C(M*N), h_C_ref(M*N);
    std::vector<cutlass::half_t> h_A_f16(M*K), h_B_f16(K*N);

    for (int i = 0; i < M*K; i++) {
        h_A_f32[i] = (float)(rand()%100) / 100.0f;
        h_A_f16[i] = cutlass::half_t(h_A_f32[i]);
    }
    for (int i = 0; i < K*N; i++) {
        h_B_f32[i] = (float)(rand()%100) / 100.0f;
        h_B_f16[i] = cutlass::half_t(h_B_f32[i]);
    }

    cutlass::half_t *d_A_f16, *d_B_f16;
    float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A_f16, bytes_f16_A));
    CUDA_CHECK(cudaMalloc(&d_B_f16, bytes_f16_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A_f16, h_A_f16.data(), bytes_f16_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_f16, h_B_f16.data(), bytes_f16_B, cudaMemcpyHostToDevice));

    // Warmup
    cutlass_gemm_fp16(M, N, K, d_A_f16, M, d_B_f16, K, d_C, M);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    cutlass_gemm_fp16(M, N, K, d_A_f16, M, d_B_f16, K, d_C, M);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float cutlass_ms; cudaEventElapsedTime(&cutlass_ms, s, e);
    double cutlass_tflops = (2.0*M*N*K)/(cutlass_ms/1000.0)/1e12;

    printf("CUTLASS (FP16):  %.2f ms  (%.2f TFLOPs)\n", cutlass_ms, cutlass_tflops);

    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    // ---- CUDA Core (FP32) 对比 ----
    float *d_A_f32, *d_B_f32, *d_C_cc;
    CUDA_CHECK(cudaMalloc(&d_A_f32, M*K*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B_f32, K*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_cc, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A_f32, h_A_f32.data(), M*K*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_f32, h_B_f32.data(), K*N*sizeof(float), cudaMemcpyHostToDevice));

    dim3 t(TILE, TILE), b((N+TILE-1)/TILE, (M+TILE-1)/TILE);
    gemm_cuda_core<<<b, t>>>(d_A_f32, d_B_f32, d_C_cc, M, N, K);  // warmup
    CUDA_CHECK(cudaEventRecord(s));
    gemm_cuda_core<<<b, t>>>(d_A_f32, d_B_f32, d_C_cc, M, N, K);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float cc_ms; cudaEventElapsedTime(&cc_ms, s, e);
    double cc_gflops = (2.0*M*N*K)/(cc_ms/1000.0)/1e9;

    printf("CUDA Core (FP32): %.2f ms  (%.1f GFLOPs)\n", cc_ms, cc_gflops);
    printf("CUTLASS vs CUDA Core: %.1fx\n\n", cc_ms/cutlass_ms);

    // ---- 验证 ----
    cpu_gemm_f32(h_A_f32.data(), h_B_f32.data(), h_C_ref.data(), M, N, K);
    float max_err = 0;
    for (int i = 0; i < M*N; i++) {
        float e = fabsf(h_C[i] - h_C_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("Max error (FP16 vs FP32 ref): %f\n", max_err);

    // ---- 分析 ----
    printf("\n=== 对比汇总 ===\n");
    printf("1.2 Naive CUDA Core:      300 GFLOPs\n");
    printf("1.3 Tiled CUDA Core:      500 GFLOPs\n");
    printf("1.6 手写 wmma (低 occupancy): 1.4 TFLOPs\n");
    printf("1.7 CUTLASS:              %.1f TFLOPs\n", cutlass_tflops);

    printf("\nCUTLASS 的优势: 一行模板声明, 编译器展开所有:\n");
    printf("  - 寄存器分块 (register blocking)\n");
    printf("  - 双缓冲 shared memory\n");
    printf("  - Bank conflict padding (自动 33 步长)\n");
    printf("  - Warp-level MMA via wmma\n");
    printf("  - Occupancy 自动调优\n");

    cudaFree(d_A_f16); cudaFree(d_B_f16); cudaFree(d_C);
    cudaFree(d_A_f32); cudaFree(d_B_f32); cudaFree(d_C_cc);
    return 0;
}
