/*
 * Exercise 1.8: CUTLASS INT8 GEMM + 全量用法总结
 * ===============================================
 *
 * CUTLASS 的核心设计: 模板参数即配置。
 * 换一个类型 → 换一条代码路径 (FP32 CUDA Core / FP16 Tensor Core / INT8 dp4a)。
 * 你不需要关心底层用了什么指令、什么 tiling 策略。
 *
 * === CUTLASS GEMM 通用模板 ===
 *
 *   cutlass::gemm::device::Gemm<
 *       ElementA,    LayoutA,    // A 矩阵: 类型 + 内存排布
 *       ElementB,    LayoutB,    // B 矩阵: 类型 + 内存排布
 *       ElementC,    LayoutC,    // C 矩阵: 类型 + 内存排布 (也是累加器类型)
 *       EpilogueOp = Default,    // 输出后处理 (bias/relu/gelu...)
 *       ...                      // 更多可选参数 (threadblock shape, warp tile...)
 *   >;
 *
 * === 支持的类型组合 ===
 *
 *   | A     | B     | Accum/C | 硬件路径         | 架构要求  |
 *   |-------|-------|---------|-----------------|----------|
 *   | float | float | float   | CUDA Core FMA   | 全部      |
 *   | half  | half  | float   | Tensor Core wmma| SM 7.0+  |
 *   | half  | half  | half    | Tensor Core wmma| SM 7.0+  |
 *   | int8  | int8  | int32   | Tensor Core dp4a| SM 6.1+  |
 *   | bf16  | bf16  | float   | Tensor Core wmma| SM 8.0+  |
 *   | tf32  | tf32  | float   | Tensor Core mma | SM 8.0+  |
 *   | fp8   | fp8   | float   | Tensor Core mma | SM 9.0+  |
 *
 * 我们的 T4 (SM 7.5): float ✓, half ✓, int8 ✓
 *
 * === 三步调用模式 ===
 *
 *   1. 定义类型:  using Gemm = cutlass::gemm::device::Gemm<...>;
 *   2. 构造参数:  Gemm::Arguments args({M,N,K}, {A,lda}, {B,ldb}, {C,ldc}, {D,ldd}, {alpha,beta});
 *   3. 执行:      cutlass::Status s = Gemm().run(args);  // 阻塞直到完成
 *
 * 三步走完, 和 cublasGemmEx 的调用体验一样, 但可以用 -arch=native 获得针对当前 GPU 最优的 kernel。
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

#define M 1024
#define N 1024
#define K 1024

// ============================================================
// 通用 GEMM 封装: 模板参数自动选硬件路径
// ============================================================
template<typename TA, typename TB, typename TC>
float run_and_time(
    const char *label,
    const TA *dA, int lda,
    const TB *dB, int ldb,
    TC *dC, int ldc,
    float alpha = 1, float beta = 0)
{
    // 所有 variant 共用同一个调用模式
    using Gemm = cutlass::gemm::device::Gemm<
        TA, cutlass::layout::RowMajor,
        TB, cutlass::layout::RowMajor,
        TC, cutlass::layout::RowMajor>;

    Gemm gemm_op;
    typename Gemm::Arguments args({M,N,K}, {dA,lda}, {dB,ldb}, {dC,ldc}, {dC,ldc},
                                   {alpha, beta});

    // 预热
    gemm_op(args);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 计时
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    cutlass::Status st = gemm_op(args);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));

    float ms; cudaEventElapsedTime(&ms, s, e);
    printf("%-20s  %7.2f ms  ", label, ms);

    if (st != cutlass::Status::kSuccess)
        printf("ERROR\n");
    else if (sizeof(TC) >= 4)
        printf("(%.1f TFLOPs)\n", (2.0*M*N*K)/(ms/1000.0)/1e12);
    else
        printf("(%.1f TOPS)\n", (2.0*M*N*K)/(ms/1000.0)/1e12);

    return ms;
}

// ============================================================
// CPU 验证 (FP32)
// ============================================================
void cpu_gemm_f32(const float *A, const float *B, float *C) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0;
            for (int p = 0; p < K; p++) s += A[i*K+p] * B[p*N+j];
            C[i*N+j] = s;
        }
}

// CPU 验证 (INT8 → INT32)
void cpu_gemm_i8(const int8_t *A, const int8_t *B, int32_t *C) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int32_t s = 0;
            for (int p = 0; p < K; p++) s += (int32_t)A[i*K+p] * (int32_t)B[p*N+j];
            C[i*N+j] = s;
        }
}

int main() {
    printf("=== Exercise 1.8: CUTLASS Multi-Precision GEMM ===\n");
    printf("M=%d N=%d K=%d\n\n", M, N, K);

    // ==== FP32 (CUDA Core) ====
    std::vector<float> hA_f32(M*K), hB_f32(K*N), hC_f32(M*N);
    for (int i = 0; i < M*K; i++) hA_f32[i] = (float)(rand()%100)/100.0f;
    for (int i = 0; i < K*N; i++) hB_f32[i] = (float)(rand()%100)/100.0f;

    float *dA_f32, *dB_f32, *dC_f32;
    CUDA_CHECK(cudaMalloc(&dA_f32, M*K*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB_f32, K*N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC_f32, M*N*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA_f32, hA_f32.data(), M*K*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_f32, hB_f32.data(), K*N*sizeof(float), cudaMemcpyHostToDevice));

    // ==== FP16 (Tensor Core wmma) ====
    std::vector<cutlass::half_t> hA_f16(M*K), hB_f16(K*N);
    for (int i = 0; i < M*K; i++) hA_f16[i] = cutlass::half_t(hA_f32[i]);
    for (int i = 0; i < K*N; i++) hB_f16[i] = cutlass::half_t(hB_f32[i]);
    float *dC_f16;

    cutlass::half_t *dA_f16, *dB_f16;
    CUDA_CHECK(cudaMalloc(&dA_f16, M*K*sizeof(cutlass::half_t)));
    CUDA_CHECK(cudaMalloc(&dB_f16, K*N*sizeof(cutlass::half_t)));
    CUDA_CHECK(cudaMalloc(&dC_f16, M*N*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA_f16, hA_f16.data(), M*K*sizeof(cutlass::half_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_f16, hB_f16.data(), K*N*sizeof(cutlass::half_t), cudaMemcpyHostToDevice));

    // ==== INT8 (Tensor Core dp4a) ====
    std::vector<int8_t> hA_i8(M*K), hB_i8(K*N);
    for (int i = 0; i < M*K; i++) hA_i8[i] = (int8_t)((hA_f32[i] - 0.5f) * 20); // scale to [-10,10]
    for (int i = 0; i < K*N; i++) hB_i8[i] = (int8_t)((hB_f32[i] - 0.5f) * 20);
    int32_t *dC_i8;
    int8_t *dA_i8, *dB_i8;

    CUDA_CHECK(cudaMalloc(&dA_i8, M*K*sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dB_i8, K*N*sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&dC_i8, M*N*sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(dA_i8, hA_i8.data(), M*K*sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB_i8, hB_i8.data(), K*N*sizeof(int8_t), cudaMemcpyHostToDevice));

    // ==== 跑起来 ====
    printf("Precision             Time       Throughput\n");
    printf("--------             ----       ----------\n");

    float t_fp32 = run_and_time<float, float, float>(
        "FP32 (CUDA Core)", dA_f32, M, dB_f32, K, dC_f32, M);

    float t_fp16 = run_and_time<cutlass::half_t, cutlass::half_t, float>(
        "FP16 (Tensor Core)", dA_f16, M, dB_f16, K, dC_f16, M);

    float t_i8  = run_and_time<int8_t, int8_t, int32_t>(
        "INT8 (dp4a)", dA_i8, M, dB_i8, K, dC_i8, M);

    printf("\n");
    printf("FP16 vs FP32: %.1fx\n", t_fp32 / t_fp16);
    printf("INT8 vs FP32: %.1fx\n", t_fp32 / t_i8);
    printf("INT8 vs FP16: %.1fx\n", t_fp16 / t_i8);

    // ==== 验证 ====
    printf("\n=== 验证 ===\n");

    CUDA_CHECK(cudaMemcpy(hC_f32.data(), dC_f32, M*N*sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> ref_f32(M*N);
    cpu_gemm_f32(hA_f32.data(), hB_f32.data(), ref_f32.data());
    float err_f32 = 0;
    for (int i = 0; i < M*N; i++) {
        float e = fabsf(hC_f32[i] - ref_f32[i]);
        if (e > err_f32) err_f32 = e;
    }
    printf("FP32 max error:  %e\n", err_f32);

    CUDA_CHECK(cudaMemcpy(hC_f32.data(), dC_f16, M*N*sizeof(float), cudaMemcpyDeviceToHost));
    float err_f16 = 0;
    for (int i = 0; i < M*N; i++) {
        float e = fabsf(hC_f32[i] - ref_f32[i]);
        if (e > err_f16) err_f16 = e;
    }
    printf("FP16 max error:  %e\n", err_f16);

    std::vector<int32_t> hC_i8(M*N), ref_i8(M*N);
    CUDA_CHECK(cudaMemcpy(hC_i8.data(), dC_i8, M*N*sizeof(int32_t), cudaMemcpyDeviceToHost));
    cpu_gemm_i8(hA_i8.data(), hB_i8.data(), ref_i8.data());
    int err_i8 = 0;
    for (int i = 0; i < M*N; i++)
        if (hC_i8[i] != ref_i8[i]) err_i8++;
    printf("INT8 errors:     %d / %d\n", err_i8, M*N);

    // ==== CUTLASS 用法总结 ====
    printf("\n=== CUTLASS 用法总结 ===\n");
    printf("\n");
    printf("三步模板调用模式:\n");
    printf("  1. using Gemm = cutlass::gemm::device::Gemm<A_type, A_layout, B_type, B_layout, C_type, C_layout>;\n");
    printf("  2. Gemm::Arguments args({M,N,K}, {dA,lda}, {dB,ldb}, {dC,ldc}, {dD,ldd}, {alpha,beta});\n");
    printf("  3. Gemm().run(args);  // 阻塞到 GPU 完成\n");
    printf("\n");
    printf("换个类型, CUTLASS 自动切换硬件路径:\n");
    printf("  float  → CUDA Core FMA\n");
    printf("  half   → Tensor Core wmma\n");
    printf("  int8   → Tensor Core dp4a\n");
    printf("  bf16   → Tensor Core wmma (Ampere+)\n");
    printf("  tf32   → Tensor Core mma (Ampere+)\n");
    printf("\n");
    printf("所有你在 1.2-1.6 里手写的东西 (tiling, shared mem, warp reduce,\n");
    printf("bank padding, double buffer, register blocking), CUTLASS 模板\n");
    printf("全部替你生成了。这就是为什么你只需要三行。\n");

    cudaFree(dA_f32);cudaFree(dB_f32);cudaFree(dC_f32);
    cudaFree(dA_f16);cudaFree(dB_f16);cudaFree(dC_f16);
    cudaFree(dA_i8);cudaFree(dB_i8);cudaFree(dC_i8);
    return 0;
}
