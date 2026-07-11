/*
 * Exercise 1.1: 向量加法 — CUDA 线程模型入门
 * ===========================================
 *
 * 问题: 两个长度为 N 的向量 C = A + B, 怎么让几千个 GPU 线程同时算?
 *
 * 线程模型:
 *   gridDim    = 网格中有多少个 block
 *   blockDim   = 每个 block 有多少个 thread
 *   blockIdx.x = 当前 block 在 grid 中的索引 (0 ~ gridDim-1)
 *   threadIdx.x = 当前 thread 在 block 中的索引 (0 ~ blockDim-1)
 *
 * 全局 ID 计算公式 (1D):
 *   tid = blockIdx.x * blockDim.x + threadIdx.x
 *
 * 关键理解:
 *   - block 内线程共享 shared memory, 通过 __syncthreads() 同步
 *   - 不同 block 之间无法同步, 执行顺序不确定
 *   - warp (32线程) 是硬件调度/执行的基本单位, lockstep
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define N (1 << 24)  // 16M elements
#define THREADS_PER_BLOCK 256

// 错误检查
#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// ============================================================
// Kernel 1: 朴素版 (每个 thread 算一个元素)
// ============================================================
__global__ void vec_add_naive(const float *a, const float *b, float *c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}

// ============================================================
// Kernel 2: grid-stride loop (推荐写法)
//
// 问题: 如果 N > gridDim * blockDim, 多余的元素谁算?
// 解法: 每个 thread 跳着算多个元素 (stride = gridDim * blockDim)
//
// 为什么这是推荐写法:
//   - 不依赖总线程数, 任何 N 都能跑
//   - 线程数调优不改变正确性, 只改性能
//   - 避免 "线程不够" 的 corner case
// ============================================================
__global__ void vec_add_grid_stride(const float *a, const float *b, float *c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        c[i] = a[i] + b[i];
    }
}

// ============================================================
// CPU 参考实现
// ============================================================
void vec_add_cpu(const float *a, const float *b, float *c, int n) {
    for (int i = 0; i < n; i++)
        c[i] = a[i] + b[i];
}

// ============================================================
// 计时工具
// ============================================================
float millis(cudaEvent_t start, cudaEvent_t stop) {
    float elapsed;
    cudaEventElapsedTime(&elapsed, start, stop);
    return elapsed;
}

int main() {
    printf("=== Exercise 1.1: Vector Add ===\n");
    printf("Elements: %d (%.0f MB per vector)\n\n", N, N * sizeof(float) / 1e6);

    // 分配 host 内存
    float *h_a = (float*)malloc(N * sizeof(float));
    float *h_b = (float*)malloc(N * sizeof(float));
    float *h_c = (float*)malloc(N * sizeof(float));
    float *h_ref = (float*)malloc(N * sizeof(float));

    // 初始化
    for (int i = 0; i < N; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    // 分配 device 内存
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, N * sizeof(float)));

    // 拷贝到 device
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // ---- 启动 kernel 1: 朴素版 ----
    // grid: (N + THREADS-1) / THREADS 个 block, 确保至少 N 个线程
    int blocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    printf("Kernel 1 (naive):    %d blocks x %d threads = %d total threads\n",
           blocks, THREADS_PER_BLOCK, blocks * THREADS_PER_BLOCK);

    CUDA_CHECK(cudaEventRecord(start));
    vec_add_naive<<<blocks, THREADS_PER_BLOCK>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    printf("  GPU time: %.3f ms\n", millis(start, stop));

    // 验证
    CUDA_CHECK(cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost));
    int errors = 0;
    for (int i = 0; i < N; i++)
        if (fabsf(h_c[i] - 3.0f) > 0.001f) errors++;
    printf("  Errors: %d\n", errors);

    // ---- 启动 kernel 2: grid-stride ----
    // 故意少启动线程, 演示 grid-stride 的正确性
    int few_blocks = 128;
    printf("\nKernel 2 (grid-stride): %d blocks x %d threads = %d total threads\n",
           few_blocks, THREADS_PER_BLOCK, few_blocks * THREADS_PER_BLOCK);
    printf("  (线程数远小于 N=%d, grid-stride loop 自动覆盖)\n", N);

    CUDA_CHECK(cudaEventRecord(start));
    vec_add_grid_stride<<<few_blocks, THREADS_PER_BLOCK>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    printf("  GPU time: %.3f ms\n", millis(start, stop));

    // 验证
    CUDA_CHECK(cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost));
    errors = 0;
    for (int i = 0; i < N; i++)
        if (fabsf(h_c[i] - 3.0f) > 0.001f) errors++;
    printf("  Errors: %d\n", errors);

    // ---- CPU 对照 ----
    cudaEventRecord(start);
    vec_add_cpu(h_a, h_b, h_ref, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    printf("\nCPU time: %.3f ms\n", millis(start, stop));

    // ---- 分析 ----
    printf("\n=== 关键理解 ===\n");
    printf("1. gridDim=%d, blockDim=%d\n", blocks, THREADS_PER_BLOCK);
    printf("2. tid = blockIdx.x * blockDim.x + threadIdx.x\n");
    printf("3. grid-stride loop: for(i=tid; i<n; i+=total_threads)\n");
    printf("4. 每个 warp 32 个线程以 lockstep 执行同一条指令\n");
    printf("5. 这个 kernel 是 memory-bound (几乎全是访存, 无计算)\n");
    printf("   T4 带宽 ~320 GB/s, 理论最小时间: %.1f ms\n",
           3.0f * N * sizeof(float) / 320e9 * 1000);

    // 清理
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c); free(h_ref);
    return 0;
}
