/*
 * Exercise 1.2: 朴素矩阵乘法 — 为什么 GPU 也会慢
 * ==============================================
 *
 * C[M,N] = A[M,K] × B[K,N]
 *
 * 朴素实现: 每个 thread 算 C 的一个元素
 *   - 从 global memory 读 A 的一行 (K 个元素)
 *   - 从 global memory 读 B 的一列 (K 个元素)
 *   - 加起来
 *
 * 问题: 每个元素需要 2*K 次 global memory 读, K=512 时就是 1024 次
 *       global memory latency ~400 cycles, 而乘法只要 ~4 cycles
 *       → 99% 的时间在等内存 (memory-bound)
 *
 * 这就是为什么需要 shared memory (ex 1.3) —— 把数据搬到 on-chip 后再复用
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>

#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// 矩阵维度 (让 M,N 足够小, 跑得快; K 足够大, 看出 memory bottleneck)
#define M 2048
#define N 2048
#define K 1024

// ============================================================
// 朴素矩阵乘 kernel
// ============================================================
__global__ void matmul_naive(const float *A, const float *B, float *C,
                              int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            // A[row,i]: row 不同时不连续 → 可能不 coalesced
            // B[i,col]: 连续线程访问连续地址 → coalesced
            sum += A[row * k + i] * B[i * n + col];
        }
        C[row * n + col] = sum;
    }
}

// ============================================================
// CPU 参考
// ============================================================
void matmul_cpu(const float *A, const float *B, float *C, int m, int n, int k) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int p = 0; p < k; p++)
                s += A[i * k + p] * B[p * n + j];
            C[i * n + j] = s;
        }
}

double wall_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main() {
    printf("=== Exercise 1.2: Naive Matrix Multiply ===\n");
    printf("Dimensions: A[%d,%d] × B[%d,%d] = C[%d,%d]\n", M, K, K, N, M, N);
    printf("Total FLOPs: %.1f GFLOPs\n", 2.0 * M * N * K / 1e9);

    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    // Allocate host
    float *h_A = (float*)malloc(bytes_A);
    float *h_B = (float*)malloc(bytes_B);
    float *h_C = (float*)malloc(bytes_C);
    float *h_ref = (float*)malloc(bytes_C);

    // Initialize
    for (int i = 0; i < M * K; i++) h_A[i] = (float)(rand() % 100) / 100.0f;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)(rand() % 100) / 100.0f;

    // Allocate device
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));

    // Kernel config
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);

    printf("\nLaunch: %d x %d blocks, %d x %d threads\n",
           blocks.x, blocks.y, threads.x, threads.y);

    // Warmup
    matmul_naive<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    matmul_naive<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    double gflops = (2.0 * M * N * K) / (ms / 1000.0) / 1e9;

    printf("GPU time: %.2f ms  (%.1f GFLOPs)\n", ms, gflops);

    // Verify
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));
    double t0 = wall_time();
    matmul_cpu(h_A, h_B, h_ref, M, N, K);
    double t1 = wall_time();

    float max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float e = fabsf(h_C[i] - h_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("Max error vs CPU: %e\n", max_err);

    printf("\nCPU time: %.1f ms (single-threaded)\n", (t1 - t0) * 1000);

    // Analysis
    printf("\n=== 分析 ===\n");
    printf("T4 theoretical peak: 8100 GFLOPs (fp32)\n");
    printf("We achieved: %.1f GFLOPs — only %.1f%% of peak!\n",
           gflops, gflops / 81.0 * 100);
    printf("\nWhy so slow?\n");
    printf("  每个 C 元素需要 2*K = %d 次 global memory 读取\n", 2 * K);
    printf("  T4 global memory bandwidth: ~320 GB/s\n");
    printf("  理论memory-bound上限: ~80 GFLOPs for this matrix size\n");
    printf("  我们没到上限是因为 A 的访问不 coalesced + 没有 shared memory\n");
    printf("\n  → Exercise 1.3 会用 shared memory 分块来解决这个问题\n");

    // Cleanup
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C); free(h_ref);
    return 0;
}
