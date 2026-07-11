/*
 * Exercise 1.3: 分块矩阵乘法 — Shared Memory 的威力
 * ==================================================
 *
 * 核心思想:
 *   把 A 和 B 的小块搬到 on-chip shared memory,
 *   每个 block 的线程反复从 shared memory 读数据来计算,
 *   而不是反复从 global memory (400 cycle latency) 读取。
 *
 * 分块策略 (TILE_SIZE × TILE_SIZE):
 *   ┌───────────┐     ┌───────────┐
 *   │ A 的 tile  │  ×  │ B 的 tile  │  →  C 的部分贡献 (accumulate)
 *   └───────────┘     └───────────┘
 *      shared mem         shared mem
 *
 * 数据流:
 *   for (tile = 0; tile < K; tile += TILE_SIZE) {
 *     1. 把 A[tile] 从 global → shared (all threads cooperate)
 *     2. 把 B[tile] 从 global → shared
 *     3. __syncthreads()  ← 确保所有线程都搬完
 *     4. 从 shared 读取, 做乘加 (on-chip, ~5 cycle vs ~400 global)
 *     5. __syncthreads()  ← 确保所有线程都用完, 才能覆写 shared
 *   }
 *
 * 关键:
 *   - __syncthreads() 是 block 级别的 barrier, 不能少
 *   - shared memory 大小有限 (T4=48KB per SM, 可配置)
 *   - TILE_SIZE 的选择: 越大, 复用越多, 但占用 shared memory 越多
 *     (一个 SM 能驻留的 block 数 = occupancy 会下降)
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

#define M 2048
#define N 2048
#define K 1024
#define TILE_SIZE 16  // 16x16 tile = 256 floats = 1KB per tile
                       // 2 tiles = 2KB shared mem per block
                       // T4: 48KB per SM → 可驻留多个 blocks

// ============================================================
// 分块矩阵乘
// ============================================================
__global__ void matmul_tiled(const float *A, const float *B, float *C,
                              int m, int n, int k) {
    // 当前 thread 计算的 C 元素位置
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    // Shared memory tiles
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    float sum = 0.0f;

    // 沿 K 维度滑动 tile
    for (int t = 0; t < k; t += TILE_SIZE) {
        // --- Step 1: 协作加载 A tile (global → shared) ---
        // 每个 thread 加载一个元素 (如果 row/col 越界则填 0)
        if (row < m && (t + threadIdx.x) < k)
            As[threadIdx.y][threadIdx.x] = A[row * k + (t + threadIdx.x)];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        // --- Step 2: 协作加载 B tile ---
        if ((t + threadIdx.y) < k && col < n)
            Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * n + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        // --- Step 3: block 级同步 → 确保 tile 完全加载 ---
        __syncthreads();

        // --- Step 4: 从 shared memory 计算 (on-chip, fast!) ---
        for (int i = 0; i < TILE_SIZE; i++) {
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }

        // --- Step 5: sync → 确保所有 thread 用完 shared, 才能覆写 ---
        __syncthreads();
    }

    if (row < m && col < n)
        C[row * n + col] = sum;
}

// ============================================================
// 朴素版 (ex 1.2 的 kernel, 用于对比)
// ============================================================
__global__ void matmul_naive(const float *A, const float *B, float *C,
                              int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; i++)
            sum += A[row * k + i] * B[i * n + col];
        C[row * n + col] = sum;
    }
}

void matmul_cpu(const float *A, const float *B, float *C, int m, int n, int k) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int p = 0; p < k; p++)
                s += A[i * k + p] * B[p * n + j];
            C[i * n + j] = s;
        }
}

float run_kernel(void (*kernel)(const float*, const float*, float*, int,int,int),
                  dim3 blocks, dim3 threads,
                  const float *d_A, const float *d_B, float *d_C) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    kernel<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

int main() {
    printf("=== Exercise 1.3: Tiled Matrix Multiply ===\n");
    printf("A[%d,%d] × B[%d,%d], Tile = %d×%d\n\n", M, K, K, N, TILE_SIZE, TILE_SIZE);

    // Allocate
    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);
    float *h_A = (float*)malloc(bytes_A);
    float *h_B = (float*)malloc(bytes_B);
    float *h_C = (float*)malloc(bytes_C);
    for (int i = 0; i < M * K; i++) h_A[i] = (float)(rand() % 100) / 100.0f;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)(rand() % 100) / 100.0f;

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));

    // ---- Naive ----
    dim3 naive_threads(16, 16);
    dim3 naive_blocks((N + 15) / 16, (M + 15) / 16);
    matmul_naive<<<naive_blocks, naive_threads>>>(d_A, d_B, d_C, M, N, K);  // warmup
    float naive_ms = run_kernel(matmul_naive, naive_blocks, naive_threads, d_A, d_B, d_C);
    double naive_gflops = (2.0 * M * N * K) / (naive_ms / 1000.0) / 1e9;

    printf("Naive:  %.2f ms  (%.1f GFLOPs)\n", naive_ms, naive_gflops);

    // ---- Tiled ----
    dim3 tiled_threads(TILE_SIZE, TILE_SIZE);
    dim3 tiled_blocks((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    matmul_tiled<<<tiled_blocks, tiled_threads>>>(d_A, d_B, d_C, M, N, K);  // warmup
    float tiled_ms = run_kernel(matmul_tiled, tiled_blocks, tiled_threads, d_A, d_B, d_C);
    double tiled_gflops = (2.0 * M * N * K) / (tiled_ms / 1000.0) / 1e9;

    printf("Tiled:  %.2f ms  (%.1f GFLOPs)\n", tiled_ms, tiled_gflops);
    printf("Speedup: %.1fx\n\n", naive_ms / tiled_ms);

    // Verify
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    float *h_ref = (float*)malloc(bytes_C);
    matmul_cpu(h_A, h_B, h_ref, M, N, K);
    for (int i = 0; i < M * N; i++) {
        float e = fabsf(h_C[i] - h_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("Max error vs CPU: %e\n\n", max_err);

    // Analysis
    printf("=== 分析 ===\n");
    printf("Naive: 每个 C 元素从 global memory 读 2*K=%d 个 float\n", 2*K);
    printf("Tiled: 每个 C 元素从 global memory 读 %.0f 个 float\n",
           2.0 * K / TILE_SIZE);
    printf("       (每个 tile 里的数据被 TILE_SIZE 个 thread 复用)\n");
    printf("\nGlobal memory 访问量减少: %.0fx\n", 1.0 * K / (K / TILE_SIZE));
    printf("\nShared memory 使用: %.1f KB per block\n",
           2.0 * TILE_SIZE * TILE_SIZE * sizeof(float) / 1024);
    printf("T4 shared mem per SM: 48 KB (可配置为更多)\n");

    // Cleanup
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C); free(h_ref);
    return 0;
}
