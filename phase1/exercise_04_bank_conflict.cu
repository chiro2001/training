/*
 * Exercise 1.4: Shared Memory Bank Conflict
 * =========================================
 *
 * Shared memory 分为 32 个 bank (每个 bank 4 bytes 宽)
 *
 *    Bank 0: word 0, word 32, word 64, ...
 *    Bank 1: word 1, word 33, word 65, ...
 *    ...
 *    Bank 31: word 31, word 63, ...
 *
 * 当一个 warp 的多个 thread 访问同一 bank 的不同地址时:
 *   → bank conflict: 访问串行化, 性能下降
 *
 * 场景:
 *   TILE_SIZE=32 的矩阵, 按列访问 Bs[i][threadIdx.x]:
 *     thread 0 → Bank 0
 *     thread 1 → Bank 1    (stride=1 → 无冲突!)
 *     ...
 *
 *   但如果按行访问 Bs[threadIdx.x][i]:
 *     thread 0 → Bs[0][i] = 地址偏移 0*32 + i → Bank i
 *     thread 1 → Bs[1][i] = 地址偏移 1*32 + i → Bank i  (冲突!)
 *     thread 2 → Bs[2][i] = 地址偏移 2*32 + i → Bank i  (冲突!)
 *     → 32-way bank conflict! 慢 32 倍!
 *
 * 解决方法: padding — 把每一行末尾加一列。
 *   Bs[32][33] 代替 Bs[32][32], 这样每行偏移不是 32 的倍数,
 *   访问分散到不同 bank。
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

#define WARP_SIZE 32
#define ITERS 100000

// ============================================================
// Kernel A: 32-way bank conflict
//   每个 thread 访问同一个 bank 的不同行
//   shared[stride * threadIdx.x] → stride=32 → 全到 bank 0
// ============================================================
__global__ void bank_conflict_32way(float *output) {
    __shared__ float shared[WARP_SIZE * WARP_SIZE];  // 32x32 = 1024 floats

    int tid = threadIdx.x;
    float sum = 0.0f;

    // 冲突模式: 所有 thread 访问同一 bank 的不同地址
    for (int i = 0; i < ITERS; i++) {
        sum += shared[tid * WARP_SIZE];  // tid*32 → 全是 bank 0!
    }
    if (tid < WARP_SIZE) output[tid] = sum;
}

// ============================================================
// Kernel B: 无冲突 (stride=1)
// ============================================================
__global__ void bank_conflict_none(float *output) {
    __shared__ float shared[WARP_SIZE * WARP_SIZE];

    int tid = threadIdx.x;
    float sum = 0.0f;

    // 无冲突: sequential access
    for (int i = 0; i < ITERS; i++) {
        sum += shared[tid];  // tid 连续 → 连续 bank
    }
    if (tid < WARP_SIZE) output[tid] = sum;
}

// ============================================================
// Kernel C: padding 解决 bank conflict
//   把 shared[32][32] 换成 shared[32][33]
//   现在 stride = 33, 不是 32 的倍数, 访问分散
// ============================================================
__global__ void bank_conflict_padded(float *output) {
    __shared__ float shared[WARP_SIZE][WARP_SIZE + 1];  // padding!

    int tid = threadIdx.x;
    float sum = 0.0f;

    for (int i = 0; i < ITERS; i++) {
        sum += shared[tid][0];  // stride = WARP_SIZE+1 = 33 → 无冲突!
    }
    if (tid < WARP_SIZE) output[tid] = sum;
}

float time_kernel(void (*kernel)(float*), dim3 blocks, dim3 threads) {
    float *d_out;
    CUDA_CHECK(cudaMalloc(&d_out, WARP_SIZE * sizeof(float)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    kernel<<<blocks, threads>>>(d_out);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaFree(d_out);
    return ms;
}

int main() {
    printf("=== Exercise 1.4: Bank Conflict ===\n");
    printf("Warp size: %d, Iterations: %d\n\n", WARP_SIZE, ITERS);

    dim3 blocks(1);
    dim3 threads(WARP_SIZE);

    float t_conflict = time_kernel(bank_conflict_32way, blocks, threads);
    float t_none     = time_kernel(bank_conflict_none, blocks, threads);
    float t_padded   = time_kernel(bank_conflict_padded, blocks, threads);

    printf("32-way conflict: %.3f ms  (baseline)\n", t_conflict);
    printf("No conflict:     %.3f ms  (%.1fx faster)\n", t_none, t_conflict / t_none);
    printf("Padded (stride=33): %.3f ms  (%.1fx faster)\n", t_padded, t_conflict / t_padded);

    printf("\n=== 分析 ===\n");
    printf("Shared memory 有 32 个 bank (各 4 bytes)\n");
    printf("Bank = (byte_address / 4) %% 32\n\n");

    printf("Conflict 模式: shared[tid * 32]\n");
    printf("  thread 0 → byte 0   → bank 0\n");
    printf("  thread 1 → byte 128 → bank 0  ← CONFLICT!\n");
    printf("  thread 2 → byte 256 → bank 0  ← CONFLICT!\n");
    printf("  → 32-way conflict, 32x slower\n\n");

    printf("Padded 模式: shared[tid][0] with shared[32][33]\n");
    printf("  thread 0 → byte 0   → bank 0\n");
    printf("  thread 1 → byte 132 → bank 1  (132/4=33, 33%%32=1)\n");
    printf("  thread 2 → byte 264 → bank 2  (264/4=66, 66%%32=2)\n");
    printf("  → 无冲突!\n");
    return 0;
}
