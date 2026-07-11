/*
 * Exercise 1.5: Warp 级 Shuffle 归约
 * =================================
 *
 * 问题: 一个 warp 内的 32 个线程各有一个值, 怎样最快求和?
 *
 * 答案: __shfl_down_sync — 寄存器直接在线程间交换, 无需 shared memory
 *
 * 为什么重要:
 *   LayerNorm、Softmax、FlashAttention 的核心 building block
 *   都是在 warp 内做快速的 max/sum 操作
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CUDA_CHECK(err) do { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

#define N (256 * 32 * 256)  // 256 blocks x 256 threads = 65536 threads
                              // N = 65536 元素, 所有 kernel 只测 1 个元素/线程
#define BLOCKS 256
#define THREADS 256

// ============================================================
// 方法 1: Shared memory 树形归约
// ============================================================
__global__ void reduce_shared(const float *in, float *out, int n) {
    __shared__ float shared[THREADS];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    shared[tid] = (idx < n) ? in[idx] : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = shared[0];
}

// ============================================================
// 方法 2: Warp shuffle (per-warp reduce, 不跨 warp)
// ============================================================
__global__ void reduce_warp_only(const float *in, float *out, int n) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float val = (idx < n) ? in[idx] : 0.0f;

    // 5 次 shuffle → 5 条指令, warp 内所有 lane 的 val 汇总到 lane 0
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);

    if (lane_id == 0)
        out[blockIdx.x * (blockDim.x / 32) + warp_id] = val;
}

// ============================================================
// 方法 3: Warp reduce + shared mem block 汇总
// ============================================================
__global__ void reduce_warp_and_block(const float *in, float *out, int n) {
    __shared__ float warp_sums[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    float val = (idx < n) ? in[idx] : 0.0f;

    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);

    if (lane_id == 0) warp_sums[warp_id] = val;
    __syncthreads();

    int num_warps = blockDim.x / 32;
    val = (tid < num_warps) ? warp_sums[tid] : 0.0f;

    if (tid < 32) {
        for (int offset = 16; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        if (tid == 0) out[blockIdx.x] = val;
    }
}

float measure(void (*k)(const float*,float*,int), const float *din, float *dout) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    k<<<BLOCKS, THREADS>>>(din, dout, N);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; cudaEventElapsedTime(&ms, s, e);
    CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
    return ms;
}

int main() {
    printf("=== Exercise 1.5: Warp Shuffle Reduction ===\n");
    printf("%d blocks x %d threads, %d elements\n\n", BLOCKS, THREADS, N);

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    int max_outputs = BLOCKS * (THREADS / 32) + BLOCKS;
    CUDA_CHECK(cudaMalloc(&d_out, max_outputs * sizeof(float)));

    float *h_in = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h_in[i] = 1.0f;
    CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    // Warmup all
    reduce_shared<<<BLOCKS, THREADS>>>(d_in, d_out, N);
    reduce_warp_only<<<BLOCKS, THREADS>>>(d_in, d_out, N);
    reduce_warp_and_block<<<BLOCKS, THREADS>>>(d_in, d_out, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    float t1 = measure(reduce_shared, d_in, d_out);
    float t2 = measure(reduce_warp_only, d_in, d_out);
    float t3 = measure(reduce_warp_and_block, d_in, d_out);

    printf("Shared memory reduce:       %.3f ms\n", t1);
    printf("Warp shuffle (warp only):   %.3f ms  (%.1fx vs shared)\n", t2, t1/t2);
    printf("Warp shuffle + block agg:   %.3f ms  (%.1fx vs shared)\n", t3, t1/t3);

    printf("\n=== 分析 ===\n");
    printf("__shfl_down_sync(mask, val, offset):\n");
    printf("  lane N 接收 lane N+offset 的 val\n");
    printf("  1 条指令 (~4 cycles), 无 shared memory, 无 __syncthreads()\n\n");

    printf("对比 shared memory reduce (for stride=16,8,4,2,1):\n");
    printf("  shared[tid] += shared[tid+s];  5 次\n");
    printf("  __syncthreads();               5 次 (每次 ~10+ cycles)\n");
    printf("  → shuffle 直接在寄存器间交换, 省掉全部 shared mem 开销\n\n");

    printf("真实算子中的应用:\n");
    printf("  LayerNorm:      warp reduce 求 mean/variance\n");
    printf("  Softmax:        warp reduce 求 max + sum\n");
    printf("  FlashAttention: warp reduce 做 online softmax rescale\n");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
    free(h_in);
    return 0;
}
