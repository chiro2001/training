"""
Exercise 2.1: TileLang 基础 GEMM — 从 CUDA 到声明式 Tiling
=========================================================

对比 Phase 1 的手写 CUDA kernel (1.3) 和 TileLang 的等价实现。
"""

import torch, tilelang, tilelang.language as T, time

M, N, K = 1024, 1024, 1024
BM, BN, BK = 64, 64, 32

@T.prim_func
def gemm(
    A: T.Buffer((M, K), "float16"),
    B: T.Buffer((K, N), "float16"),
    C: T.Buffer((M, N), "float32"),
):
    with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
        As = T.alloc_shared((BM, BK), dtype="float16")
        Bs = T.alloc_shared((BK, BN), dtype="float16")
        Cl = T.alloc_fragment((BM, BN), dtype="float32")
        T.clear(Cl)
        for k in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
            T.copy(A[by*BM:(by+1)*BM, k*BK:(k+1)*BK], As)
            T.copy(B[k*BK:(k+1)*BK, bx*BN:(bx+1)*BN], Bs)
            T.gemm(As, Bs, Cl)
        T.copy(Cl, C[by*BM:(by+1)*BM, bx*BN:(bx+1)*BN])


print("=" * 60)
print("Exercise 2.1: TileLang vs Phase 1 CUDA")
print("=" * 60)
print(f"M={M} N={N} K={K}")
print(f"Total: {2.0*M*N*K/1e9:.1f} GFLOPs")

print("\nCompiling TileLang kernel...", end=" ", flush=True)
mod = tilelang.compile(gemm, target="cuda")
print("done")

a = torch.randn((M, K), dtype=torch.float16, device="cuda")
b = torch.randn((K, N), dtype=torch.float16, device="cuda")
c = torch.zeros((M, N), dtype=torch.float32, device="cuda")

# Warmup & benchmark
for _ in range(5): mod(a, b, c)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(20): mod(a, b, c)
torch.cuda.synchronize()
ms = (time.perf_counter() - t0) / 20 * 1000
tflops = (2.0 * M * N * K) / (ms / 1000) / 1e12

# Verify
ref = torch.mm(a.float(), b.float())
err = (c.float() - ref).abs().max().item()

print(f"TileLang FP16: {ms:.2f} ms  {tflops:.2f} TFLOPs  err={err:.2e}")

# cuBLAS reference
a32 = torch.randn((M, K), device="cuda")
b32 = torch.randn((K, N), device="cuda")
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10): torch.mm(a32, b32)
torch.cuda.synchronize()
cublas = (time.perf_counter() - t0) / 10 * 1000
print(f"PyTorch cuBLAS (FP32): {cublas:.2f} ms")

print("\n=== CUDA → TileLang 对照 ===")
print("CUDA (1.3)                 →  TileLang (2.1)")
print("─" * 60)
print("__shared__ float As[16][16] →  T.alloc_shared((64,32))")
print("float sum = 0;              →  T.alloc_fragment((64,64))")
print("As[ty][tx] = A[...]         →  T.copy(A[...], As)")
print("__syncthreads()             →  (auto inserted)")
print("sum += As[ty][i]*Bs[i][tx]  →  T.gemm(As, Bs, Cl)")
print("for (t=0; t<K; t+=16)       →  for k in T.Pipelined(K/32, stages=2)")
print("手动 bank padding           →  (auto swizzle)")
print("")
print("10 行 TileLang = 40 行 CUDA + 全部优化")
