"""
Phase 4.7: TileLang vs PyTorch GEMM 性能对比
===========================================

对比 SmolLM2 所有 GEMM shape 下 TileLang 和 PyTorch(cuBLAS) 的延迟。
"""

import torch, time, os, json
from kernel_gemm import TileLangGemm

with open(os.path.join(os.path.dirname(__file__), "config.json")) as f:
    CFG = json.load(f)
H=576; I=1536; NH=9; NK=3; HD=64; KV=192

kernels = [
    ("q_proj",    TileLangGemm("b_q",  H,  H,  1), (H, H), (1, H)),
    ("k_proj",    TileLangGemm("b_k",  KV, H,  1), (KV, H),(1, H)),
    ("v_proj",    TileLangGemm("b_v",  KV, H,  1), (KV, H),(1, H)),
    ("o_proj",    TileLangGemm("b_o",  H,  H,  1), (H, H), (1, H)),
    ("gate_proj", TileLangGemm("b_g",  I,  H,  1), (I, H), (1, H)),
    ("up_proj",   TileLangGemm("b_u",  I,  H,  1), (I, H), (1, H)),
    ("down_proj", TileLangGemm("b_d",  H,  I,  1), (H, I), (1, I)),
]

WARMUP, ITERS = 10, 200

print(f"{'Kernel':<14} {'Shape':<20} {'TileLang':>10} {'PyTorch':>10} {'Speedup':>8}")
print("-" * 66)

for name, ker, (M, K), (N_, K_) in kernels:
    w = torch.randn(M, K, dtype=torch.float16, device="cuda")
    x = torch.randn(N_, K_, dtype=torch.float16, device="cuda")
    
    # TileLang warmup
    for _ in range(WARMUP):
        ker(w, x)
    torch.cuda.synchronize()
    
    # TileLang bench
    t0 = time.perf_counter()
    for _ in range(ITERS):
        ker(w, x)
    torch.cuda.synchronize()
    tl_ms = (time.perf_counter() - t0) / ITERS * 1000
    
    # PyTorch warmup
    for _ in range(WARMUP):
        torch.nn.functional.linear(x, w)
    torch.cuda.synchronize()
    
    # PyTorch bench
    t0 = time.perf_counter()
    for _ in range(ITERS):
        torch.nn.functional.linear(x, w)
    torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) / ITERS * 1000
    
    speedup = pt_ms / tl_ms
    marker = " ★" if speedup > 1.5 else ""
    shape_str = f"{M}x{K}x{N_}"
    print(f"{name:<14} {shape_str:<20} {tl_ms:8.3f}ms {pt_ms:8.3f}ms {speedup:6.1f}x{marker}")

print()
print("TileLang GEMM = Tensor Core wmma FP16 (sm_75)")
print("PyTorch GEMM   = cuBLAS FP16 (vendor-optimized)")
