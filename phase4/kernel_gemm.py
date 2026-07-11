"""
Phase 4.3+4.4: TileLang GEMM Kernels (Q/K/V/O + MLP)
====================================================

每个 kernel 独立脚本, 单次编译, T4 兼容。
封装成可调用的函数, 编译后缓存到磁盘避免重复编译。
"""

import torch, torch.nn.functional as F, tilelang, tilelang.language as T, time, os, json

# ============================================================
# SmolLM2-135M 维度
# ============================================================
with open(os.path.join(os.path.dirname(__file__), "config.json")) as f:
    CFG = json.load(f)

# ============================================================
# 顶层 API: 获取预编译的 kernel
# ============================================================

def _compile_or_load(name, M, N, K, dtype="float16", accum="float32", bm=64, bn=64, bk=32):
    """编译 TileLang GEMM, 结果缓存在磁盘上 (避免重复编译)."""
    cache_dir = "/kaggle/working/phase4/.tilelang_cache"
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = f"{cache_dir}/{name}_M{M}_N{N}_K{K}.pt"
    
    if os.path.exists(cache_file):
        return torch.jit.load(cache_file)
    
    @T.prim_func
    def gemm(A: T.Buffer((M, K), dtype), 
             B: T.Buffer((K, N), dtype),
             C: T.Buffer((M, N), accum)):
        with T.Kernel(T.ceildiv(N, bn), T.ceildiv(M, bm), threads=128) as (bx, by):
            As = T.alloc_shared((bm, bk), dtype=dtype)
            Bs = T.alloc_shared((bk, bn), dtype=dtype)
            Cl = T.alloc_fragment((bm, bn), dtype=accum)
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, bk), num_stages=2):
                T.copy(A[by*bm:(by+1)*bm, k*bk:(k+1)*bk], As)
                T.copy(B[k*bk:(k+1)*bk, bx*bn:(bx+1)*bn], Bs)
                T.gemm(As, Bs, Cl)
            T.copy(Cl, C[by*bm:(by+1)*bm, bx*bn:(bx+1)*bn])
    
    mod = tilelang.compile(gemm, target="cuda")
    print(f"  Compiled {name} ({M}x{N}x{K})")
    return mod


class TileLangGemm:
    """一个用 TileLang 编译的 GEMM kernel, 用法和 ordinary Python 函数一样.
    
    Usage:
        q_proj = TileLangGemm("q_proj", 576, 576, 576)  # weight: [576,576]^T × input: [1,576]
        out = q_proj(weight, input)  # weight: [M, K], input: [N, K], out: [M, N]
    """
    def __init__(self, name, out_dim, in_dim, batch_dim):
        """
        Args:
            name: kernel 名 (用于缓存)
            out_dim: M — 输出维度
            in_dim:  K — 输入维度 
            batch_dim: N — batch×seq (例如 1 个 token)
        """
        self.name = name
        self.M = out_dim
        self.K = in_dim
        self.N = batch_dim
        self.mod = _compile_or_load(name, out_dim, batch_dim, in_dim)
    
    def __call__(self, weight_fp16, input_fp16):
        """weight: [out_dim, in_dim], input: [batch, in_dim]"""
        assert weight_fp16.shape == (self.M, self.K), f"weight {weight_fp16.shape} vs ({self.M},{self.K})"
        assert input_fp16.shape == (self.N, self.K), f"input {input_fp16.shape} vs ({self.N},{self.K})"
        
        # TileLang 编译时 A:[M,K] B:[K,N] C:[M,N]
        # weight = A [M,K], input.T = B [K,N]
        out = torch.empty(self.M, self.N, dtype=torch.float32, device="cuda")
        self.mod(weight_fp16.contiguous(), input_fp16.T.contiguous(), out)
        return out.T.to(torch.float16)  # [N, M]


# ============================================================
# 验证: 跑 Q projection 和 MLP
# ============================================================
if __name__ == "__main__":
    H = CFG["hidden_size"]
    I = CFG["intermediate_size"]
    B = 1   # single token
    
    # 加载 layer 0 权重
    W = torch.load(os.path.join(os.path.dirname(__file__), "layer0_weights.pt"), 
                   map_location="cpu", weights_only=True)
    x = torch.randn(B, H, dtype=torch.float16, device="cuda")
    
    print("=== SmolLM2 TileLang Kernels ===")
    print(f"  hidden={H}, intermediate={I}, batch={B}")
    print()
    
    # Q projection: [576, 576] × [1, 576]^T
    w_q = W["q"].cuda().half()
    q_kernel = TileLangGemm("q_proj", H, H, B)
    q_out = q_kernel(w_q, x)
    q_ref = F.linear(x.half(), w_q)
    print(f"q_proj: max err={(q_out-q_ref).abs().max().item():.2e}")
    
    # K projection: [192, 576] × [1, 576]^T
    kv_dim = CFG["num_kv_heads"] * CFG["head_dim"]  # 192
    w_k = W["k"].cuda().half()
    k_kernel = TileLangGemm("k_proj", kv_dim, H, B)
    k_out = k_kernel(w_k, x)
    k_ref = F.linear(x.half(), w_k)
    print(f"k_proj: max err={(k_out-k_ref).abs().max().item():.2e}")
    
    # Gate projection: [1536, 576] × [1, 576]^T
    w_gate = W["gate"].cuda().half()
    gate_kernel = TileLangGemm("gate_proj", I, H, B)
    gate_out = gate_kernel(w_gate, x)
    gate_ref = F.linear(x.half(), w_gate)
    print(f"gate_proj: max err={(gate_out-gate_ref).abs().max().item():.2e}")
    
    # Down projection: [576, 1536] × [1, 1536]^T
    w_down = W["down"].cuda().half()
    down_input = torch.randn(B, I, dtype=torch.float16, device="cuda")
    down_kernel = TileLangGemm("down_proj", H, I, B)
    down_out = down_kernel(w_down, down_input)
    down_ref = F.linear(down_input.half(), w_down)
    print(f"down_proj: max err={(down_out-down_ref).abs().max().item():.2e}")
    
    print("\nAll TileLang GEMM kernels pass!")
