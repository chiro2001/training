"""
Phase 4 TileLang GEMM Kernels — JIT 编译, 磁盘缓存, 可复用
"""

import torch, tilelang, tilelang.language as T, os

class TileLangGemm:
    """TileLang JIT-compiled GEMM kernel.
    
    @tilelang.jit 自动做编译缓存, 首次调用时编译, 后续从缓存加载。
    不再需要手动 tilelang.compile + 磁盘缓存。
    """
    
    def __init__(self, name, out_dim, in_dim, batch_dim):
        self.M, self.K, self.N = out_dim, in_dim, batch_dim
        self._kernel = self._make_kernel(name)
    
    def _make_kernel(self, name):
        M, K, N = self.M, self.K, self.N
        
        @tilelang.jit
        def gemm(A: T.Buffer((M, K), "float16"),
                 B: T.Buffer((K, N), "float16"),
                 C: T.Buffer((M, N), "float32")):
            with T.Kernel(T.ceildiv(N, 64), T.ceildiv(M, 64), threads=128) as (bx, by):
                As = T.alloc_shared((64, 32), dtype="float16")
                Bs = T.alloc_shared((32, 64), dtype="float16")
                Cl = T.alloc_fragment((64, 64), dtype="float32")
                T.clear(Cl)
                for k in T.Pipelined(T.ceildiv(K, 32), num_stages=2):
                    T.copy(A[by*64:(by+1)*64, k*32:(k+1)*32], As)
                    T.copy(B[k*32:(k+1)*32, bx*64:(bx+1)*64], Bs)
                    T.gemm(As, Bs, Cl)
                T.copy(Cl, C[by*64:(by+1)*64, bx*64:(bx+1)*64])
        
        gemm(torch.empty(M,K,dtype=torch.float16,device="cuda"),
             torch.empty(K,N,dtype=torch.float16,device="cuda"),
             torch.empty(M,N,dtype=torch.float32,device="cuda"))
        torch.cuda.synchronize()
        print(f"  Compiled {name} ({M}x{N}x{K})")
        return gemm
    
    def __call__(self, weight_fp16, input_fp16):
        """weight: [M, K], input: [N, K] → output: [N, M]"""
        out = torch.empty(self.M, self.N, dtype=torch.float32, device="cuda")
        self._kernel(weight_fp16.contiguous(), input_fp16.T.contiguous(), out)
        return out.T.to(torch.float16)


if __name__ == "__main__":
    import json
    with open(os.path.join(os.path.dirname(__file__), "config.json")) as f:
        CFG = json.load(f)
    H=CFG["hidden_size"]; KV=CFG["num_kv_heads"]*CFG["head_dim"]; I=CFG["intermediate_size"]
    
    x = torch.randn(1, H, dtype=torch.float16, device="cuda")
    for name, M, K_ in [("q",H,H),("k",KV,H),("down",H,I)]:
        w = torch.randn(M, K_, dtype=torch.float16, device="cuda")
        k = TileLangGemm(name, M, K_, 1)
        y = k(w, x if K_==H else torch.randn(1,K_,dtype=torch.float16,device="cuda"))
        print(f"  {name}: shape={y.shape}")
