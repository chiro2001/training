"""
Phase 4.1: RMSNorm + RoPE — PyTorch 实现
========================================

RMSNorm 和 RoPE 是逐元素操作，不需要 TileLang GEMM。
直接用 PyTorch 实现，聚焦正确性和可读性。
"""

import torch
import torch.nn.functional as F
import math


class RMSNorm(torch.nn.Module):
    """Root Mean Square Layer Normalization.
    
    RMSNorm(x) = x * rsqrt(mean(x^2) + eps) * weight
    
    和 LayerNorm 的区别: 去掉了 mean subtraction, 只保留 variance normalization.
    几乎所有现代 LLM (Llama, Qwen, SmolLM) 都用 RMSNorm 替代 LayerNorm.
    """
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        # x: [batch, seq_len, hidden_size]
        rms = torch.sqrt(torch.mean(x.float().pow(2), dim=-1, keepdim=True) + self.eps)
        x_normed = x.float() / rms
        return (x_normed * self.weight).to(x.dtype)


def precompute_rope_freqs(head_dim, max_seq_len=2048, theta=100000.0):
    """预计算 RoPE 的 cos/sin 表。
    
    RoPE (Rotary Position Embedding): 
      把位置信息编码为旋转矩阵, 施加在 Q 和 K 的每对相邻维度上。
      每对维度的旋转频率不同 (theta^(-2i/d)), 低频对应长距离依赖。
    """
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)  # [seq_len, head_dim/2]
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rotary_emb(x, cos, sin, position_ids):
    """给 Q 或 K 施加旋转位置编码 (HuggingFace Llama convention).
    
    x: [batch, num_heads, seq_len, head_dim]
    cos/sin: [max_seq_len, head_dim/2]
    
    HF rotate_half: 前半和后半配对旋转
      pair (x[i], x[d/2+i]) → (x[i]*cos[i] - x[d/2+i]*sin[i],
                                x[d/2+i]*cos[i] + x[i]*sin[i])
    """
    cos = cos[position_ids].unsqueeze(1)    # [batch, 1, seq_len, head_dim/2]
    sin = sin[position_ids].unsqueeze(1)

    # 展开到完整 head_dim: [c0, c1, ..., c31, c0, c1, ..., c31]
    cos_full = torch.cat([cos, cos], dim=-1)  # [batch, 1, seq_len, head_dim]
    sin_full = torch.cat([sin, sin], dim=-1)

    # rotate_half: [x1, x2] → [-x2, x1]
    x_float = x.float()
    x1 = x_float[..., :x.shape[-1]//2]
    x2 = x_float[..., x.shape[-1]//2:]
    x_rot = torch.cat([-x2, x1], dim=-1)

    return (x_float * cos_full + x_rot * sin_full).to(x.dtype)


# 验证
if __name__ == "__main__":
    print("=== Phase 4.1: RMSNorm + RoPE 验证 ===")
    
    # RMSNorm
    hidden_size = 576
    x = torch.randn(1, 4, hidden_size)
    rms = RMSNorm(hidden_size)
    y = rms(x)
    # 验证: 归一化后的方差应接近 1
    var = y.float().pow(2).mean(dim=-1)
    print(f"RMSNorm: input var={x.float().pow(2).mean():.3f}, output var={var.mean():.3f} (expected ~1.0)")
    
    # RoPE
    head_dim, seq_len = 64, 8
    cos, sin = precompute_rope_freqs(head_dim, max_seq_len=128)
    q = torch.randn(1, 3, seq_len, head_dim)  # [batch, 3 heads, 8 tokens, 64 dim]
    pos_ids = torch.arange(seq_len).unsqueeze(0)
    q_rotated = apply_rotary_emb(q, cos, sin, pos_ids)
    # 验证: RoPE 应该保持向量的模长不变 (旋转不改变长度)
    norm_before = q.float().norm(dim=-1).mean()
    norm_after = q_rotated.float().norm(dim=-1).mean()
    print(f"RoPE: |q| before={norm_before:.4f}, after={norm_after:.4f} (should be equal)")
    print("OK")
