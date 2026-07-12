"""
Phase 4.5: 组装完整 SmolLM2-135M Forward
========================================

用 TileLang GEMM + PyTorch kernel 跑一个 Transformer 层的完整前向。
对比 PyTorch 原生实现，验证正确性。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math, time, os, json
from kernel_rmsnorm_rope import RMSNorm, precompute_rope_freqs, apply_rotary_emb
from kernel_gemm import TileLangGemm

# ============================================================
# 加载配置
# ============================================================
with open(os.path.join(os.path.dirname(__file__), "config.json")) as f:
    CFG = json.load(f)

H  = CFG["hidden_size"]       # 576
I  = CFG["intermediate_size"]  # 1536
NH = CFG["num_heads"]          # 9
NK = CFG["num_kv_heads"]       # 3
HD = CFG["head_dim"]           # 64
KV_DIM = NK * HD               # 192


class SmolLM2Layer:
    """一个 Transformer Decoder 层, 
    GEMM 部分用 TileLang, 归一化和注意力用 PyTorch."""
    
    def __init__(self, weights, layer_idx):
        self.idx = layer_idx
        W = {k: v.clone().cuda().half() for k, v in weights.items()}
        
        # RMSNorm
        self.input_norm = RMSNorm(H).cuda().half()
        self.input_norm.weight.data = W["input_ln_w"]
        self.post_norm = RMSNorm(H).cuda().half()
        self.post_norm.weight.data = W["post_ln_w"]
        
        # TileLang GEMM kernels (单个 token, batch=1)
        self.q_proj = TileLangGemm(f"q_proj_l{layer_idx}", H, H, 1)
        self.k_proj = TileLangGemm(f"k_proj_l{layer_idx}", KV_DIM, H, 1)
        self.v_proj = TileLangGemm(f"v_proj_l{layer_idx}", KV_DIM, H, 1)
        self.o_proj = TileLangGemm(f"o_proj_l{layer_idx}", H, H, 1)
        self.gate_proj = TileLangGemm(f"gate_l{layer_idx}", I, H, 1)
        self.up_proj = TileLangGemm(f"up_l{layer_idx}", I, H, 1)
        self.down_proj = TileLangGemm(f"down_l{layer_idx}", H, I, 1)
        
        # Store weights
        self.w_q = W["q"].cuda().half()
        self.w_k = W["k"].cuda().half()
        self.w_v = W["v"].cuda().half()
        self.w_o = W["o"].cuda().half()
        self.w_gate = W["gate"].cuda().half()
        self.w_up = W["up"].cuda().half()
        self.w_down = W["down"].cuda().half()
        
        # RoPE
        cos, sin = precompute_rope_freqs(HD, max_seq_len=2048)
        self.cos = cos.cuda().half()
        self.sin = sin.cuda().half()
    
    def forward(self, hidden_states, position_ids):
        """x: [1, 1, H] — 单个 token"""
        residual = hidden_states
        
        # --- Pre-norm + Attention ---
        normed = self.input_norm(hidden_states)
        x_flat = normed.squeeze(0)  # [1, H]
        
        # QKV projections (TileLang GEMM)
        q = self.q_proj(self.w_q, x_flat)  # [1, H]
        k = self.k_proj(self.w_k, x_flat)  # [1, KV_DIM]
        v = self.v_proj(self.w_v, x_flat)  # [1, KV_DIM]
        
        # Reshape to heads
        q = q.view(1, 1, NH, HD).transpose(1, 2)  # [1, NH, 1, HD]
        k = k.view(1, 1, NK, HD).transpose(1, 2)  # [1, NK, 1, HD]
        v = v.view(1, 1, NK, HD).transpose(1, 2)  # [1, NK, 1, HD]
        
        # RoPE
        q = apply_rotary_emb(q, self.cos, self.sin, position_ids)
        k = apply_rotary_emb(k, self.cos, self.sin, position_ids)
        
        # GQA: repeat K/V heads to match Q heads (3 KV heads → 9 Q heads, ratio 3:1)
        n_rep = NH // NK  # 9 // 3 = 3
        k = k.repeat_interleave(n_rep, dim=1)  # [1, 3, 1, 64] → [1, 9, 1, 64]
        v = v.repeat_interleave(n_rep, dim=1)
        
        # Scaled dot-product attention
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        
        # O projection (TileLang GEMM)
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, H)  # [1, 1, H]
        attn_out = self.o_proj(self.w_o, attn_out.squeeze(0))  # [1, H]
        attn_out = attn_out.unsqueeze(0)  # [1, 1, H]
        
        hidden_states = residual + attn_out
        
        # --- Post-norm + MLP ---
        residual = hidden_states
        normed = self.post_norm(hidden_states)
        x_flat = normed.squeeze(0)
        
        # SwiGLU MLP (TileLang GEMM)
        gate = self.gate_proj(self.w_gate, x_flat)  # [1, I]
        up   = self.up_proj(self.w_up, x_flat)        # [1, I]
        mlp_hidden = (F.silu(gate.float()) * up.float()).half().squeeze(0)  # [1, I]
        mlp_out = self.down_proj(self.w_down, mlp_hidden.unsqueeze(0) if mlp_hidden.dim() == 1 else mlp_hidden)
        
        hidden_states = residual + mlp_out.unsqueeze(0)
        
        return hidden_states


# ============================================================
# 验证: 对比 PyTorch 原生实现
# ============================================================
if __name__ == "__main__":
    print("=== Phase 4: SmolLM2-135M Layer Forward ===")
    
    # Load HFLayer weights for comparison
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float16, device_map="cpu"
    )
    hf_layer = model.model.layers[0].cuda().half().eval()
    emb_w = model.model.embed_tokens.weight.data.clone()
    
    # Load our weights
    W = torch.load(os.path.join(os.path.dirname(__file__), "layer0_weights.pt"),
                   map_location="cpu", weights_only=True)
    
    # Create our layer
    our_layer = SmolLM2Layer(W, 0)
    
    # Test input: single token
    torch.manual_seed(42)
    x = torch.randn(1, 1, H, dtype=torch.float16, device="cuda")
    pos = torch.tensor([[0]], device="cuda")
    
    # Precompute RoPE cos/sin for HF model (needs full head_dim, not head_dim/2)
    cos_raw, sin_raw = precompute_rope_freqs(HD)
    cos_hf = torch.cat([cos_raw[:1], cos_raw[:1]], dim=-1).cuda().half().unsqueeze(1)
    sin_hf = torch.cat([sin_raw[:1], sin_raw[:1]], dim=-1).cuda().half().unsqueeze(1)
    pos_emb = (cos_hf, sin_hf)
    
    # Forward
    print("\nForward pass...")
    with torch.no_grad():
        y_ours = our_layer.forward(x.clone(), pos)
        y_hf   = hf_layer(x.clone(), position_embeddings=pos_emb)[0]
    
    err = (y_ours.float() - y_hf.float()).abs().max().item()
    print(f"Layer 0 output: max err = {err:.6f}")
    
    if err < 0.1:
        print("PASS: Layer forward matches HuggingFace within FP16 tolerance")
    else:
        print(f"WARN: error {err:.4f} exceeds FP16 tolerance")
    
    # Benchmark
    print("\nBenchmark (Layer 0, 100 iterations)...")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        with torch.no_grad():
            our_layer.forward(x.clone(), pos)
    torch.cuda.synchronize()
    t_ours = (time.perf_counter() - t0) / 100 * 1000
    
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        with torch.no_grad():
            hf_layer(x.clone(), position_embeddings=pos_emb)
    torch.cuda.synchronize()
    t_hf = (time.perf_counter() - t0) / 100 * 1000
    
    print(f"  Our (TileLang GEMM): {t_ours:.3f} ms")
    print(f"  HuggingFace:         {t_hf:.3f} ms")
    print(f"  Ratio: {t_ours/t_hf:.1f}x")
