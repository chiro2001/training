"""
Phase 4: 完整推理 — TileLang GEMM + KV Cache 自回归生成
=========================================================

全部 30 层用 TileLang GEMM kernel, 实现 KV Cache 加速的自回归生成。

KV Cache 原理:
  无 cache: 每生成一个 token, 要对所有历史 token 重算 K, V → O(n²) 计算
  有 cache: K, V 只算一次存入 cache, 后续 token 只需算 Q → O(n) 计算
  这正是 vllm 的核心优化 (Phase 3 学过 reshape_and_cache kernel)
"""

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch, torch.nn.functional as F, json, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
import warnings; warnings.filterwarnings("ignore")
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

from kernel_rmsnorm_rope import precompute_rope_freqs, apply_rotary_emb
from kernel_gemm import TileLangGemm
import tilelang; tilelang.set_log_level("ERROR")

with open(os.path.join(os.path.dirname(__file__), "config.json")) as f:
    CFG = json.load(f)
H=576; I=1536; NH=9; NK=3; HD=64; KV=192; NL=30; VOCAB=49152
MAX_SEQ = 2048

# ============================================================
# 模型加载 + 权重提取
# ============================================================
print("Loading SmolLM2-135M...")
model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float16,
    device_map="cpu", low_cpu_mem_usage=True).cuda().half().eval()
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

# 提取 30 层权重 — 每层 9 个: q,k,v,o,gate,up,down,input_ln,post_ln
lw = []
for i in range(NL):
    l = model.model.layers[i]
    w = {k: getattr(l.self_attn, k+"_proj").weight.data.clone() for k in ["q","k","v","o"]}
    w.update({k: getattr(l.mlp, k+"_proj").weight.data.clone() for k in ["gate","up","down"]})
    w["iln"] = l.input_layernorm.weight.data.clone()
    w["pln"] = l.post_attention_layernorm.weight.data.clone()
    lw.append(w)
fn_w  = model.model.norm.weight.data.clone()
lm_w  = model.lm_head.weight.data.clone()
emb_w = model.model.embed_tokens.weight.data.clone()

# ============================================================
# TileLang GEMM kernels (7 个, 30 层共享)
# ============================================================
print("Compiling TileLang GEMM kernels...")
ker = {
    "q":    TileLangGemm("inf_q",   H, H, 1),
    "k":    TileLangGemm("inf_k",  KV, H, 1),
    "v":    TileLangGemm("inf_v",  KV, H, 1),
    "o":    TileLangGemm("inf_o",   H, H, 1),
    "gate": TileLangGemm("inf_g",   I, H, 1),
    "up":   TileLangGemm("inf_u",   I, H, 1),
    "down": TileLangGemm("inf_d",   H, I, 1),
}

cos, sin = precompute_rope_freqs(HD, max_seq_len=MAX_SEQ)
cos = cos.cuda().half(); sin = sin.cuda().half()

# ============================================================
# KV Cache: 每层 [NK, MAX_SEQ, HD]
# ============================================================
kv_cache = [{"k": torch.zeros(NK, MAX_SEQ, HD, dtype=torch.float16, device="cuda"),
             "v": torch.zeros(NK, MAX_SEQ, HD, dtype=torch.float16, device="cuda")}
            for _ in range(NL)]


def rms_norm(x, w):
    return (x.float() / torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w).half()


def forward_token(token_emb, position):
    """单 token 通过全部 30 层, 用 KV cache 做注意力, 返回 logits [1, VOCAB]."""
    x = token_emb  # [1, H]
    pos = torch.tensor([[position]], device="cuda")

    for i in range(NL):
        w = lw[i]

        # --- Attention ---
        residual = x
        n = rms_norm(x, w["iln"])

        q = ker["q"](w["q"], n)   # [1, H]
        k = ker["k"](w["k"], n)   # [1, KV]
        v = ker["v"](w["v"], n)   # [1, KV]

        q = q.view(1, NH, 1, HD)   # [1, 9, 1, 64]
        k = k.view(1, NK, 1, HD)   # [1, 3, 1, 64]
        v = v.view(1, NK, 1, HD)   # [1, 3, 1, 64]

        q = apply_rotary_emb(q, cos, sin, pos)
        k = apply_rotary_emb(k, cos, sin, pos)

        # 写入 KV cache (RoPE 之后的 K, 位置信息已编码)
        kv_cache[i]["k"][:, position] = k.squeeze(0).squeeze(1)  # [NK, HD]
        kv_cache[i]["v"][:, position] = v.squeeze(0).squeeze(1)

        # 读取 0..position 的全部 K, V
        k_all = kv_cache[i]["k"][:, :position+1, :]   # [NK, pos+1, HD]
        v_all = kv_cache[i]["v"][:, :position+1, :]

        # GQA: 3 KV heads → 9 Q heads (每组 3:1)
        k_exp = k_all.unsqueeze(0).repeat_interleave(NH//NK, dim=1)  # [1, NH, pos+1, HD]
        v_exp = v_all.unsqueeze(0).repeat_interleave(NH//NK, dim=1)

        # q_len=1, kv_len=position+1 — 无需 causal mask (没有 future token)
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(1, H)
        attn = ker["o"](w["o"], attn)
        x = residual + attn

        # --- MLP (SwiGLU) ---
        residual = x
        n = rms_norm(x, w["pln"])
        g = ker["gate"](w["gate"], n)  # [1, I]
        u = ker["up"](w["up"], n)     # [1, I]
        m = (F.silu(g.float()) * u.float()).half()
        x = residual + ker["down"](w["down"], m)

    x = rms_norm(x, fn_w)
    return F.linear(x, lm_w)  # [1, VOCAB]


def generate(prompt, max_new=20, temperature=0.0):
    """自回归生成: prefill (逐 token) + decode (采样)."""
    # 重置 KV cache
    for c in kv_cache:
        c["k"].zero_(); c["v"].zero_()

    ids = tokenizer.encode(prompt, return_tensors="pt").squeeze(0).tolist()

    # Prefill: 逐 token 跑 prompt, 填充 KV cache
    for pos, tid in enumerate(ids):
        x = emb_w[tid].cuda().half().unsqueeze(0)  # [1, H]
        logits = forward_token(x, pos)              # [1, VOCAB]

    # Decode: 采样生成新 token
    for _ in range(max_new):
        if temperature > 0:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            next_id = torch.multinomial(probs.squeeze(0), 1).item()
        else:
            next_id = logits.argmax(dim=-1).item()

        ids.append(next_id)
        if next_id == tokenizer.eos_token_id:
            break

        pos = len(ids) - 1
        x = emb_w[next_id].cuda().half().unsqueeze(0)
        logits = forward_token(x, pos)

    return ids


# ============================================================
# 主程序: 生成 + 对比 HF + 计时
# ============================================================
if __name__ == "__main__":
    print("\n=== Phase 4: TileLang 完整推理 (KV Cache) ===\n")

    prompts = [
        "The capital of France is",
        "Python is a programming language",
        "The largest planet in our solar system",
    ]

    for p in prompts:
        # TileLang 生成
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tl_ids = generate(p, max_new=20, temperature=0.0)
        torch.cuda.synchronize()
        tl_time = time.perf_counter() - t0
        tl_text = tokenizer.decode(tl_ids, skip_special_tokens=True)

        # HF 生成 (greedy)
        ids = tokenizer.encode(p, return_tensors="pt").cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            hf_out = model.generate(ids, max_new_tokens=20, do_sample=False)
        torch.cuda.synchronize()
        hf_time = time.perf_counter() - t0
        hf_text = tokenizer.decode(hf_out[0], skip_special_tokens=True)

        match = tl_ids == hf_out[0].tolist()
        status = "PASS" if match else "FAIL"
        print(f"[Prompt] {p}")
        print(f"  TileLang: {tl_text}")
        print(f"  HF:       {hf_text}")
        print(f"  {status} | TL {tl_time:.2f}s vs HF {hf_time:.2f}s\n")
