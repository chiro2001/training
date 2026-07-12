"""
Phase 5: MegaKernel 推理 — 单次 kernel launch 完整 forward
============================================================
"""

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch, torch.nn.functional as F, time, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
import warnings; warnings.filterwarnings("ignore")
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

from torch.utils.cpp_extension import load

# ============================================================
# 常量 (SmolLM2-135M)
# ============================================================
H=576; I=1536; NH=9; NK=3; HD=64; KV=192; NL=30; VOCAB=49152
MAX_SEQ=2048

# ============================================================
# 编译 CUDA MegaKernel
# ============================================================
print("Compiling MegaKernel...")
this_dir = os.path.dirname(os.path.abspath(__file__))
mk = load(
    name="megakernel",
    sources=[os.path.join(this_dir, "megakernel.cu")],
    extra_cuda_cflags=["-arch=sm_75", "-O3"],
    verbose=False,
)

# ============================================================
# 加载模型 + 提取权重
# ============================================================
print("Loading SmolLM2-135M...")
model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float16,
    device_map="cpu", low_cpu_mem_usage=True).cuda().half().eval()
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

# 打包 30 层权重为连续 tensor
def stack_weight(attr_path):
    """attr_path: dotted path like 'self_attn.q_proj'"""
    parts = attr_path.split(".")
    def get_weight(i):
        obj = model.model.layers[i]
        for p in parts:
            obj = getattr(obj, p)
        return obj.weight.data.clone()
    return torch.stack([get_weight(i) for i in range(NL)]).contiguous()

q_w    = stack_weight("self_attn.q_proj").contiguous()
k_w    = stack_weight("self_attn.k_proj").contiguous()
v_w    = stack_weight("self_attn.v_proj").contiguous()
o_w    = stack_weight("self_attn.o_proj").contiguous()
gate_w = stack_weight("mlp.gate_proj").contiguous()
up_w   = stack_weight("mlp.up_proj").contiguous()
down_w = stack_weight("mlp.down_proj").contiguous()

# norm weights: [NL, 2, H]
norm_w = torch.stack([
    torch.stack([model.model.layers[i].input_layernorm.weight.data.clone(),
                 model.model.layers[i].post_attention_layernorm.weight.data.clone()])
    for i in range(NL)
]).contiguous()

fnorm_w = model.model.norm.weight.data.clone()
lm_w    = model.lm_head.weight.data.clone()
emb_w   = model.model.embed_tokens.weight.data.clone()

# RoPE 预计算
theta = 100000.0
freqs = 1.0 / (theta ** (torch.arange(0, HD, 2).float() / HD))
t = torch.arange(MAX_SEQ, dtype=torch.float32)
freqs = torch.outer(t, freqs)
cos_tbl = freqs.cos().contiguous()
sin_tbl = freqs.sin().contiguous()

# KV Cache
k_cache = torch.zeros(NL, NK, MAX_SEQ, HD, dtype=torch.float16, device="cuda")
v_cache = torch.zeros(NL, NK, MAX_SEQ, HD, dtype=torch.float16, device="cuda")

# 全部移到 GPU
all_weights = [q_w, k_w, v_w, o_w, gate_w, up_w, down_w, norm_w, fnorm_w, lm_w, emb_w]
for i in range(len(all_weights)):
    all_weights[i] = all_weights[i].cuda()
q_w, k_w, v_w, o_w, gate_w, up_w, down_w, norm_w, fnorm_w, lm_w, emb_w = all_weights
cos_tbl = cos_tbl.cuda()
sin_tbl = sin_tbl.cuda()


# ============================================================
# MegaKernel forward (单 token)
# ============================================================
def mk_forward(token_id, position):
    """单 token forward, 返回 logits [VOCAB]."""
    seq_len = position + 1
    logits = torch.empty(VOCAB, dtype=torch.float32, device="cuda")
    mk.launch(
        q_w, k_w, v_w, o_w, gate_w, up_w, down_w,
        norm_w, fnorm_w, lm_w, emb_w,
        k_cache, v_cache, logits,
        token_id, position, seq_len,
        cos_tbl, sin_tbl,
    )
    torch.cuda.synchronize()
    return logits


# ============================================================
# 自回归生成
# ============================================================
def generate(prompt, max_new=20, temperature=0.0):
    # 重置 KV cache
    k_cache.zero_()
    v_cache.zero_()

    ids = tokenizer.encode(prompt, return_tensors="pt").squeeze(0).tolist()

    # Prefill (逐 token)
    for pos, tid in enumerate(ids):
        logits = mk_forward(tid, pos)

    # Decode (采样)
    for _ in range(max_new):
        if temperature > 0:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
        else:
            next_id = logits.argmax().item()

        ids.append(next_id)
        if next_id == tokenizer.eos_token_id:
            break

        pos = len(ids) - 1
        logits = mk_forward(next_id, pos)

    return ids


# ============================================================
# 验证 + 性能对比
# ============================================================
if __name__ == "__main__":
    print("\n=== Phase 5: MegaKernel 推理 ===\n")

    prompts = [
        "The capital of France is",
        "Python is a programming language",
        "The largest planet in our solar system",
    ]

    for p in prompts:
        # MegaKernel 生成
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mk_ids = generate(p, max_new=20, temperature=0.0)
        torch.cuda.synchronize()
        mk_time = time.perf_counter() - t0
        mk_text = tokenizer.decode(mk_ids, skip_special_tokens=True)

        # HF 生成 (greedy)
        ids = tokenizer.encode(p, return_tensors="pt").cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            hf_out = model.generate(ids, max_new_tokens=20, do_sample=False)
        torch.cuda.synchronize()
        hf_time = time.perf_counter() - t0
        hf_text = tokenizer.decode(hf_out[0], skip_special_tokens=True)

        match = mk_ids == hf_out[0].tolist()
        status = "PASS" if match else "FAIL"
        print(f"[Prompt] {p}")
        print(f"  MegaKernel: {mk_text}")
        print(f"  HF:         {hf_text}")
        print(f"  {status} | MK {mk_time:.2f}s vs HF {hf_time:.2f}s\n")

    # 单 token 性能对比
    print("=== 单 token 性能 (50 次平均) ===")
    k_cache.zero_(); v_cache.zero_()
    # warmup
    for _ in range(5):
        mk_forward(0, 0)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(50):
        mk_forward(0, 0)
    torch.cuda.synchronize()
    mk_ms = (time.perf_counter() - t0) / 50 * 1000

    print(f"  MegaKernel:  {mk_ms:.2f} ms/token  ({1000/mk_ms:.0f} tok/s)")
    print(f"  Phase 4 TL:  54.76 ms/token  (18 tok/s)")
    print(f"  Phase 4 HF:  51.52 ms/token  (19 tok/s)")
    print(f"  MegaKernel vs Phase 4: {54.76/mk_ms:.1f}x speedup")
