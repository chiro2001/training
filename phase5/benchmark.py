"""
Phase 5: 单 block vs 多 block MegaKernel 对比
"""
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch, torch.nn.functional as F, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
import warnings; warnings.filterwarnings("ignore")
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

from torch.utils.cpp_extension import load

H=576; I=1536; NH=9; NK=3; HD=64; KV=192; NL=30; VOCAB=49152
MAX_SEQ=2048

this_dir = os.path.dirname(os.path.abspath(__file__))

print("Compiling MegaKernel (single-block)...")
mk1 = load(name="megakernel", sources=[os.path.join(this_dir, "megakernel.cu")],
           extra_cuda_cflags=["-arch=sm_75", "-O3"], verbose=False)

print("Compiling MegaKernel (multi-block)...")
mk2 = load(name="megakernel_multi", sources=[os.path.join(this_dir, "megakernel_multi.cu")],
           extra_cuda_cflags=["-arch=sm_75", "-O3"], verbose=False)

print("Loading SmolLM2-135M...")
model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float16,
    device_map="cpu", low_cpu_mem_usage=True).cuda().half().eval()
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

def stack_weight(path):
    parts = path.split(".")
    def get_w(i):
        obj = model.model.layers[i]
        for p in parts: obj = getattr(obj, p)
        return obj.weight.data.clone()
    return torch.stack([get_w(i) for i in range(NL)]).contiguous()

q_w   = stack_weight("self_attn.q_proj").cuda()
k_w   = stack_weight("self_attn.k_proj").cuda()
v_w   = stack_weight("self_attn.v_proj").cuda()
o_w   = stack_weight("self_attn.o_proj").cuda()
gate_w= stack_weight("mlp.gate_proj").cuda()
up_w  = stack_weight("mlp.up_proj").cuda()
down_w= stack_weight("mlp.down_proj").cuda()
norm_w= torch.stack([
    torch.stack([model.model.layers[i].input_layernorm.weight.data.clone(),
                 model.model.layers[i].post_attention_layernorm.weight.data.clone()])
    for i in range(NL)
]).contiguous().cuda()
fnorm_w = model.model.norm.weight.data.clone().cuda()
lm_w    = model.lm_head.weight.data.clone().cuda()
emb_w   = model.model.embed_tokens.weight.data.clone().cuda()

theta = 100000.0
freqs = 1.0 / (theta ** (torch.arange(0, HD, 2).float() / HD))
t = torch.arange(MAX_SEQ, dtype=torch.float32)
freqs = torch.outer(t, freqs)
cos_tbl = freqs.cos().contiguous().cuda()
sin_tbl = freqs.sin().contiguous().cuda()

k_cache1 = torch.zeros(NL, NK, MAX_SEQ, HD, dtype=torch.float16, device="cuda")
v_cache1 = torch.zeros(NL, NK, MAX_SEQ, HD, dtype=torch.float16, device="cuda")
k_cache2 = k_cache1.clone()
v_cache2 = v_cache1.clone()


def forward_single(token_id, position):
    logits = torch.empty(VOCAB, dtype=torch.float32, device="cuda")
    mk1.launch(q_w,k_w,v_w,o_w,gate_w,up_w,down_w,norm_w,fnorm_w,lm_w,emb_w,
               k_cache1,v_cache1,logits, token_id,position,position+1, cos_tbl,sin_tbl)
    torch.cuda.synchronize()
    return logits

def forward_multi(token_id, position):
    logits = torch.empty(VOCAB, dtype=torch.float32, device="cuda")
    mk2.launch(q_w,k_w,v_w,o_w,gate_w,up_w,down_w,norm_w,fnorm_w,lm_w,emb_w,
               k_cache2,v_cache2,logits, token_id,position,position+1, cos_tbl,sin_tbl)
    return logits


def generate(forward_fn, kc, vc, prompt, max_new=20):
    kc.zero_(); vc.zero_()
    ids = tokenizer.encode(prompt, return_tensors="pt").squeeze(0).tolist()
    for pos, tid in enumerate(ids):
        logits = forward_fn(tid, pos)
    for _ in range(max_new):
        next_id = logits.argmax().item()
        ids.append(next_id)
        if next_id == tokenizer.eos_token_id: break
        logits = forward_fn(next_id, len(ids)-1)
    return ids


if __name__ == "__main__":
    print("\n=== Phase 5: 单 block vs 多 block 对比 ===\n")

    prompts = [
        "The capital of France is",
        "Python is a programming language",
        "The largest planet in our solar system",
    ]

    for p in prompts:
        # HF reference
        ids = tokenizer.encode(p, return_tensors="pt").cuda()
        with torch.no_grad():
            hf_out = model.generate(ids, max_new_tokens=20, do_sample=False)
        hf_text = tokenizer.decode(hf_out[0], skip_special_tokens=True)

        # Single-block
        s_ids = generate(forward_single, k_cache1, v_cache1, p)
        s_text = tokenizer.decode(s_ids, skip_special_tokens=True)
        s_match = s_ids == hf_out[0].tolist()

        # Multi-block
        m_ids = generate(forward_multi, k_cache2, v_cache2, p)
        m_text = tokenizer.decode(m_ids, skip_special_tokens=True)
        m_match = m_ids == hf_out[0].tolist()

        print(f"[Prompt] {p}")
        print(f"  Single: {s_text} [{'PASS' if s_match else 'FAIL'}]")
        print(f"  Multi:  {m_text} [{'PASS' if m_match else 'FAIL'}]")
        print()

    # 性能对比
    print("=== 单 token 性能 (50 次平均) ===")
    k_cache1.zero_(); v_cache1.zero_()
    k_cache2.zero_(); v_cache2.zero_()

    # warmup
    for _ in range(5):
        forward_single(0, 0)
        forward_multi(0, 0)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50): forward_single(0, 0)
    torch.cuda.synchronize()
    s_ms = (time.perf_counter() - t0) / 50 * 1000

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50): forward_multi(0, 0)
    torch.cuda.synchronize()
    m_ms = (time.perf_counter() - t0) / 50 * 1000

    print(f"  Single-block (1 SM):  {s_ms:.2f} ms/token  ({1000/s_ms:.0f} tok/s)")
    print(f"  Multi-block  (40 SM): {m_ms:.2f} ms/token  ({1000/m_ms:.0f} tok/s)")
    print(f"  Phase 4 TileLang:    54.76 ms/token  (18 tok/s)")
    print(f"  Phase 4 HF cuBLAS:   51.52 ms/token  (19 tok/s)")
    print(f"  Speedup multi vs single: {s_ms/m_ms:.1f}x")
    print(f"  Speedup multi vs Phase4: {54.76/m_ms:.1f}x")
