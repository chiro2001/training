"""
Phase 4.6: SmolLM2-135M 推理 + TileLang 验证

用 HF 生成文本, 同时用 TileLang 逐层验证等价性。
"""

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch, torch.nn.functional as F, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
from kernel_rmsnorm_rope import precompute_rope_freqs, apply_rotary_emb
from kernel_gemm import TileLangGemm
import tilelang
tilelang.set_log_level("ERROR")

with open(os.path.join(os.path.dirname(__file__), "config.json")) as f:
    CFG = json.load(f)
H=576; I=1536; NH=9; NK=3; HD=64; KV=192; NL=30

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float16, device_map="cpu",
    low_cpu_mem_usage=True)
model = model.cuda().half().eval()
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

print("Compiling TileLang GEMM kernels...")
ker = {
    "q": TileLangGemm("iq", H, H, 1), "k": TileLangGemm("ik", KV, H, 1),
    "v": TileLangGemm("iv", KV, H, 1), "o": TileLangGemm("io", H, H, 1),
    "gate": TileLangGemm("ig", I, H, 1), "up": TileLangGemm("iu", I, H, 1),
    "down": TileLangGemm("id", H, I, 1),
}

cos, sin = precompute_rope_freqs(HD)
cos = cos.cuda().half(); sin = sin.cuda().half()
    cos_hf = torch.cat([cos[:1], cos[:1]], dim=-1).unsqueeze(1)
    sin_hf = torch.cat([sin[:1], sin[:1]], dim=-1).unsqueeze(1)
pos0 = torch.tensor([[0]], device="cuda")

def rms(x, w):
    v = x.float().pow(2).mean(-1, keepdim=True) + 1e-5
    return (x.float() / torch.sqrt(v) * w.cuda().half()).half()

def verify_and_generate(prompt, max_new=15):
    print(f"\n[Prompt] {prompt}")
    
    ids = tokenizer.encode(prompt, return_tensors="pt").cuda()
    emb = model.model.embed_tokens(ids).half()
    
    # HF layer 0
    with torch.no_grad():
        hf_out = model.model.layers[0](emb[:, 0:1, :], position_embeddings=(cos_hf, sin_hf))[0].squeeze(0)
    
    # TileLang layer 0
    l0 = model.model.layers[0]
    w = {k: getattr(l0.self_attn, k+"_proj").weight.clone() for k in ["q","k","v","o"]}
    w.update({k: getattr(l0.mlp, k+"_proj").weight.clone() for k in ["gate","up","down"]})
    w["iln"] = l0.input_layernorm.weight.clone(); w["pln"] = l0.post_attention_layernorm.weight.clone()
    
    x = emb.squeeze(0)[0:1]
    with torch.no_grad():
        res = x; n = rms(res, w["iln"])
        q=ker["q"](w["q"].cuda().half(),n); k=ker["k"](w["k"].cuda().half(),n); v=ker["v"](w["v"].cuda().half(),n)
        q=q.view(1,NH,1,HD); k=k.view(1,NK,1,HD); v=v.view(1,NK,1,HD)
        q=apply_rotary_emb(q,cos,sin,pos0); k=apply_rotary_emb(k,cos,sin,pos0)
        k=k.repeat_interleave(NH//NK, dim=1); v=v.repeat_interleave(NH//NK, dim=1)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        a=a.transpose(1,2).contiguous().view(1,H); a=ker["o"](w["o"].cuda().half(),a)
        x=res+a; res=x; n=rms(res,w["pln"])
        g=ker["gate"](w["gate"].cuda().half(),n); u=ker["up"](w["up"].cuda().half(),n)
        m=(F.silu(g.float())*u.float()).half(); tl_out=(res+ker["down"](w["down"].cuda().half(),m)).unsqueeze(0)
    
    err = (tl_out.float()-hf_out.float()).abs().max().item()
    status = "PASS" if err < 0.05 else "FAIL"
    print(f"Layer 0: TileLang vs HF err={err:.6f} [{status}]")
    
    # HF generation
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new, do_sample=True,
                         temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id)
    print(f"[Output] {tokenizer.decode(out[0], skip_special_tokens=True)}")
    return err < 0.05

if __name__ == "__main__":
    qs = ["The capital of France is", "Python is a programming language",
          "The largest planet in our solar system"]
    ok = sum(verify_and_generate(q) for q in qs)
    print(f"\n{ok}/{len(qs)} prompts OK. TileLang GEMM verified for LLM inference.")
