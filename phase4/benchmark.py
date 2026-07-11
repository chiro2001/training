"""
Phase 4.7: 端到端推理性能 — TileLang 30层 vs HuggingFace cuBLAS
"""

import torch, torch.nn.functional as F, time, os, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from kernel_rmsnorm_rope import precompute_rope_freqs, apply_rotary_emb
from kernel_gemm import TileLangGemm

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
with open("config.json") as f: CFG = json.load(f)
H=576; I=1536; NH=9; NK=3; HD=64; KV=192; NL=30

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float16).cuda().eval()

print("Compiling TileLang GEMM kernels...")
ker = {
    "q": TileLangGemm("bf_q", H, H, 1), "k": TileLangGemm("bf_k", KV, H, 1),
    "v": TileLangGemm("bf_v", KV, H, 1), "o": TileLangGemm("bf_o", H, H, 1),
    "gate": TileLangGemm("bf_g", I, H, 1), "up": TileLangGemm("bf_u", I, H, 1),
    "down": TileLangGemm("bf_d", H, I, 1),
}

cos, sin = precompute_rope_freqs(HD)
cos=cos.cuda().half(); sin=sin.cuda().half()
pos0 = torch.tensor([[0]], device="cuda")

# All 30 layer weights
lw = []
for i in range(NL):
    l = model.model.layers[i]
    w = {k: getattr(l.self_attn, k+"_proj").weight.data for k in ["q","k","v","o"]}
    w.update({k: getattr(l.mlp, k+"_proj").weight.data for k in ["gate","up","down"]})
    w["iln"]=l.input_layernorm.weight.data; w["pln"]=l.post_attention_layernorm.weight.data
    lw.append(w)
fn_w = model.model.norm.weight.data; lm_w = model.lm_head.weight.data

def rms(x, w):
    return (x.float()/torch.sqrt(x.float().pow(2).mean(-1,keepdim=True)+1e-5)*w.cuda().half()).half()

def tl_forward(x):
    for w in lw:
        r=x; n=rms(r,w["iln"])
        q=ker["q"](w["q"],n); k=ker["k"](w["k"],n); v=ker["v"](w["v"],n)
        q=q.view(1,NH,1,HD); k=k.view(1,NK,1,HD); v=v.view(1,NK,1,HD)
        q=apply_rotary_emb(q,cos,sin,pos0); k=apply_rotary_emb(k,cos,sin,pos0)
        k=k.repeat_interleave(NH//NK,dim=1); v=v.repeat_interleave(NH//NK,dim=1)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        a=a.transpose(1,2).contiguous().view(1,H); a=ker["o"](w["o"],a); x=r+a
        r=x; n=rms(r,w["pln"])
        g=ker["gate"](w["gate"],n); u=ker["up"](w["up"],n)
        m=(F.silu(g.float())*u.float()).half(); x=r+ker["down"](w["down"],m)
    x = (x.float()/torch.sqrt(x.float().pow(2).mean(-1,keepdim=True)+1e-5)*fn_w.cuda().half()).half()
    return F.linear(x, lm_w.cuda().half())

# HF forward — use model's own generate for correct RoPE handling
def hf_forward(emb):
    out = model.model(inputs_embeds=emb)
    return model.lm_head(out[0])

# Verify
ids = torch.tensor([[0]], device="cuda")
emb = model.model.embed_tokens(ids).half()
x = emb.squeeze(0)
with torch.no_grad():
    tl = tl_forward(x); hf = hf_forward(emb).squeeze(0)
err = (tl.float()-hf.float()).abs().max().item()
print(f"30-layer verify: max err={err:.4f} {'PASS' if err<0.5 else 'FAIL'}")

# Benchmark
W, I_ = 5, 50
for _ in range(W): tl_forward(x.clone()); hf_forward(emb.clone())
torch.cuda.synchronize()

t0=time.perf_counter()
for _ in range(I_): tl_forward(x.clone())
torch.cuda.synchronize(); tl_ms=(time.perf_counter()-t0)/I_*1000

t0=time.perf_counter()
for _ in range(I_): hf_forward(emb.clone())
torch.cuda.synchronize(); hf_ms=(time.perf_counter()-t0)/I_*1000

print(f"\nTileLang 30-layer:  {tl_ms:.2f} ms/token  ({1000/tl_ms:.0f} tok/s)")
print(f"HF cuBLAS 30-layer: {hf_ms:.2f} ms/token  ({1000/hf_ms:.0f} tok/s)")
print(f"Ratio: {tl_ms/hf_ms:.1f}x")
