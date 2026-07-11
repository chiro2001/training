import torch, torch.nn.functional as F, json
from transformers import AutoModelForCausalLM
from kernel_rmsnorm_rope import precompute_rope_freqs, apply_rotary_emb
from kernel_gemm import TileLangGemm

with open("config.json") as f: CFG = json.load(f)
H=576; I=1536; NH=9; NK=3; HD=64; KV=192

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float16, device_map="cpu")
hf_layer = model.model.layers[0].cuda().half().eval()

kernels = {
    "q": TileLangGemm("q_vfy", H, H, 1),
    "k": TileLangGemm("k_vfy", KV, H, 1),
    "v": TileLangGemm("v_vfy", KV, H, 1),
    "o": TileLangGemm("o_vfy", H, H, 1),
}

w = {k: getattr(hf_layer.self_attn, k+"_proj").weight.data.clone().cuda().half() for k in ["q","k","v","o"]}
w["input_ln"] = hf_layer.input_layernorm.weight.data.clone()
cos, sin = precompute_rope_freqs(HD)
cos = cos.cuda().half(); sin = sin.cuda().half()

x = torch.randn(1, 1, H, dtype=torch.float16, device="cuda")
pos = torch.tensor([[0]], device="cuda")

def rms_norm(x, w):
    rms = torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
    return (x.float() / rms * w.cuda().half()).half()

with torch.no_grad():
    residual = x.squeeze(0)
    normed = rms_norm(residual, w["input_ln"])
    q = kernels["q"](w["q"], normed)
    k = kernels["k"](w["k"], normed)
    v = kernels["v"](w["v"], normed)
    q = q.view(1, NH, 1, HD); k = k.view(1, NK, 1, HD); v = v.view(1, NK, 1, HD)
    q = apply_rotary_emb(q, cos, sin, pos); k = apply_rotary_emb(k, cos, sin, pos)
    k = k.repeat_interleave(NH//NK, dim=1); v = v.repeat_interleave(NH//NK, dim=1)
    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn_out = attn_out.transpose(1,2).contiguous().view(1, H)
    attn_out = kernels["o"](w["o"], attn_out)
    y_ours = (residual + attn_out).unsqueeze(0)

cos_hf = cos[:1].repeat_interleave(2, dim=-1).unsqueeze(1)
sin_hf = sin[:1].repeat_interleave(2, dim=-1).unsqueeze(1)
with torch.no_grad():
    y_hf = hf_layer(x.clone(), position_embeddings=(cos_hf, sin_hf))[0]

err = (y_ours.float() - y_hf.float()).abs().max().item()
print(f"Attention only max err: {err:.6f}")
if err < 0.01: print("PASS")
else: print("FAIL")
