# Phase 4: TileLang LLM 推理 (SmolLM2-135M)

## 目标

用 TileLang FP16 GEMM kernel + PyTorch 算子，跑通 SmolLM2-135M 的完整 forward。
每个 GEMM kernel 独立编译 (T4 兼容)，PyTorch 搭桥做归一化、注意力、激活函数。

## SmolLM2-135M 架构

```
Input [1, 576]
  │
  └→ Embedding [1,576]
       │
       └→ ×30 layers:
            ├── input_layernorm:    RMSNorm(576)
            ├── self_attn:
            │   ├── q_proj:  Linear(576→576)   TileLang GEMM
            │   ├── k_proj:  Linear(576→192)   TileLang GEMM
            │   ├── v_proj:  Linear(576→192)   TileLang GEMM
            │   ├── RoPE on Q, K                PyTorch
            │   ├── Scaled Dot-Product Attn     PyTorch
            │   └── o_proj:  Linear(576→576)   TileLang GEMM
            ├── post_attention_layernorm: RMSNorm(576)
            └── mlp:
                ├── gate_proj: Linear(576→1536) TileLang GEMM
                ├── up_proj:   Linear(576→1536) TileLang GEMM
                ├── silu(gate) * up              PyTorch
                └── down_proj: Linear(1536→576) TileLang GEMM
       │
       └→ final_norm: RMSNorm(576)
       └→ lm_head: Linear(576→49152)            PyTorch (只用一次)
```

## TileLang 覆盖的 GEMM

| Kernel | Shape | 脚本 |
|--------|-------|------|
| q_proj | [576, 576] × [1, 576]^T | kernel_qkv.py |
| k_proj | [192, 576] × [1, 576]^T | kernel_qkv.py |
| v_proj | [192, 576] × [1, 576]^T | kernel_qkv.py |
| o_proj | [576, 576] × [1, 576]^T | kernel_attn_out.py |
| gate_proj | [1536, 576] × [1, 576]^T | kernel_mlp.py |
| up_proj | [1536, 576] × [1, 576]^T | kernel_mlp.py |
| down_proj | [576, 1536] × [1, 1536]^T | kernel_mlp.py |

## 运行

```bash
rsync -avz phase4/ Kaggle:/kaggle/working/phase4/
ssh Kaggle
cd /kaggle/working/phase4

# 逐 kernel 编译验证
python kernel_qkv.py
python kernel_attn_out.py
python kernel_mlp.py

# 全模型 forward
python forward.py
```
