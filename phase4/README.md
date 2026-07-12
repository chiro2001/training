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

## 文件结构

| 文件 | 用途 |
|------|------|
| `config.json` | 模型架构参数 |
| `kernel_gemm.py` | TileLang GEMM kernel (7 个 shape, JIT 编译, 30 层共享) |
| `kernel_rmsnorm_rope.py` | RMSNorm + RoPE (PyTorch 实现) |
| `verify_attention.py` | 单层 Attention 对比 HF |
| `forward.py` | 完整单层 forward (Attention + MLP) 对比 HF |
| `verify_generation.py` | Layer 0 TileLang 验证 + HF 生成 |
| `benchmark.py` | 30 层 TileLang forward vs cuBLAS (单次, 无生成) |
| `inference.py` | 30 层 TileLang + KV Cache 自回归生成 |

## 运行

```bash
rsync -avz phase4/ Kaggle:/kaggle/working/phase4/
ssh Kaggle
cd /kaggle/working/phase4

# 单层验证
python verify_attention.py
python forward.py

# 30 层 forward + 性能对比
python benchmark.py

# 完整推理 (KV Cache 自回归生成)
python inference.py
```
