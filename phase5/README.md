# Phase 5: MegaKernel — 单次 launch 完整模型推理

## MegaKernel 概念

传统推理: CPU 逐个 launch 210 个 kernel (30 层 × 7 GEMM), 中间结果反复写回 HBM。
MegaKernel: 1 个 persistent kernel 跑完整个 forward, 激活值始终在 shared memory。

参考论文:
- Mirage Persistent Kernel (arXiv:2512.22219)
- AutoMegaKernel (arXiv:2606.09682) — 用 SmolLM2-135M 验证
- Ada-MK (arXiv:2605.11581) — kernel launch 占 14.6% 推理时间

## 设计

- **单 block, 1024 threads**: 激活值 576 FP16 = 1.15KB, 全部在 shared memory
- **权重流式加载**: 270MB 权重从 HBM 加载, 每次只加载一个 weight tile
- **零 HBM 往返**: 30 层全部算完后才写 logits 到 HBM
- **GEMV**: 每线程算 1 个输出元素, 串行 dot product (简化实现, 后续可优化)

## Shared Memory 布局 (~16KB)

```
x[H]           1.15KB  当前激活
normed[H]      1.15KB  RMSNorm 输出
q[H]           1.15KB  Q 向量
k[KV]          0.38KB  K 向量
v[KV]          0.38KB  V 向量
attn_out[H]    1.15KB  注意力输出
mlp_int[I]     3.07KB  MLP 中间结果
scores[MAX_SEQ] 8.0KB  attention scores (FP32, 单头)
reduction[32]   128B    归约工作区
```

## 文件

| 文件 | 用途 |
|------|------|
| `megakernel.cu` | CUDA kernel: 完整 SmolLM2-135M forward |
| `inference.py` | Python 封装 + 编译 + 验证 + 性能对比 |

## 运行

```bash
rsync -avz phase5/ Kaggle:/kaggle/working/phase5/
ssh Kaggle
cd /kaggle/working/phase5
python inference.py
```
