# Phase 2: TileLang — 声明式 Tiling

## 目标

把 Phase 1 里手写的 CUDA kernel 翻译成 TileLang DSL。
理解 TileLang 的抽象层次：你描述「数据怎么切、怎么搬、怎么算」，编译器替你生成 shared memory、寄存器分配、同步指令。

## CUDA → TileLang 对照表

| Phase 1 CUDA | TileLang | 含义 |
|---|---|---|
| `<<<blocks, threads>>>` | `T.Kernel(..., threads=N)` | launch 配置 |
| `blockIdx.x/y` | `bx, by` (Kernel 内的循环变量) | block 索引 |
| `threadIdx.x/y` | 不出现 (编译器自动管理) | 线程不再显式 |
| `__shared__ float As[16][16]` | `T.alloc_shared((16,16), dtype="float16")` | shared memory |
| `float sum = 0;` (寄存器) | `T.alloc_fragment((16,16), dtype="float32")` | 寄存器块 |
| `As[...] = A[...]` (协作搬) | `T.copy(A[...], A_shared)` | 数据搬运 |
| `sum += As[...][i] * Bs[i][...]` | `T.gemm(A_shared, B_shared, C_frag)` | 矩阵乘 |
| `__syncthreads()` | 不出现在代码里 (编译器自动插入) | barrier |
| `for(t=0; t<K; t+=16)` (手动循环) | `for k in T.Pipelined(K/16, num_stages=2)` | 软件流水线 |
| 手动 pad shared memory | 编译器自动做 (bank padding) | swizzle |

## 练习

| # | 练习 | 内容 |
|---|------|------|
| 2.1 | 基础 GEMM | 用 TileLang 写 tiled matmul, 对比 Phase 1 的 CUDA |
| 2.2 | 多精度 | FP16/INT8, 一键换类型 |
| 2.3 | 自动调优 | `T.autotune` 搜索最优 tile size |

## T4 兼容性说明

TileLang 0.1.12 pip wheel 的 FP16 路径在 T4 (SM 7.5) 上可用，但以下场景不可用：
- **FP32 kernel** — 生成的 SM80 MMA 指令 `SM80_16x8x8_F32TF32F32F32_TN` 在 SM 7.5 上 crash
- **多次编译** — 第二次编译可能用到前次缓存的 SM80 代码
- **工作模式**：每个脚本只编译一个 FP16 kernel，清缓存独立运行

Phase 4 将严格遵循「单脚本单 kernel」模式做 LLM 推理。

## 在 Kaggle 上运行

```bash
rsync -avz phase2/ Kaggle:/kaggle/working/phase2/
ssh Kaggle
cd /kaggle/working/phase2
# 只跑 FP16 单 kernel
python exercise_01_tilelang_basics.py
```
