# Phase 1: CUDA 核心编程

## 目标

理解 GPU 上的线程模型，学会写能跑满 T4 张量核心的 CUDA kernel。
从向量加法到矩阵乘法分块，逐步掌握：线程怎么分工、数据怎么搬、为什么快。

## GPU 执行模型速览

```
Grid ──────── 一次 kernel launch 的所有线程
  ├── Block 0  ──── 驻留在一个 SM (流处理器) 上
  │   ├── Warp 0  (threads 0-31)   ← SIMT 锁步执行
  │   ├── Warp 1  (threads 32-63)
  │   └── ...
  ├── Block 1
  └── ...
```

## 练习

| # | 练习 | 核心概念 | 预期加速 |
|---|------|----------|---------|
| 1.1 | 向量加法 | grid/block/thread 索引计算, kernel launch 语法 | N/A |
| 1.2 | 朴素矩阵乘 | global memory latency, coalesced access | 1x (baseline) |
| 1.3 | 分块矩阵乘 | shared memory, tiling, thread coarsening | ~10-20x vs 1.2 |
| 1.4 | Bank 冲突 | shared memory 32-bank 布局, padding 消除冲突 | ~1.3x vs 1.3 |
| 1.5 | Warp 归约 | __shfl_down_sync, warp-level reduction | ~2x vs shared mem |

## 在 Kaggle 上编译运行

```bash
rsync -avz phase1/ Kaggle:/kaggle/working/phase1/
ssh Kaggle
cd /kaggle/working/phase1

nvcc -o ex1_vector_add    exercise_01_vector_add.cu    && ./ex1_vector_add
nvcc -o ex2_matmul_naive  exercise_02_matmul_naive.cu  && ./ex2_matmul_naive
nvcc -o ex3_matmul_tiled  exercise_03_matmul_tiled.cu  && ./ex3_matmul_tiled
nvcc -o ex4_bank_conflict exercise_04_bank_conflict.cu && ./ex4_bank_conflict
nvcc -o ex5_warp_reduce   exercise_05_warp_reduce.cu   && ./ex5_warp_reduce
```
