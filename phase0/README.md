# Phase 0: AI 框架基础 —— 算子在框架中的位置

## 目标

理解一个 Python 调用（如 `torch.add(x, y)`）如何穿过 Python 层 → C++ dispatcher → CUDA kernel 的完整调用链。
这是编写高性能算子的前提：你必须知道你的代码运行在框架调度栈的哪一层。

## 学习路线

```
Phase 0 (本阶段)       Phase 1             Phase 2              Phase N
PyTorch 框架基础  →   CUDA 核心编程   →   实战算子开发    →   vllm + vllm_ascend
(autograd/dispatch)   (2x T4 on Kaggle)   (LayerNorm/FA)       (开源推理引擎)
```

后续 Ascend 侧通过 **vllm_ascend** 开源项目接入，不走 MindSpore。

## 你的背景映射

| 你已有的芯片优化经验 | → 框架对应概念 |
|---|---|
| 指令流水线各级的作用 | 框架调度栈：Python → C++ dispatcher → kernel launch → GPU 执行 |
| 编译器 IR 层级（AST → IR → 汇编） | PyTorch 的计算图 → Autograd → ATen dispatch → CUDA kernel |
| 硬件抽象层 (HAL) | ATen 的 device-agnostic 抽象 → CPU/CUDA/XPU/NPU 后端 |

## 练习清单

| # | 练习 | 核心概念 | 难度 |
|---|------|----------|------|
| 0.1 | GELU via autograd.Function | 计算图、自动微分、反向传播链式法则 | ★★ |
| 0.2 | 算子分发链路追踪 | Dispatch Key、ATen registry、backend fallback | ★★★ |
| 0.3 | C++/CUDA 自定义算子 | torch.utils.cpp_extension、TORCH_LIBRARY、kernel 注册 | ★★★ |

## 在 Kaggle 上运行

```bash
# 同步到 Kaggle
rsync -avz phase0/ Kaggle:/kaggle/working/phase0/

# SSH 登录 Kaggle，进入目录
ssh Kaggle
cd /kaggle/working/phase0

# 运行各练习
python exercise_01_autograd/gelu_autograd.py
python exercise_02_dispatch/dispatch_trace.py
cd exercise_03_cpp_extension && python test_cpp_op.py
```
