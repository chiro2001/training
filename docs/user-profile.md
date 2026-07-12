# 用户画像 & 学习进度 (Agent Continuation Guide)

## 个人信息

- **姓名**: chiro2001
- **邮箱**: chiro2001@163.com
- **公司**: 华为计算产品线
- **岗位职责**: 鲲鹏芯片软硬结合优化开发工程师，为 N/N+1/N+2 代芯片提供负载输入和优化创新
- **技术背景**: C/C++ 专家(5+年)，ARM NEON/SVE 汇编级优化经验，写过 SVE GEMM(外积 fmla(indexed)，packing，dual-buffer，cache-aware tiling，8x 加速)

## 学习目标

- **主方向**: AI 算子开发（GPU CUDA + Ascend NPU），最终落地到 vllm + vllm_ascend
- **动机**: 个人发展、知识广度深度提升，从 CPU 优化扩展到 AI 框架开发
- **原话**: "需要具备AI相关开发的基础乃至深入开发知识技能和经验"

## 学习风格

- 先由 Agent 搭建完整练习环境，在远程 GPU 上跑通验证，然后用户对照代码和结果提问
- 需要 Agent 控制节奏——Agent 容易做得太快，用户需要停下来消化
- 偏重概念理解（为什么这样设计）而不是只给代码
- 关注和自身芯片优化经验的对照（GPU 概念和 CPU/ARM 概念的映射）
- 喜欢对比分析（CUDA vs TileLang vs CUTLASS vs SVE）
- **交流语言**: 中文，简洁直接，禁止 emoji

## 已完成学习 (Phase 0-4)

### Phase 0: PyTorch 框架基础
- Exercise 0.1: `torch.autograd.Function` — forward/backward 模式，链式法则，gradcheck
- Exercise 0.2: DispatchKeySet 体系，从 Python → C++ dispatcher → CUDA kernel 的调用链路
- Exercise 0.3: `TORCH_LIBRARY` + `pybind11` C++ 扩展，编译成 .so 注册到 PyTorch
- **踩坑**: Kaggle 环境 PATH 问题、Tensor.key_set() 版本兼容、C++ autograd API 在 PyTorch 2.10 的差异

### Phase 1: CUDA 核心编程 (8 exercises)
- 1.1 vector_add: grid/block/thread 层级，grid-stride loop
- 1.2 matmul_naive: global memory bottleneck (299 GFLOPs vs T4 8100 峰值)
- 1.3 matmul_tiled: shared memory tiling，__syncthreads() barrier
- 1.4 bank_conflict: 32 bank 结构，padding 消除 71x 性能损失
- 1.5 warp_reduce: __shfl_down_sync 替代 shared memory 归约
- 1.6 tensor_core: wmma::fragment，load_matrix_sync / mma_sync / store_matrix_sync
- 1.7 CUTLASS FP16: 一行模板配置，编译器生成全部优化 (2.7 TFLOPs)
- 1.8 CUTLASS INT8: int8_t → int32 accumulate (8.0 TOPS)

### Phase 2: TileLang 声明式 Tiling (概念分析)
- T4 兼容性问题: pip 版 TileLang 0.1.12 内置 SM80 MMA 指令，FP32 路径在 T4(SM7.5) 不可用
- 解决办法: 全部使用 FP16 kernel，每脚本单次编译
- API: T.Kernel / T.alloc_shared / T.alloc_fragment / T.gemm / T.Pipelined / T.copy
- **核心转变**: 从"管理线程"到"描述数据块"，编译器自动生成线程分配、同步、bank padding

### Phase 3: vllm 源码分析
- 注册体系: STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) 模式
- RMS Norm 融合 kernel: 一次 launch 完成 add + norm + quant
- KV Cache 管理: reshape_and_cache kernel (paged block layout)
- 激活融合: silu_and_mul 融合 silu + gate multiply + FP8 quant

### Phase 4: SmolLM2-135M TileLang 推理
- 7 个 TileLang GEMM kernel (q/k/v/o/gate/up/down) 编译一次，30 层共享
- 逐步骤验证通过 (RMSNorm → QKV → RoPE → GQA → Attn → Oproj → MLP)
- 端到端性能: TileLang 45.3ms vs cuBLAS 45.8ms (1.0x)
- 生成结果: "The capital of France is Paris..." 等 3/3 正确
- benchmark.py 包含逐 kernel 延迟对比和完整 30 层性能

## 技术环境

- **开发机**: /home/chiro/projects/infer/learning/
- **远程 GPU**: Kaggle Notebook (2x T4, SM 7.5), 通过 Zrok SSH 隧道连接
- **SSH**: ~/.ssh/config Host Kaggle → 127.0.0.1:9191
- **Git**: 仓库 https://github.com/chiro2001/training
- **环境脚本**: kaggle-start.sh（自动推送 notebook + 启动 SSH 隧道）
- **CUDA**: Kaggle 环境 CUDA 13.0, PyTorch 2.10, TileLang 0.1.12

## 待学习方向 (Phase N)

1. **vllm_ascend 源码分析** — vllm 如何适配 Ascend NPU
2. **Ascend C 算子开发** — CANN 仿真器使用，Ascend C 编程模型（Cube + Vector）
3. **量化算子** — Weight-Only Quantization (AWQ/GPTQ), INT8 KV Cache, FP8
4. **MoE 架构** — vllm 的 fused_moe kernel 分析

## 偏好和习惯

- 喜欢逐步对照学习（CUDA vs TileLang vs SVE）
- 关注"为什么这样设计"多于"怎么写代码"
- 偏好在远程 Kaggle GPU 上跑通后，再在本地阅读和分析代码
- 不喜欢 MindSpore（明确拒绝），倾向开源路线（vllm + vllm_ascend）
- 在意代码质量：注释必要的保留、输出安静、git 管理
