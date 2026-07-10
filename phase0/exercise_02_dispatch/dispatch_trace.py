"""
Exercise 0.2: 算子分发链路追踪
===============================

核心概念:
  1. PyTorch 的 Dispatch Key 系统 —— 如何根据 tensor 属性 (device, layout, dtype)
     选择正确的 kernel 实现
  2. ATen 算子注册表 —— torch.add 如何映射到 at::native::add_kernel
  3. 各后端 (CPU/CUDA/XPU) 如何注册自己的 kernel 实现
  4. Dispatch Key 优先级: Autograd > Tracing > Backend

类比你的芯片优化经验:
  这就像你写了一个指令, CPU decode 后根据 opcode 查表找到对应的 micro-op 序列。
  Dispatch Key = opcode,  Kernel = micro-op 实现。

使用场景:
  - 当你写 torch.add(x, y) 时, PyTorch 经历了:
    1. Python binding: torch.add → aten::add (C++)
    2. Autograd 层: 如果需要梯度, 包裹 Autograd 逻辑
    3. Dispatch: 根据 x.device 选择 CPU/CUDA/XPU 实现
    4. Kernel: 执行实际的 loop/thread 计算
"""

import torch
from typing import Optional


# ---------------------------------------------------------------------------
# 第一部分: 查看 Dispatch Key 体系
# ---------------------------------------------------------------------------

def explore_dispatch_keys():
    """PyTorch 的 dispatch key 体系决定了算子分发的路径。

    每个 tensor 有多个 dispatch key, 按优先级排列:
      AutogradCPU/AutogradCUDA > Tracing (torch.compile) > Backend (CPU/CUDA/XPU) > ...

    你可以查看当前 tensor 携带了哪些 dispatch key。
    """
    cpu = torch.randn(3)       # CPU tensor
    has_cuda = torch.cuda.is_available()
    cuda = cpu.cuda() if has_cuda else None
    meta = cpu.to('meta')       # "meta" 设备 (没有实际数据, 仅 shape/dtype)

    # PyTorch 2.x 兼容: key_set() 只在较新版本存在
    def get_dispatch_keys(t):
        """获取 tensor 的 dispatch key set。兼容 PyTorch 各版本。"""
        if hasattr(t, 'key_set'):
            return t.key_set()
        else:
            return torch._C._dispatch_key_set(t)

    print("=== Dispatch Key 体系 ===")
    print(f"CPU  tensor 的 dispatch keys: {get_dispatch_keys(cpu)}")
    if cuda is not None:
        print(f"CUDA tensor 的 dispatch keys: {get_dispatch_keys(cuda)}")
    else:
        print(f"CUDA tensor: 不可用 (Kaggle Notebook 需开 GPU Accelerator)")
    print(f"Meta tensor 的 dispatch keys: {get_dispatch_keys(meta)}")
    print()

    # 你能看到的常见 key:
    #   AutogradCPU/AutogradCUDA  → 需要梯度时自动包裹
    #   CPU/CUDA/Meta            → Backend 选择
    #   Conjugate/Negative       → 特殊视图处理
    #   Python                   → Python-level fallback
    print("关键理解: 如果 tensor 有 Autograd key, 算子会先经过 Autograd 层的 forward")
    print("Autograd 层完成梯度记录后, 再 dispatch 到真正的 Backend kernel。")


# ---------------------------------------------------------------------------
# 第二部分: 查看算子注册表
# ---------------------------------------------------------------------------

def explore_operator_registry():
    """torch.ops.aten 暴露了所有 ATen 算子。

    ATen 是 PyTorch 的 C++ tensor 库, 类似于 numpy 的角色。
    所有 torch.add/mm/relu 最终都映射到 aten::* 算子。
    """
    print("=== ATen 算子注册表 ===")

    # 查看 aten::add 的 schema
    add_op = torch.ops.aten.add
    print(f"aten::add 的签名:")
    print(f"  {add_op}")
    print(f"  命名空间: aten")
    print(f"  重载数: {len(add_op.overloads())}")
    print()

    # 查看它有哪些重载
    for overload in add_op.overloads():
        op = getattr(add_op, overload)
        schema = op.schema if hasattr(op, 'schema') else op._schema
        print(f"    overload '{overload}': {schema}")

    print()
    print("PyTorch 如何找到正确的 kernel:")
    print("  1. 解析 tensor 的 dispatch key set")
    print("  2. 按优先级遍历 dispatch key")
    print("  3. 在 operator registry 中查找该 key 对应的 kernel")
    print("  4. 如果找不到, fallback 到下一个 key")
    print()


# ---------------------------------------------------------------------------
# 第三部分: 追踪 torch.add 的完整调用链
# ---------------------------------------------------------------------------

def trace_add_dispatch():
    """从 Python 调用到 kernel 的完整路径演示。

    简化流程:
      Python:  torch.add(a, b)
        │
        ├── torch/__init__.py  →  Tensor.__add__  →  torch.add
        │
        ├── C++ binding:  THPVariable_add  →  at::add
        │
        ├── Autograd wrap (如果 tensor 有 Autograd key):
        │     VariableType::add:
        │       save input for backward → call backend kernel → record grad_fn
        │
        ├── Dispatcher:  c10::Dispatcher::call(at::add, key_set)
        │     遍历 key_set → 找到匹配的 kernel
        │
        └── Backend kernel:
              CPU:  at::native::add_kernel (vectorized loop)
              CUDA: at::native::add_kernel_cuda (grid-stride loop on GPU)
    """
    print("=== torch.add(a, b) 调用链 ===")

    a = torch.randn(1000, requires_grad=True)
    b = torch.randn(1000, requires_grad=True)

    # 方法 1: 直接调用 torch.add (会经过 Autograd)
    y = torch.add(a, b)

    # 方法 2: 查看 Autograd 构建的图节点
    print(f"y 的 grad_fn: {y.grad_fn}")
    print(f"  ↑ 这是一个 AddBackward0 节点, 保存了 forward 的信息")
    print(f"    backward 时它会调用加法 kernel 的反向 (就是复制梯度)")
    print()

    # 方法 3: 绕过 Autograd, 直接看底层算子
    a_no_grad = torch.randn(1000)   # requires_grad=False → 没有 Autograd key
    y_no_autograd = torch.ops.aten.add.Tensor(a_no_grad, a_no_grad)
    print(f"绕过 Autograd 直接调用 aten::add: {y_no_autograd[:3]}")
    print()

    # 方法 4: 看不同设备上的 dispatch
    print("不同设备上的 dispatch:")
    a_cpu = torch.randn(1000)
    a_cuda = a_cpu.cuda()

    # 这两次 add 调用了不同的 kernel, 但 API 完全相同
    y_cpu = torch.add(a_cpu, a_cpu)     # → CPU kernel
    y_cuda = torch.add(a_cuda, a_cuda)  # → CUDA kernel (GPU 上并行执行)

    print(f"  CPU  add 结果: {y_cpu[:3]}")
    print(f"  CUDA add 结果: {y_cuda[:3]}")
    print(f"  两者计算结果一致: {torch.allclose(y_cpu, y_cuda.cpu())}")
    print()


# ---------------------------------------------------------------------------
# 第四部分: 理解 torch.library —— 注册自定义算子
# ---------------------------------------------------------------------------

def explain_torch_library():
    """torch.library 让你注册自己的算子到 PyTorch 的调度系统中。

    这样你自己写的 CUDA kernel 可以和原生算子一样被 PyTorch dispatch。
    这在 Exercise 0.3 中会实际操作, 这里先看理念。

    伪代码:
      import torch.library

      # 1. 定义算子签名
      my_lib = torch.library.Library("myops", "DEF")
      my_lib.define("gelu(Tensor x) -> Tensor")

      # 2. 注册 CPU/CUDA 实现
      @torch.library.impl(my_lib, "gelu", "CPU")
      def gelu_cpu(x): ...

      @torch.library.impl(my_lib, "gelu", "CUDA")
      def gelu_cuda(x): ...

      # 3. 使用 —— 和原生算子完全一样的体验
      x = torch.randn(10)
      y = torch.ops.myops.gelu(x)  # 自动 dispatch 到 CPU 或 CUDA
    """
    print("=== torch.library: 注册自定义算子 ===")
    print()
    print("PyTorch 提供了两层接口来注册自定义算子:")
    print()
    print("  1. torch.library (推荐, PyTorch 2.0+)")
    print("     - torch.library.define(): 定义算子 schema")
    print("     - torch.library.impl():   注册具体实现")
    print("     - 支持 autograd 集成和 fake tensor")
    print()
    print("  2. TORCH_LIBRARY (C++ 宏, 旧方式)")
    print("     - TORCH_LIBRARY(myops, m) { m.def(\"gelu\", ...); }")
    print("     - TORCH_LIBRARY_IMPL(myops, CPU, m) { m.impl(...); }")
    print()
    print("在 Exercise 0.3 中我们会同时用两种方式实操。")


# ---------------------------------------------------------------------------
# 第五部分: 深入 —— 不用 PyTorch 操作的纯手动反向传播
# ---------------------------------------------------------------------------

def deep_dive_autograd_mechanism():
    """这节演示 autograd 的内部机制: 不用任何 PyTorch 操作手动实现反向传播。

    目标: 让你看到 torch.autograd.Function 背后到底做了什么。
    这对理解如何写 CUDA 反向 kernel 至关重要。
    """
    print("=== 深潜: Autograd 的内部机制 ===")

    # 正常方式 (你熟悉的)
    x1 = torch.tensor([2.0], requires_grad=True)
    y1 = GELUFunction.apply(x1)  # 假设 Exercise 0.1 的 GELUFunction 已定义
    y1.backward()
    print(f"正常方式 grad: {x1.grad.item():.6f}")

    # 手动反向: 完全拆开 PyTorch 的 autograd 步骤
    x2 = torch.tensor([2.0], requires_grad=True)

    # Step 1: 手动前向
    inner = 0.7978845608 * (x2 + 0.044715 * x2 ** 3)  # √(2/π) ≈ 0.7978845608
    t = torch.tanh(inner)
    y2 = 0.5 * x2 * (1 + t)

    # Step 2: 手动反向 (y2.sum().backward() 等价于 grad_output = 1.0)
    #   这是链式法则的逐层传递
    grad_output = torch.tensor([1.0])

    #   对 y2 = 0.5 * x2 * (1 + t)
    #   dy2/dx2 = 0.5*(1+t) + 0.5*x2 * (1-t^2) * 0.7978845608 * (1 + 3*0.044715*x2^2)
    one_plus_t = 1.0 + t
    one_minus_t2 = 1.0 - t * t
    h_prime = 0.7978845608 * (1.0 + 0.134145 * x2 * x2)
    local_grad = 0.5 * one_plus_t + 0.5 * x2 * one_minus_t2 * h_prime

    # Step 3: 链式法则: grad_x = grad_output * local_grad
    manual_grad = grad_output * local_grad
    print(f"手动方式 grad: {manual_grad.item():.6f}")

    print()
    print("关键理解:")
    print("  torch.autograd.Function 做的事情就是:")
    print("    1. forward: 算出 y, 把必要的中间值存到 ctx")
    print("    2. backward: 用 ctx 里存的中间值 + 上游梯度 grad_output")
    print("       算出 局部梯度 × grad_output, 返回给上游")
    print()
    print("  当你的 CUDA backward kernel 在做这件事时")
    print("  你要做的就是: 用 forward 存的 tensor 算出 local_grad")
    print("  然后 element-wise 乘以 grad_output。")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

# 引用 Exercise 0.1 的 GELUFunction (如果不在同一文件, 用 import)
import sys
sys.path.insert(0, '..')
try:
    from exercise_01_autograd.gelu_autograd import GELUFunction
except ImportError:
    # 如果被当作单独脚本运行, 直接在文件里定义
    import math
    class GELUFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
            y = 0.5 * x * (1.0 + torch.tanh(inner))
            ctx.save_for_backward(x)
            return y

        @staticmethod
        def backward(ctx, grad_output):
            x, = ctx.saved_tensors
            inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
            t = torch.tanh(inner)
            one_plus_t = 1.0 + t
            one_minus_t2 = 1.0 - t * t
            h_prime = math.sqrt(2.0 / math.pi) * (1.0 + 0.134145 * x * x)
            grad_x = 0.5 * one_plus_t + 0.5 * x * one_minus_t2 * h_prime
            return grad_x * grad_output,


if __name__ == "__main__":
    print("=" * 60)
    print("Exercise 0.2: 算子分发链路追踪")
    print("=" * 60)
    print()

    explore_dispatch_keys()

    if torch.cuda.is_available():
        explore_operator_registry()
        trace_add_dispatch()
    else:
        print("[WARNING] CUDA 不可用, 跳过需要 GPU 的演示")
        print("  请 rsync 到 Kaggle 后重新运行以获得完整体验")
        print()

    explain_torch_library()
    deep_dive_autograd_mechanism()

    print("\n" + "=" * 60)
    print("下一步: Exercise 0.3 — C++/CUDA 自定义算子")
    print("方向: 把 GELU 搬到 C++, 注册到 PyTorch dispatch 系统")
    print("Phase 0 完成后 → Phase 1: CUDA 核心编程 (Kaggle 2x T4)")
    print("=" * 60)
