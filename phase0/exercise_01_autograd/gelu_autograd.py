"""
Exercise 0.1: 手写 torch.autograd.Function 实现 GELU
=====================================================

核心概念:
  1. torch.autograd 如何构建计算图
  2. forward/backward 的分工: forward 存中间结果, backward 算梯度
  3. ctx.save_for_backward() 的机制 (引用计数, 非张量数据存 ctx.attr)
  4. 链式法则: grad_output 是上游传来的梯度, 你需要乘上本层的局部梯度

GELU 数学:
  GELU(x) = x * Φ(x)  ≈  0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x^3)))
  GELU'(x) = Φ(x) + x * φ(x)  其中 Φ 是标准正态 CDF, φ 是 PDF

为什么选 GELU:
  - 比 ReLU 复杂, 涉及非线性函数 + 求导
  - 既可以用数值近似 (tanh), 也可以用精确 erf
  - 对照 torch.nn.GELU 可以精确验证梯度正确性
  - 实际在 Transformer 模型中广泛使用
"""

import torch
import torch.nn.functional as F
import math


# ---------------------------------------------------------------------------
# 第一部分: 纯 Python 实现 GELU 及其导数 (理解数学)
# ---------------------------------------------------------------------------

def gelu_approx(x: torch.Tensor) -> torch.Tensor:
    """GELU tanh 近似。不加 eps, 不处理特殊边界, 仅用于教学。"""
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
    return 0.5 * x * (1.0 + torch.tanh(inner))


def gelu_approx_grad(x: torch.Tensor, grad_output: torch.Tensor) -> torch.Tensor:
    """GELU tanh 近似的局部梯度 × upstream gradient。

    梯度推导 (手工求导):
      Let g(x) = 0.044715 * x^3
      Let h(x) = √(2/π) * (x + g(x))
      Let t = tanh(h(x))
      Then GELU(x) = 0.5 * x * (1 + t)

      d/dx GELU = 0.5 * (1 + t) + 0.5 * x * dt/dx

      dt/dx = (1 - t^2) * h'(x)
      h'(x) = √(2/π) * (1 + 3*0.044715*x^2)

    所以:
      d/dx GELU = 0.5*(1+t) + 0.5*x*(1-t^2)*√(2/π)*(1+0.134145*x^2)
    """
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
    t = torch.tanh(inner)

    # 局部梯度
    one_plus_t = 1.0 + t
    one_minus_t2 = 1.0 - t * t
    h_prime = math.sqrt(2.0 / math.pi) * (1.0 + 0.134145 * x * x)  # 0.134145 = 3*0.044715
    local_grad = 0.5 * one_plus_t + 0.5 * x * one_minus_t2 * h_prime

    return local_grad * grad_output  # 链式法则: 局部 × 上游


# ---------------------------------------------------------------------------
# 第二部分: torch.autograd.Function 实现
#   -- 这是 PyTorch 中写自定义算子的底层接口
#   -- forward: 做实际计算, 通过 ctx 保存 backward 需要的数据
#   -- backward: 接收 grad_output (上游梯度), 返回 grad_input (对每个 forward 输入)
# ---------------------------------------------------------------------------

class GELUFunction(torch.autograd.Function):
    """自定义 GELU 激活函数, 使用 tanh 近似。

    关键设计点:
      1. forward 中 ctx.save_for_backward(x) 保存的是 Tensor 引用 (不是拷贝)
      2. backward 中 ctx.saved_tensors 取回这些引用
      3. backward 必须返回与 forward 输入数量相同的梯度 (不需要梯度的返回 None)
      4. backward 中不能修改 forward 的输出 (它们是中间图的节点)
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        """前向: 计算 GELU(x) = 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715*x^3)))

        ctx (context): PyTorch 自动创建的上下文对象, 用于在 forward 和 backward 之间传递数据。

        为什么不用 ctx.save_for_backward(y)? 因为 backward 可以从 x 重新算 y,
        不需要浪费显存。但实际框架里通常同时存 x 和 y 以减少 backward 的重计算。
        """
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
        y = 0.5 * x * (1.0 + torch.tanh(inner))

        ctx.save_for_backward(x)  # 保存输入, backward 从它重算梯度
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """反向: 计算 ∂L/∂x = ∂L/∂y * ∂y/∂x

        grad_output: 损失函数对本层输出的梯度 (来自上游, 链式法则的"上游项")
        返回值:      (∂L/∂x,)  ← 必须是一个 tuple, 长度等于 forward 的输入数

        注意: backward 是在 torch.no_grad() 上下文中执行的, 不需要额外封装。
        """
        x, = ctx.saved_tensors  # 取回 forward 保存的输入
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
        t = torch.tanh(inner)

        one_plus_t = 1.0 + t
        one_minus_t2 = 1.0 - t * t
        h_prime = math.sqrt(2.0 / math.pi) * (1.0 + 0.134145 * x * x)
        grad_x = 0.5 * one_plus_t + 0.5 * x * one_minus_t2 * h_prime

        return grad_x * grad_output,  # ← 逗号! 必须返回 tuple


# ---------------------------------------------------------------------------
# 第三部分: 封装为 nn.Module (推荐的使用方式)
# ---------------------------------------------------------------------------

class GELU(torch.nn.Module):
    """标准 nn.Module 封装, 在 forward 中调用 autograd.Function.apply()。

    这是 PyTorch 的惯用法: nn.Module 管理参数/状态,
    autograd.Function 提供纯函数式的前向/反向计算。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GELUFunction.apply(x)  # .apply() 是 PyTorch 的魔法方法, 触发 autograd


# ---------------------------------------------------------------------------
# 第四部分: 验证
# ---------------------------------------------------------------------------

def test_gelu():
    """完整验证: 前向输出 + 反向梯度 + 数值梯度检查"""
    torch.manual_seed(42)

    # 4.1 前向输出对比官方实现
    x = torch.randn(4, 8, requires_grad=True)
    y_ours = GELUFunction.apply(x)
    y_ref = F.gelu(x, approximate='tanh')  # PyTorch 内置的 tanh 近似

    fwd_err = (y_ours - y_ref).abs().max().item()
    print(f"[PASS] 前向误差: {fwd_err:.2e}" if fwd_err < 1e-6
          else f"[FAIL] 前向误差过大: {fwd_err:.2e}")

    # 4.2 反向梯度对比 (必须用同一个输入, 否则梯度值不同)
    x_val = torch.randn(4, 8)  # 固定输入值
    x_grad = x_val.clone().requires_grad_(True)
    y_ours = GELUFunction.apply(x_grad)
    y_ours.sum().backward()
    our_grad = x_grad.grad.clone()

    x_grad2 = x_val.clone().requires_grad_(True)
    y_ref2 = F.gelu(x_grad2, approximate='tanh')
    y_ref2.sum().backward()
    ref_grad = x_grad2.grad.clone()

    grad_err = (our_grad - ref_grad).abs().max().item()
    print(f"[PASS] 梯度误差: {grad_err:.2e}" if grad_err < 1e-6
          else f"[FAIL] 梯度误差过大: {grad_err:.2e}")

    # 4.3 torch.autograd.gradcheck —— PyTorch 内置的数值梯度验证
    x_check = torch.randn(5, 5, dtype=torch.double, requires_grad=True)
    is_correct = torch.autograd.gradcheck(GELUFunction.apply, (x_check,), eps=1e-4, atol=1e-3)
    print(f"[PASS] gradcheck 通过" if is_correct else f"[FAIL] gradcheck 未通过")

    # 4.4 验证 Module 封装
    model = GELU()
    x_mod = torch.randn(3, 5, requires_grad=True)
    y_mod = model(x_mod)
    y_mod.sum().backward()
    print(f"[INFO] Module 封装可用, 输出 shape: {y_mod.shape}, grad shape: {x_mod.grad.shape}")


def explain_computation_graph():
    """图解: 一次 GELU + 反向传播的计算图构建过程

    对于 z = sum(GELU(x)), 计算图自动构建为:

        x ──→ GELUFunction.forward ──→ y ──→ .sum() ──→ z
                  │                                        │
                  │ ctx.save_for_backward(x)                │ z.backward() 触发
                  │                                        ↓
                  │                          grad_z = 1.0 (sum 的梯度)
                  │                                        │
                  └───→ GELUFunction.backward ←────────────┘
                            │ (ctx.saved_tensors → x)
                            │ (grad_output = grad_z)
                            ↓
                         grad_x = GELU'(x) * grad_output
    """
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = GELUFunction.apply(x)
    z = y.sum()
    z.backward()

    print(f"x     = {x.detach().numpy()}")
    print(f"y     = {y.detach().numpy()}")
    print(f"z     = {z.item():.4f}")
    print(f"∂z/∂x = {x.grad.numpy()}")  # = GELU'(x) 因为 sum 的"上游梯度"是 1
    print()
    print("关键观察: z.backward() 自动触发了 GELUFunction.backward()")

    # 对比: 如果不用 autograd.Function, 而是直接用 Python 函数
    x2 = torch.tensor([1.0, 2.0], requires_grad=True)
    y2 = 0.5 * x2 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x2 + 0.044715 * x2**3)))
    z2 = y2.sum()
    z2.backward()
    print(f"\n直接用 PyTorch 操作的 grad = {x2.grad.numpy()}")
    print("结论: autograd.Function 和直接用 PyTorch ops 计算的结果完全一致")
    print("区别: Function 让你可以在 C++ 层实现算子, 享受更细粒度的控制")


if __name__ == "__main__":
    print("=" * 60)
    print("Exercise 0.1: 手写 autograd.Function 实现 GELU")
    print("=" * 60)

    test_gelu()
    print()
    explain_computation_graph()

    print("\n" + "=" * 60)
    print("下一步: Exercise 0.2 — 算子分发链路追踪")
    print("方向: 理解 torch.add(x, y) 如何从 Python dispatch 到 CUDA kernel")
    print("=" * 60)
