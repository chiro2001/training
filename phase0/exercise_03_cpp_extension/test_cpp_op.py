"""
Exercise 0.3: C++/CUDA 自定义算子
=================================

核心概念:
  1. torch.utils.cpp_extension —— PyTorch 的 C++ 扩展编译工具
  2. ATen tensor API —— 如何在 C++ 中操作 PyTorch tensor
  3. TORCH_LIBRARY 宏 —— 将 C++ 函数注册到 PyTorch dispatch 系统
  4. 编译流程: .cpp → Python extension (.so) → import

为什么这步重要:
  这是从 "Python 用户" 到 "框架开发者" 的质变。
  你之后写的高性能 CUDA kernel 都需要通过这个机制注入 PyTorch。

类比你的芯片优化经验:
  C++ extension 就像你写的 intrinsic / inline asm,
  Python 是 C 代码调用的上层,
  PyTorch dispatcher 是编译器后端帮你选正确的指令实现。
"""

import torch
import os
import sys


# ---------------------------------------------------------------------------
# 第一部分: 理解 C++ extension 的编译模型
# ---------------------------------------------------------------------------

def explain_extension_mechanism():
    """PyTorch C++ 扩展的工作机制。

    你的 .cpp 文件 ──→ setuptools + PyTorch headers ──→ .so (共享库) ──→ import

    PyTorch 提供 torch.utils.cpp_extension 简化这个过程:
      - CppExtension: 编译纯 C++ 扩展
      - CUDAExtension: 编译 C++ + CUDA 扩展
      - load(): 即时编译 (JIT) 一个扩展

    关键头文件:
      <torch/extension.h>  → 包含 ATen, pybind11, 所有 PyTorch C++ API
      <cuda.h> / <cuda_runtime.h>  → CUDA Runtime API
    """
    print("=== C++ Extension 编译模型 ===")
    print("""
  gelu_op.cpp  ──┐
                 ├──→ setuptools + nvcc ──→ gelu_custom_op.so ──→ import 'gelu_op'
  setup.py    ──┘

  编译需要:
    - PyTorch 头文件 (torch/include)
    - CUDA Toolkit (nvcc 编译器)
    - pybind11 (在 PyTorch 安装中自带)
  """)

    # 查看当前环境
    print("当前编译环境:")
    print(f"  PyTorch 版本: {torch.__version__}")
    print(f"  CUDA 可用:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA 版本:    {torch.version.cuda}")
        print(f"  GPU:          {torch.cuda.get_device_name(0)}")
    print(f"  Python 版本:  {sys.version.split()[0]}")


# ---------------------------------------------------------------------------
# 第二部分: 纯 C++ 实现 (CPU, 不需要 GPU)
# ---------------------------------------------------------------------------

# 这里的 C++ 代码会写入磁盘, 由 setup.py 编译
GELU_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cmath>

// ============================================================
// CPU 实现: GELU (tanh 近似)
// ============================================================
//
// ATen tensor API:
//   - at::Tensor:        C++ side 的 tensor 类型
//   - x.data_ptr<T>():   获取底层内存指针 (类似 C 数组)
//   - x.sizes():         获取 shape
//   - x.numel():         总元素数
//   - x.options():       dtype + device + layout 信息
//
// 对于简单的逐元素操作, 直接遍历内存是最快的 CPU 方式。
// 对于更复杂的优化 (向量化、多线程), PyTorch 内部用 at::vec 和
// at::parallel_for 来做, 这里先展示最直观的写法。

torch::Tensor gelu_cpu_forward(const torch::Tensor& x) {
    // 创建输出 tensor (同样的 shape, dtype, device)
    auto y = torch::empty_like(x);

    // 获取数据指针
    auto* x_ptr = x.data_ptr<float>();
    auto* y_ptr = y.data_ptr<float>();
    int64_t n = x.numel();

    // 逐元素计算 GELU
    const float sqrt_2_over_pi = 0.7978845608f;    // sqrt(2/pi)
    const float coeff = 0.044715f;

    for (int64_t i = 0; i < n; ++i) {
        float xi = x_ptr[i];
        float inner = sqrt_2_over_pi * (xi + coeff * xi * xi * xi);
        float t = tanhf(inner);
        y_ptr[i] = 0.5f * xi * (1.0f + t);
    }
    return y;
}

// ============================================================
// torch.autograd.Function 在 C++ 层的等价实现
// ============================================================
//
// 这是理解框架层的关键:
//   Python 的 autograd.Function → C++ 的 torch::autograd::Function
//
// 你需要继承 torch::autograd::Function<MyOp> 并实现:
//   - forward():  静态方法, 做前向计算 + 保存中间值
//   - backward(): 静态方法, 用保存的值算梯度
//
// 保存中间值用 ctx.save_for_backward({tensor1, tensor2, ...})
// 取回用: auto saved = ctx.get_saved_variables()

class GELUFunction : public torch::autograd::Function<GELUFunction> {
public:
    static torch::Tensor forward(
        torch::autograd::AutogradContext* ctx,
        const torch::Tensor& x)
    {
        ctx->save_for_backward({x});
        return gelu_cpu_forward(x);
    }

    static torch::autograd::tensor_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::tensor_list grad_outputs)
    {
        auto saved = ctx->get_saved_variables();
        auto x = saved[0].contiguous();
        auto grad_output = grad_outputs[0].contiguous();

        // 计算 GELU 的局部梯度 (同 Exercise 0.1)
        auto* x_ptr = x.data_ptr<float>();
        auto* g_ptr = grad_output.data_ptr<float>();
        auto grad_x = torch::empty_like(x);
        auto* r_ptr = grad_x.data_ptr<float>();

        const float sqrt_2_over_pi = 0.7978845608f;
        const float coeff = 0.044715f;
        const float h_coeff = 0.134145f;  // 3 * 0.044715

        int64_t n = x.numel();
        for (int64_t i = 0; i < n; ++i) {
            float xi = x_ptr[i];
            float inner = sqrt_2_over_pi * (xi + coeff * xi * xi * xi);
            float t = tanhf(inner);
            float h_prime = sqrt_2_over_pi * (1.0f + h_coeff * xi * xi);
            float local_grad = 0.5f * (1.0f + t) + 0.5f * xi * (1.0f - t * t) * h_prime;
            r_ptr[i] = local_grad * g_ptr[i];
        }

        return {grad_x};
    }
};

// ============================================================
// 注册算子到 PyTorch dispatch 系统
// ============================================================
//
// TORCH_LIBRARY 宏在程序加载时自动注册:
//   TORCH_LIBRARY(namespace, m) { ... }  ← 定义算子
//   TORCH_LIBRARY_IMPL(namespace, backend, m) { ... }  ← 注册后端实现
//
// 注册后, 用户在 Python 中可以:
//   torch.ops.my_ops.gelu_cpp(x)

TORCH_LIBRARY(my_ops, m) {
    m.def("gelu_cpp(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(my_ops, CPU, m) {
    m.impl("gelu_cpp", &gelu_cpu_forward);
}

// ============================================================
// 同时暴露 autograd 版本
// ============================================================

torch::Tensor gelu_cpp_autograd(const torch::Tensor& x) {
    return GELUFunction::apply(x);
}

TORCH_LIBRARY_IMPL(my_ops, Autograd, m) {
    m.impl("gelu_cpp", &gelu_cpp_autograd);
}

// ============================================================
// Python 绑定 (pybind11)
// ============================================================
//
// PYMODULE 宏创建 Python 模块, 使得 import gelu_op 可用。
// def("gelu_cpu", ...) 暴露函数到 Python。

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gelu_cpu", &gelu_cpu_forward, "GELU forward on CPU");
    m.def("gelu_autograd", &gelu_cpp_autograd, "GELU with autograd support");
}
"""


def write_cpp_source():
    """将 C++ 源码写入本目录。"""
    filepath = os.path.join(os.path.dirname(__file__), "gelu_op.cpp")
    with open(filepath, "w") as f:
        f.write(GELU_CPP_SOURCE)
    print(f"[OK] C++ 源码已写入 {filepath}")
    return filepath


# ---------------------------------------------------------------------------
# 第三部分: setup.py —— 编译配置
# ---------------------------------------------------------------------------

SETUP_PY = r"""
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension, CUDAExtension

# 检测 CUDA 是否可用
import torch
has_cuda = torch.cuda.is_available()

if has_cuda:
    # CUDAExtension 自动处理 .cu 文件的 nvcc 编译
    # 目前我们只有 CPU 实现, 但用 CUDAExtension 为以后留好接口
    ext_modules = [
        CUDAExtension(
            name='gelu_op',
            sources=['gelu_op.cpp'],  # 暂时只有 .cpp, 以后可加 .cu
        )
    ]
else:
    # 纯 CPU 编译
    ext_modules = [
        CppExtension(
            name='gelu_op',
            sources=['gelu_op.cpp'],
        )
    ]

setup(
    name='gelu_op',
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension},
)
"""


def write_setup_py():
    filepath = os.path.join(os.path.dirname(__file__), "setup.py")
    with open(filepath, "w") as f:
        f.write(SETUP_PY)
    print(f"[OK] setup.py 已写入 {filepath}")
    return filepath


# ---------------------------------------------------------------------------
# 第四部分: 编译和测试
# ---------------------------------------------------------------------------

def build_and_test():
    """编译 C++ 扩展并运行测试。"""
    import subprocess

    build_dir = os.path.dirname(__file__)

    print("\n=== 编译 C++ 扩展 ===")
    result = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=build_dir,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"[FAIL] 编译失败:\n{result.stderr}")
        # 打印 stdout 中最后几行 (可能有有用信息)
        stdout_lines = result.stdout.strip().split('\n')
        print("最后 10 行 stdout:")
        for line in stdout_lines[-10:]:
            print(f"  {line}")
        return False

    print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    print("[OK] 编译成功!")

    # 导入编译好的模块
    import importlib
    try:
        gelu_op = importlib.import_module("gelu_op")
    except ImportError as e:
        print(f"[FAIL] 导入失败: {e}")
        print(f"  当前目录: {os.getcwd()}")
        print(f"  sys.path: {sys.path[:3]}")
        return False

    print("\n=== 测试 C++ GELU ===")

    # 测试 1: 直接调用 CPU 函数
    x = torch.randn(3, 5, requires_grad=False)
    y_cpp = gelu_op.gelu_cpu(x)
    y_ref = torch.nn.functional.gelu(x, approximate='tanh')
    err = (y_cpp - y_ref).abs().max().item()
    print(f"  [{'PASS' if err < 1e-6 else 'FAIL'}] 纯 C++ GELU 误差: {err:.2e}")

    # 测试 2: 通过 torch.ops 调用 (走 dispatcher)
    if hasattr(torch.ops, 'my_ops') and hasattr(torch.ops.my_ops, 'gelu_cpp'):
        y_ops = torch.ops.my_ops.gelu_cpp(x)
        err2 = (y_ops - y_ref).abs().max().item()
        print(f"  [{'PASS' if err2 < 1e-6 else 'FAIL'}] torch.ops GELU 误差: {err2:.2e}")
    else:
        print("  [INFO] torch.ops.my_ops.gelu_cpp 不可用 (可能需要重新加载)")

    # 测试 3: Autograd (用相同输入)
    x_val = torch.randn(3, 5)
    x_grad = x_val.clone().requires_grad_(True)
    y_autograd = gelu_op.gelu_autograd(x_grad)
    y_autograd.sum().backward()
    grad_cpp = x_grad.grad.clone()

    x_ref = x_val.clone().requires_grad_(True)
    y_ref2 = torch.nn.functional.gelu(x_ref, approximate='tanh')
    y_ref2.sum().backward()
    grad_ref = x_ref.grad.clone()

    grad_err = (grad_cpp - grad_ref).abs().max().item()
    print(f"  [{'PASS' if grad_err < 1e-6 else 'FAIL'}] Autograd 梯度误差: {grad_err:.2e}")

    # 测试 4: 性能对比 (虽然没有向量化, 但让你感受一下)
    import time
    x_big = torch.randn(1000000)
    # warmup
    for _ in range(10):
        _ = gelu_op.gelu_cpu(x_big)
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    t0 = time.perf_counter()
    for _ in range(100):
        _ = gelu_op.gelu_cpu(x_big)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    for _ in range(100):
        _ = torch.nn.functional.gelu(x_big, approximate='tanh')
    t3 = time.perf_counter()

    print(f"\n  性能对比 (1M 元素, 100 iterations):")
    print(f"    我们的 C++ 实现:  {(t1 - t0) * 1000:.1f} ms")
    print(f"    PyTorch 内置:    {(t3 - t2) * 1000:.1f} ms")
    print(f"    (PyTorch 内置版本使用了向量化指令和 OpenMP, 所以更快)")

    return True


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Exercise 0.3: C++/CUDA 自定义算子")
    print("=" * 60)
    print()

    explain_extension_mechanism()

    write_cpp_source()
    write_setup_py()

    if torch.cuda.is_available():
        success = build_and_test()
        if success:
            print("\n[OK] Exercise 0.3 完成!")
        else:
            print("\n[FAIL] 编译或测试出现问题, 请检查错误信息")
    else:
        print("\n[INFO] 当前无 CUDA, C++ 扩展编译需要 CUDA toolkit (nvcc)")
        print("  请在 Kaggle GPU 环境运行: cd phase0/exercise_03_cpp_extension && python test_cpp_op.py")
        print("  Kaggle 环境已有 CUDA 13.0 + PyTorch, 可以直接编译")

    print("\n" + "=" * 60)
    print("Phase 0 完成!")
    print("下一步 → Phase 1: CUDA 核心编程 (Kaggle 2x T4)")
    print("  矩阵乘法 → Shared Memory → Warp 级编程 → Fused Kernel")
    print("=" * 60)
