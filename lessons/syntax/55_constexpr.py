"""tl.constexpr 编译期分支 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def affine(x, out, gain, B: tl.constexpr, RELU: tl.constexpr):
    i = tl.arange(0, B)
    v = tl.load(x + i) * gain + 1.0
    if RELU:
        # 练习 · 启用 RELU 时将 v 的负值截为零
        v = tl.maximum(v, 0.0)
    tl.store(out + i, v)


x = torch.arange(-4, 4, device="cuda", dtype=torch.float32)
for relu in [False, True]:
    out = torch.empty_like(x)
    affine[(1,)](x, out, 2.0, B=8, RELU=relu)
    ref = 2*x + 1
    print("RELU", relu, out.tolist())
    torch.testing.assert_close(out, ref.relu() if relu else ref)
print("PASS  tl.constexpr 编译期分支")
