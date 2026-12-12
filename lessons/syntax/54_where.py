"""tl.where 条件选值 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def leaky(x, out, n, B: tl.constexpr):
    i = tl.arange(0, B)
    a = tl.load(x + i, mask=i < n, other=0.0)
    # 练习 · 给 y 赋值，非负数原样保留，负数乘 0.125
    y = tl.where(a >= 0, a, a * 0.125)
    tl.store(out + i, y, mask=i < n)


x = torch.tensor([-16., -8., 0., 1., 3.], device="cuda")
out = torch.empty_like(x)
leaky[(1,)](x, out, x.numel(), B=8)
print(x.tolist(), "→", out.tolist())
torch.testing.assert_close(out, torch.nn.functional.leaky_relu(x, 0.125))
print("PASS  tl.where 条件选值")
