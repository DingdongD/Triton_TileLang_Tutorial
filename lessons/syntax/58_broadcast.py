"""广播与 None 维度 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def grid_sum(rows, cols, out, M: tl.constexpr, N: tl.constexpr):
    r = tl.arange(0, M)
    c = tl.arange(0, N)
    a = tl.load(rows + r)
    b = tl.load(cols + c)
    # 练习 · 用广播构造二维地址偏移 offset
    offset = r[:, None] * N + c[None, :]
    tl.store(out + offset, a[:, None] + b[None, :])


a = 10 * torch.arange(4, device="cuda", dtype=torch.float32)
b = torch.arange(8, device="cuda", dtype=torch.float32)
out = torch.empty((4, 8), device="cuda")
grid_sum[(1,)](a, b, out, M=4, N=8)
print(out.tolist())
torch.testing.assert_close(out, a[:, None] + b[None, :])
print("PASS  广播与 None 维度")
