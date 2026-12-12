"""指针与 load / store · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def shift(x, y, B: tl.constexpr):
    # 读相邻两个元素，求和写到新数组。
    i = tl.arange(0, B)
    left = tl.load(x + i)
    # 练习 · 将当前位置右边的元素读到 right
    right = tl.load(x + i + 1)
    tl.store(y + i, left + right)


for b in [4, 16]:
    x = torch.arange(b + 1, device="cuda", dtype=torch.float32)
    y = torch.full((b,), float("nan"), device="cuda")
    shift[(1,)](x, y, B=b)
    print("输入", x.tolist(), "相邻和", y.tolist())
    torch.testing.assert_close(y, x[:-1] + x[1:])
print("PASS  指针与 load / store")
