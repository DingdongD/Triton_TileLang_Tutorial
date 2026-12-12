"""二维 grid 与 stride · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def flatten(x, y, sr, sc, cols):
    r = tl.program_id(0)
    c = tl.program_id(1)
    # 练习 · 按两个 stride 找到 x[r,c] 并加载到 v
    v = tl.load(x + r * sr + c * sc)
    tl.store(y + r * cols + c, v)


base = torch.arange(24, device="cuda", dtype=torch.float32).view(4, 6)
for x in [base, base.T, base[:, 1::2]]:
    rows, cols = x.shape
    y = torch.empty((rows, cols), device="cuda")
    flatten[(rows, cols)](x, y, *x.stride(), cols)
    print("形状", tuple(x.shape), "步长", x.stride(), "首行", y[0].tolist())
    torch.testing.assert_close(y, x)
print("PASS  二维 grid 与 stride")
