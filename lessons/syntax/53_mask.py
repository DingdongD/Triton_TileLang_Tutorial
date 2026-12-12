"""尾块 mask 与 other · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def copy_tail(x, out, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    # 练习 · 写出逐元素的布尔条件 valid
    valid = i < n
    v = tl.load(x + i, mask=valid, other=-1.0)
    # out 刻意分配到整块，展示读端的填充值。
    tl.store(out + i, v)


for n in [1, 8, 11, 17]:
    b = 8
    grid = triton.cdiv(n, b)
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    out = torch.full((grid*b,), float("nan"), device="cuda")
    copy_tail[(grid,)](x, out, n, B=b)
    print("n", n, "补齐后", out.tolist())
    torch.testing.assert_close(out, torch.nn.functional.pad(x, (0, grid*b-n), value=-1.0))
print("PASS  尾块 mask 与 other")
