"""range 循环与累加器 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def accumulate(x, out, n, B: tl.constexpr):
    i = tl.arange(0, B)
    acc = tl.zeros((B,), dtype=tl.float32)
    for start in range(0, n, B):
        p = start + i
        # 练习 · 累加当前块，越界位置补 0
        acc += tl.load(x + p, mask=p < n, other=0.0)
    tl.store(out, tl.sum(acc, axis=0))


for n in [5, 8, 19, 101]:
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    out = torch.empty((), device="cuda")
    accumulate[(1,)](x, out, n, B=8)
    print("长度", n, "轮数", triton.cdiv(n, 8), "总和", out.item())
    torch.testing.assert_close(out, x.sum())
print("PASS  range 循环与累加器")
