"""tl.sum 和 tl.max · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def statistics(x, sums, peaks, n, B: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, B)
    a = tl.load(x + r*n + i, mask=i < n, other=0.0)
    tl.store(sums + r, tl.sum(a, axis=0))
    # 练习 · 用有效位置求行最大值，存到 peaks + r
    tl.store(peaks + r, tl.max(tl.where(i < n, a, -float("inf")), axis=0))


for n in [1, 5, 8]:
    x = -torch.arange(1, 3*n+1, device="cuda", dtype=torch.float32).view(3, n)
    sums, peaks = torch.empty((2, 3), device="cuda")
    statistics[(3,)](x, sums, peaks, n, B=8)
    print("列数", n, "行和", sums.tolist(), "行最大值", peaks.tolist())
    torch.testing.assert_close(sums, x.sum(1))
    torch.testing.assert_close(peaks, x.amax(1))
print("PASS  tl.sum 和 tl.max")
