"""滑动窗口因果掩码"""
import torch
import triton
import triton.language as tl


@triton.jit
def mask(x, out, n, window, B: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    visible = (j <= i) & (j > i - window)
    s = tl.load(x + i*n + j, visible, other=-float("inf"))
    w = tl.exp(s - tl.max(s, 0))
    tl.store(out + i*n + j, w / tl.sum(w, 0), j < n)


n = 73
x = torch.randn(n, n, device="cuda")
j = torch.arange(n, device="cuda")
delta = j[:, None] - j[None, :]
for window in (1, 8, n):
    y = torch.empty_like(x)
    mask[(n,)](x, y, n, window, triton.next_power_of_2(n))
    visible = (delta >= 0) & (delta < window)
    ref = x.masked_fill(~visible, -torch.inf).softmax(1)
    torch.testing.assert_close(y, ref)
    print("窗口", window, "最后一行可见", y[-1].count_nonzero().item())
print("PASS  滑动窗口因果掩码")
