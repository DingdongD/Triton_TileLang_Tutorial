"""在线 LogSumExp"""
import torch
import triton
import triton.language as tl


@triton.jit
def lse(x, out, n, B: tl.constexpr):
    r = tl.program_id(0)
    peak = -float("inf")
    total = 0.0
    for t in range(tl.cdiv(n, B)):
        j = t * B + tl.arange(0, B)
        a = tl.load(x + r*n + j, j < n, other=-float("inf"))
        m = tl.maximum(peak, tl.max(a, 0))
        total = total * tl.exp(peak - m) + tl.sum(tl.exp(a - m), 0)
        peak = m
    tl.store(out + r, peak + tl.log(total))


for n in [31, 129, 1003]:
    x = torch.randn(8, n, device="cuda")
    x[:, -1] += 90
    y = torch.empty(8, device="cuda")
    lse[(8,)](x, y, n, 128)
    torch.testing.assert_close(y, x.logsumexp(1))
    print(n, "首行 LSE", y[0].item())
print("PASS  在线 LogSumExp")
