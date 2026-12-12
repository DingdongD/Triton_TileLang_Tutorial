"""逐行 INT8 量化"""
import torch
import triton
import triton.language as tl


@triton.jit
def quant(x, q, scale, n, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    i = r*n + j
    a = tl.load(x + i, j < n, other=0.)
    s = tl.maximum(tl.max(tl.abs(a), 0), 1.e-6) / 127.
    # 最近整数，半整数向远离零方向舍入。
    value = tl.floor(tl.abs(a) / s + 0.5)
    tl.store(q + i, tl.where(a < 0, -value, value), j < n)
    tl.store(scale + r, s)


torch.manual_seed(3)
x = torch.randn(32, 197, device="cuda")
x[0].zero_()
q = torch.empty_like(x, dtype=torch.int8)
s = torch.empty(32, 1, device="cuda")
quant[(32,)](x, q, s, 197, 256)
ref = x.abs().amax(1, keepdim=True).clamp_min(1e-6) / 127
torch.testing.assert_close(s, ref, atol=1e-10, rtol=1e-5)
error = (q.float()*s-x).abs()
assert (error <= ref/2 + 1e-6).all()
print("最大重建误差", error.max().item(), "零行非零值", q[0].count_nonzero().item())
print("PASS  逐行 INT8 量化")
