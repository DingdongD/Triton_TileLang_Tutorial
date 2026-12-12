"""可复现 Dropout"""
import torch
import triton
import triton.language as tl


@triton.jit
def drop(x, y, n, seed, p, B: tl.constexpr):
    i = tl.program_id(0)*B + tl.arange(0, B)
    a = tl.load(x+i, i < n, 0.)
    keep = tl.rand(seed, i) >= p
    tl.store(y+i, tl.where(keep, a/(1.0-p), 0.), i < n)


n, p = 65539, 0.25
x = torch.ones(n, device="cuda")
a, b = torch.empty_like(x), torch.empty_like(x)
for block, out in [(128, a), (512, b)]:
    drop[(triton.cdiv(n, block),)](x, out, n, 46, p, block)
torch.testing.assert_close(a, b)
assert abs((a==0).float().mean().item()-p) < 0.01
torch.testing.assert_close(a, torch.where(a==0, 0., x/(1-p)))
print("输出均值", a.mean().item())
print("PASS  可复现 Dropout")
