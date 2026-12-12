"""相邻配对的 RoPE"""
import torch
import triton
import triton.language as tl


@triton.jit
def rotate(x, cos, sin, out, pairs, B: tl.constexpr):
    j = tl.arange(0, B)
    i = tl.program_id(0) * pairs + j
    a = tl.load(x + 2 * i, j < pairs, other=0.)
    b = tl.load(x + 2 * i + 1, j < pairs, other=0.)
    c = tl.load(cos + i, j < pairs, other=0.)
    s = tl.load(sin + i, j < pairs, other=0.)
    tl.store(out + 2 * i, a * c - b * s, j < pairs)
    tl.store(out + 2 * i + 1, b * c + a * s, j < pairs)


t, d = 37, 96
assert d % 2 == 0
x = torch.randn(t, d, device="cuda")
freq = 10000. ** (-torch.arange(0, d, 2, device="cuda") / d)
theta = torch.arange(t, device="cuda")[:, None] * freq[None, :]
y = torch.empty_like(x)
rotate[(t,)](x, theta.cos(), theta.sin(), y, d//2, triton.next_power_of_2(d//2))
z = torch.view_as_complex(x.reshape(t, -1, 2))
ref = torch.view_as_real(z * torch.polar(torch.ones_like(theta), theta)).reshape(t, d)
torch.testing.assert_close(y, ref)
torch.testing.assert_close(y.norm(dim=1), x.norm(dim=1))
print("位置 0 最大变化", (y[0]-x[0]).abs().max().item())
print("PASS  相邻配对的 RoPE")
