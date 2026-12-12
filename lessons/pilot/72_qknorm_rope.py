"""QKNorm 与 split-RoPE 融合 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def rotate(x, weight, cos, sin, out, T: tl.constexpr, HALF: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, HALF)
    base = row*2*HALF + i
    a = tl.load(x + base)
    b = tl.load(x + base + HALF)
    inv = 1.0 / tl.sqrt(tl.sum(a*a + b*b, 0)/(2*HALF) + 1e-6)
    w = (row // T)*2*HALF + i
    a = a*inv*tl.load(weight + w)
    b = b*inv*tl.load(weight + w + HALF)
    phase = (row % T)*HALF + i
    c, s = tl.load(cos + phase), tl.load(sin + phase)
    tl.store(out + base, a*c - b*s)
    tl.store(out + base + HALF, a*s + b*c)


torch.manual_seed(72)
t, d = 13, 32
x = torch.randn((2, t, d), device="cuda")
x[0, 0].zero_()
w = torch.randn((2, d), device="cuda")
phase = torch.randn((t, d//2), device="cuda")
c, s = phase.cos(), phase.sin()
y = torch.empty_like(x)
rotate[(2*t,)](x, w, c, s, y, t, d//2)
rms = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
a, b = (rms * w[:, None]).chunk(2, dim=-1)
ref = torch.cat((a*c-b*s, a*s+b*c), -1)
print("Q、K 最大误差", (y-ref).abs().amax((1, 2)).tolist())
torch.testing.assert_close(y, ref)
print("PASS  QKNorm 与 split-RoPE 融合")
