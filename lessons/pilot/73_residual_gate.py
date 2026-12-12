"""Residual Gate 残差门控 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def gated_add(x, branch, gate, y, t, d, B: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, B)
    p = r*d + i
    a = tl.load(x + p, mask=i < d, other=0.).to(tl.float32)
    b = tl.load(branch + p, mask=i < d, other=0.).to(tl.float32)
    g = tl.load(gate + (r//t)*d + i, mask=i < d, other=0.).to(tl.float32)
    tl.store(y + p, a + b*g, mask=i < d)


torch.manual_seed(73)
for d in (13, 32, 127):
    b, t = 3, 7
    x, branch = torch.randn((2, b, t, d), device="cuda", dtype=torch.float16)
    gate = torch.rand((b, 1, d), device="cuda")
    gate[0].zero_()
    gate[1].fill_(1)
    y = torch.empty_like(x)
    gated_add[(b*t,)](x, branch, gate, y, t, d, triton.next_power_of_2(d))
    ref = (x.float() + branch.float()*gate).half()
    print("宽度", d, "各批最大误差", (y-ref).abs().amax((1, 2)).tolist())
    torch.testing.assert_close(y, ref, rtol=1e-3, atol=1e-3)
print("PASS  Residual Gate 残差门控")
