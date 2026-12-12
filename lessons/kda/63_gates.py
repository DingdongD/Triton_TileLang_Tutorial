"""KDA · 两种衰减门与 β · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def gate(g, bias, a_log, beta, out, rate, H: tl.constexpr, D: tl.constexpr, K3: tl.constexpr):
    row = tl.program_id(0)
    h = row % H
    i = tl.arange(0, D)
    z = tl.load(g + row*D + i) + tl.load(bias + h*D + i)
    a = tl.exp(tl.load(a_log + h))
    if K3:
        log_decay = -5.0 * tl.sigmoid(a*z)
    else:
        # stable softplus
        log_decay = -a * (tl.maximum(z, 0.) + tl.log(1.0 + tl.exp(-tl.abs(z))))
    tl.store(out + row*D + i, log_decay)
    tl.store(rate + row, tl.sigmoid(tl.load(beta + row)))


torch.manual_seed(63)
t, h, d = 7, 3, 16
g = torch.randn((t, h, d), device="cuda")
g[0, 0, :2] = torch.tensor([-90., 90.], device="cuda")
bias = torch.randn((h, d), device="cuda")
a = torch.linspace(-1, 1, h, device="cuda")
beta = torch.randn((t, h), device="cuda")
out, rate = torch.empty_like(g), torch.empty_like(beta)
for k3 in (False, True):
    gate[(t*h,)](g, bias, a, beta, out, rate, h, d, k3)
    z = g + bias
    scale = a.exp()[:, None]
    ref = -5 * torch.sigmoid(scale*z) if k3 else -scale * torch.nn.functional.softplus(z)
    print("K3", k3, "log 衰减范围", out.min().item(), out.max().item())
    torch.testing.assert_close(out, ref, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(rate, beta.sigmoid())
print("PASS  KDA · 两种衰减门与 β")
