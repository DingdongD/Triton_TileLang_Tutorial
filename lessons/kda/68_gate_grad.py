"""KDA · 门控反向与 autograd · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def backward(x, dy, a, dx, da, D: tl.constexpr):
    row = tl.program_id(0)
    p = row*D + tl.arange(0, D)
    scale = tl.exp(tl.load(a))
    z = tl.load(x + p)*scale
    dz = -5.*tl.load(dy + p)*tl.sigmoid(z)*tl.sigmoid(-z)
    tl.store(dx + p, dz*scale)
    tl.store(da + row, tl.sum(dz*z, 0))


torch.manual_seed(68)
x = torch.randn((13, 32), device="cuda", requires_grad=True)
a = torch.tensor(.4, device="cuda", requires_grad=True)
dy = torch.randn_like(x)
dx = torch.empty_like(x)
parts = torch.empty(13, device="cuda")
backward[(13,)](x, dy, a, dx, parts, 32)
ref = -5 * torch.sigmoid(a.exp()*x)
ref.backward(dy)
print("dx 和 dA 最大误差", (dx-x.grad).abs().max().item(), (parts.sum()-a.grad).abs().item())
torch.testing.assert_close(dx, x.grad, atol=2e-6, rtol=2e-5)
torch.testing.assert_close(parts.sum(), a.grad, atol=2e-5, rtol=2e-5)
print("PASS  KDA · 门控反向与 autograd")
