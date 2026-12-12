"""KDA · 单步 Delta 写入 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def update(state, key, value, log_g, out, beta, K: tl.constexpr, V: tl.constexpr):
    i, j = tl.arange(0, K), tl.arange(0, V)
    p = i[:, None]*V + j[None, :]
    k = tl.load(key + i)
    old = tl.load(state + p) * tl.exp(tl.load(log_g + i))[:, None]
    error = tl.load(value + j) - tl.sum(k[:, None]*old, 0)
    tl.store(out + p, old + k[:, None]*(beta*error)[None, :])


torch.manual_seed(65)
s = torch.randn((16, 8), device="cuda")
k = torch.nn.functional.normalize(torch.randn(16, device="cuda"), dim=0)
v = torch.randn(8, device="cuda")
g = -torch.rand_like(k)
for beta in [0., .5, 1.]:
    y = torch.empty_like(s)
    update[(1,)](s, k, v, g, y, beta, 16, 8)
    old = g.exp()[:, None]*s
    ref = old + torch.outer(k, beta*(v - k @ old))
    print("β", beta, "读回误差", (k @ y - v).norm().item())
    torch.testing.assert_close(y, ref)
    if beta == 1.:
        torch.testing.assert_close(k @ y, v)
print("PASS  KDA · 单步 Delta 写入")
