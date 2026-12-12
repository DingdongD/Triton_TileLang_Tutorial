"""KDA · K3 多头递推前向 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def scan(q, k, v, gates, a, bias, b, start, out, last,
         T: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0, D)
    p = h*D*D + i[:, None]*D + i[None, :]
    state = tl.load(start + p)
    scale = tl.exp(tl.load(a + h))
    offset = tl.load(bias + h*D + i)
    for t in range(T):
        r = t*H + h
        addr = r*D + i
        qt, kt = tl.load(q + addr), tl.load(k + addr)
        qt = qt / tl.sqrt(tl.sum(qt*qt, 0) + 1e-6)
        kt = kt / tl.sqrt(tl.sum(kt*kt, 0) + 1e-6)
        g = -5. * tl.sigmoid(scale * (tl.load(gates + addr) + offset))
        state = state * tl.exp(g)[:, None]
        delta = tl.load(v + addr) - tl.sum(kt[:, None]*state, 0)
        beta = tl.sigmoid(tl.load(b + r))
        state = state + kt[:, None]*(beta*delta)[None, :]
        tl.store(out + addr, tl.sum(qt[:, None]*state, 0) / tl.sqrt(float(D)))
    tl.store(last + p, state)


torch.manual_seed(66)
for t, h, d in [(1, 1, 16), (17, 3, 32)]:
    q, k, v, g = torch.randn((4, t, h, d), device="cuda")
    a = torch.randn(h, device="cuda")
    bias = torch.randn((h, d), device="cuda")
    b = torch.randn((t, h), device="cuda")
    s = torch.randn((h, d, d), device="cuda")
    y, end = torch.empty_like(v), torch.empty_like(s)
    scan[(h,)](q, k, v, g, a, bias, b, s, y, end, t, h, d)

    def norm(x):
        return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()

    decay = (-5 * torch.sigmoid(a.exp()[:, None]*(g+bias))).exp()
    ref = []
    for query, key, value, gate, beta in zip(norm(q), norm(k), v, decay, b.sigmoid()):
        s = s * gate[:, :, None]
        diff = value - torch.einsum("hi,hij->hj", key, s)
        s = s + torch.einsum("h,hi,hj->hij", beta, key, diff)
        ref.append(torch.einsum("hi,hij->hj", query, s) / d**.5)
    print("T H D", t, h, d, "输出、末状态误差", (y-torch.stack(ref)).abs().max().item(),
          (end-s).abs().max().item())
    torch.testing.assert_close(y, torch.stack(ref), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(end, s, atol=2e-5, rtol=2e-5)
print("PASS  KDA · K3 多头递推前向")
