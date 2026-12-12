"""KDA · 块内三角求解 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def solve(q, k, v, g, beta, out, end, D: tl.constexpr):
    i = tl.arange(0, D)
    r, c = i[:, None], i[None, :]
    p = r*D + c
    prefix = tl.cumsum(tl.load(g + p), axis=0)
    left = tl.load(k + p) * tl.exp(prefix)
    right = tl.load(k + p) * tl.exp(-prefix)
    rate = tl.load(beta + i)[:, None]
    gram = tl.dot(left, tl.trans(right), input_precision="ieee")
    # L strictly lower triangular. (I + L)^(-1) = (I - L)(I + L²)...(I + L⁸).
    power = tl.where(r > c, -rate*gram, 0.)
    u = rate*tl.load(v + p)
    for step in tl.static_range(4):
        u = u + tl.dot(power, u, input_precision="ieee")
        power = tl.dot(power, power, input_precision="ieee")
    weights = tl.dot(tl.load(q + p)*tl.exp(prefix), tl.trans(right), input_precision="ieee")
    tl.store(out + p, tl.dot(tl.where(r >= c, weights, 0.), u, input_precision="ieee"))
    last = tl.sum(tl.where(r == D-1, prefix, 0.), axis=0)
    state = tl.dot(tl.trans(right), u, input_precision="ieee")
    tl.store(end + p, state * tl.exp(last)[:, None])


torch.manual_seed(69)
for strength in [0., .15]:
    q, k = torch.nn.functional.normalize(torch.randn((2, 16, 16), device="cuda"), dim=-1)
    q = q / 4
    v, g = torch.randn_like(q), -strength*torch.rand_like(q)
    beta = torch.rand(16, device="cuda")
    out, end = torch.empty_like(q), torch.empty_like(q)
    solve[(1,)](q, k, v, g, beta, out, end, 16)
    s = torch.zeros_like(q)
    ref = []
    for t in range(16):
        s = g[t].exp()[:, None]*s
        s += torch.outer(k[t], beta[t]*(v[t] - k[t] @ s))
        ref.append(q[t] @ s)
    print("衰减上限", strength, "输出和末状态误差", (out-torch.stack(ref)).abs().max().item(),
          (end-s).abs().max().item())
    torch.testing.assert_close(out, torch.stack(ref), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(end, s, atol=1e-5, rtol=1e-5)
print("PASS  KDA · 块内三角求解")
