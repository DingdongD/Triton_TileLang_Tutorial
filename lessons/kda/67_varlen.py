"""KDA · 变长序列与状态隔离 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def packed(q, k, v, g, beta, cu, initial, y, final, K: tl.constexpr, V: tl.constexpr):
    seq = tl.program_id(0)
    start, stop = tl.load(cu + seq), tl.load(cu + seq + 1)
    i, j = tl.arange(0, K), tl.arange(0, V)
    p = seq*K*V + i[:, None]*V + j[None, :]
    s = tl.load(initial + p)
    for t in range(start, stop):
        key = tl.load(k + t*K + i)
        s = s * tl.exp(tl.load(g + t*K + i))[:, None]
        diff = tl.load(v + t*V + j) - tl.sum(key[:, None]*s, 0)
        s = s + key[:, None]*(diff*tl.load(beta+t))[None, :]
        query = tl.load(q + t*K + i)
        tl.store(y + t*V + j, tl.sum(query[:, None]*s, 0))
    tl.store(final + p, s)


torch.manual_seed(67)
cuts = [0, 1, 6, 6, 19]
cu = torch.tensor(cuts, device="cuda", dtype=torch.int32)
q, k = torch.nn.functional.normalize(torch.randn((2, cuts[-1], 16), device="cuda"), dim=-1)
q = q / 4
g = -torch.rand_like(k)
v = torch.randn((cuts[-1], 8), device="cuda")
beta = torch.rand(cuts[-1], device="cuda")
s0 = torch.randn((len(cuts)-1, 16, 8), device="cuda")
y, end = torch.empty_like(v), torch.empty_like(s0)
packed[(len(cuts)-1,)](q, k, v, g, beta, cu, s0, y, end, 16, 8)
for seq, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
    s = s0[seq]
    for t in range(lo, hi):
        s = s * g[t].exp()[:, None]
        s = s + torch.outer(k[t], beta[t]*(v[t] - k[t] @ s))
        torch.testing.assert_close(y[t], q[t] @ s)
    print("区间", lo, hi, "状态最大误差", (end[seq]-s).abs().max().item())
    torch.testing.assert_close(end[seq], s)
print("PASS  KDA · 变长序列与状态隔离")
