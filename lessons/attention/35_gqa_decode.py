"""GQA 单步解码"""
import torch
import triton
import triton.language as tl


@triton.jit
def decode(q, k, v, y, n, group, D: tl.constexpr, B: tl.constexpr):
    head = tl.program_id(0)
    kv = head // group
    j, d = tl.arange(0, B), tl.arange(0, D)
    x = tl.load(q + head*D + d)
    idx = (kv*n + j[:, None])*D + d[None, :]
    keys = tl.load(k + idx, j[:, None] < n, 0.)
    values = tl.load(v + idx, j[:, None] < n, 0.)
    s = tl.sum(keys*x[None, :], 1) * (1.0/tl.sqrt(float(D)))
    s = tl.where(j < n, s, -float("inf"))
    p = tl.exp(s - tl.max(s, 0))
    o = tl.sum(values*p[:, None], 0) / tl.sum(p, 0)
    tl.store(y + head*D + d, o)


heads, kv_heads, n, d = 8, 2, 97, 32
assert heads % kv_heads == 0
group = heads // kv_heads
q = torch.randn(heads, 1, d, device="cuda")
k, v = torch.randn(2, kv_heads, n, d, device="cuda")
out = torch.empty_like(q)
decode[(heads,)](q, k, v, out, n, group, d, triton.next_power_of_2(n))
kk, vv = [a.repeat_interleave(group, 0) for a in [k, v]]
ref = (q @ kk.transpose(1, 2) * d**-0.5).softmax(2) @ vv
torch.testing.assert_close(out, ref, atol=2e-6, rtol=1e-5)
print("每个 KV 头共享给", group, "个查询头")
print("PASS  GQA 单步解码")
