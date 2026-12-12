"""分块在线因果注意力"""
import torch
import triton
import triton.language as tl


@triton.jit
def attention(q, k, v, out, n, scale, D: tl.constexpr, B: tl.constexpr):
    # 每个 program 处理 B 行 query，不把完整的 N×N 分数写回显存。
    i = tl.program_id(0) * B + tl.arange(0, B)
    d = tl.arange(0, D)
    query = tl.load(q + i[:, None]*D + d[None, :])
    peak = tl.full((B,), -float("inf"), tl.float32)
    total = tl.zeros((B,), tl.float32)
    acc = tl.zeros((B, D), tl.float32)
    for t in range(0, n // B):
        j = t * B + tl.arange(0, B)
        key = tl.load(k + j[:, None]*D + d[None, :])
        val = tl.load(v + j[:, None]*D + d[None, :])
        score = tl.dot(query, tl.trans(key)) * scale
        score = tl.where(i[:, None] >= j[None, :], score, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(score, 1))
        correction = tl.exp(peak - new_peak)
        p = tl.exp(score - new_peak[:, None])
        total = total * correction + tl.sum(p, 1)
        acc = acc * correction[:, None] + tl.dot(p.to(tl.float16), val)
        peak = new_peak
    tl.store(out + i[:, None]*D + d[None, :], acc / total[:, None])


torch.manual_seed(19)
n, d, block = 128, 32, 32
assert n % block == 0
q, k, v = torch.randn(3, n, d, device="cuda", dtype=torch.float16)
out = torch.empty(n, d, device="cuda")
attention[(n//block,)](q, k, v, out, n, d**-0.5, d, block)
score = (q.float() @ k.float().T) * d**-0.5
mask = torch.ones_like(score, dtype=torch.bool).tril()
ref = score.masked_fill(~mask, -torch.inf).softmax(1) @ v.float()
torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
torch.testing.assert_close(out[0], v[0].float())
print("最大绝对误差", (out-ref).abs().max().item())
print("PASS  分块在线因果注意力")
