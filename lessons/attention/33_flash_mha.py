"""Triton FlashAttention 多头前向"""
import torch
import triton
import triton.language as tl


@triton.jit
def flash(Q, K, V, O, n, scale, D: tl.constexpr, B: tl.constexpr):
    # 将 batch 和 head 展平成一个网格轴，允许不完整的序列块。
    start = tl.program_id(1) * n * D
    i = tl.program_id(0)*B + tl.arange(0, B)
    d = tl.arange(0, D)
    qi = start + i[:, None]*D + d[None, :]
    q = tl.load(Q + qi, i[:, None] < n, 0.)
    m = tl.full((B,), -float("inf"), tl.float32)
    l = tl.zeros((B,), tl.float32)
    acc = tl.zeros((B, D), tl.float32)
    for t in range(tl.cdiv(n, B)):
        j = t*B + tl.arange(0, B)
        off = start + j[:, None]*D + d[None, :]
        k = tl.load(K + off, j[:, None] < n, 0.)
        v = tl.load(V + off, j[:, None] < n, 0.)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(j[None, :] < n, s, -float("inf"))
        peak = tl.maximum(m, tl.max(s, 1))
        fix = tl.exp(m - peak)
        p = tl.exp(s - peak[:, None])
        acc = acc*fix[:, None] + tl.dot(p.to(tl.float16), v)
        l = l*fix + tl.sum(p, 1)
        m = peak
    tl.store(O + qi, acc/l[:, None], i[:, None] < n)


torch.manual_seed(33)
for n in [17, 128, 197]:
    b, h, d, block = 2, 4, 32, 32
    q, k, v = torch.randn(3, b, h, n, d, device="cuda", dtype=torch.float16)
    out = torch.empty_like(q, dtype=torch.float32)
    flash[(triton.cdiv(n, block), b*h)](q, k, v, out, n, d**-0.5, d, block)
    ref = (q.float() @ k.float().transpose(-1, -2) * d**-0.5).softmax(-1) @ v.float()
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
    print(n, "max error", (out-ref).abs().max().item())
print("PASS  Triton FlashAttention 多头前向")
