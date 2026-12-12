"""注意力反向传播"""
import torch
import triton
import triton.language as tl


@triton.jit
def grads(q, k, v, grad, dq, dk, dv, scale, N: tl.constexpr):
    # 将短序列放在单个 program，反向时重新构造概率。
    a = tl.arange(0, N)
    ij = a[:, None]*N + a[None, :]
    Q, K, V, G = tl.load(q+ij), tl.load(k+ij), tl.load(v+ij), tl.load(grad+ij)
    s = tl.dot(Q, tl.trans(K), input_precision="ieee") * scale
    e = tl.exp(s - tl.max(s, 1)[:, None])
    p = e / tl.sum(e, 1)[:, None]
    dp = tl.dot(G, tl.trans(V), input_precision="ieee")
    ds = p * (dp - tl.sum(p*dp, 1)[:, None]) * scale
    tl.store(dq + ij, tl.dot(ds, K, input_precision="ieee"))
    tl.store(dk + ij, tl.dot(tl.trans(ds), Q, input_precision="ieee"))
    tl.store(dv + ij, tl.dot(tl.trans(p), G, input_precision="ieee"))


torch.manual_seed(34)
n = 32
q, k, v = [torch.randn(n, n, device="cuda", requires_grad=True) for _ in range(3)]
g = torch.randn_like(q)
out = (q @ k.T * n**-0.5).softmax(1) @ v
out.backward(g)
derived = [torch.empty_like(q) for _ in range(3)]
grads[(1,)](q, k, v, g, *derived, n**-0.5, n)
for name, y, x in zip(["dQ", "dK", "dV"], derived, [q, k, v]):
    torch.testing.assert_close(y, x.grad, atol=2e-5, rtol=1e-5)
    print(name, (y-x.grad).abs().max().item())
print("PASS  注意力反向传播")
