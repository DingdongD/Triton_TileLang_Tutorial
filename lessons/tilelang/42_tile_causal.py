"""TileLang 因果 Softmax"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(x: T.Tensor((M, N), "float32"),
               y: T.Tensor((M, N), "float32")):
        with T.Kernel(M, threads=128) as r:
            a = T.alloc_fragment((N,), "float32")
            s = T.alloc_fragment((1,), "float32")
            peak = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(N):
                a[j] = T.if_then_else(j <= r, x[r,j], -T.infinity("float32"))
            T.reduce_max(a, peak, dim=0)
            for j in T.Parallel(N):
                a[j] = T.exp(a[j] - peak[0])
            T.reduce_sum(a, s, dim=0)
            for j in T.Parallel(N):
                y[r,j] = a[j]/s[0]
    return kernel


torch.manual_seed(42)
m, n = 32, 256
x = torch.randn(m, n, device="cuda")
op = build(m, n)
out = op(x)
upper = torch.ones_like(x, dtype=torch.bool).triu(1)
expected = x.masked_fill(upper, -torch.inf).softmax(1)
torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-5)
print("最大误差", (out-expected).abs().max().item())
print("PASS  TileLang 因果 Softmax")
