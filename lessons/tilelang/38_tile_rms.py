"""TileLang RMSNorm"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(x: T.Tensor((M, N), "float32"),
               w: T.Tensor((N,), "float32"),
               y: T.Tensor((M, N), "float32")):
        with T.Kernel(M, threads=128) as r:
            a = T.alloc_fragment((N,), "float32")
            s = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(N):
                a[j] = x[r,j] * x[r,j]
            T.reduce_sum(a, s, dim=0)
            for j in T.Parallel(N):
                y[r,j] = x[r,j] * w[j] / T.sqrt(s[0]/N + 1e-5)
    return kernel


torch.manual_seed(38)
m, n = 32, 256
x = torch.randn(m, n, device="cuda")
op = build(m, n)
w = torch.randn(n, device="cuda")
x[0].zero_()
out = op(x, w)
expected = x * torch.rsqrt(x.square().mean(1, keepdim=True)+1e-5) * w
torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-5)
print("最大误差", (out-expected).abs().max().item())
print("PASS  TileLang RMSNorm")
