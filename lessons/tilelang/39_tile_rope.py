"""TileLang 半区旋转"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(x: T.Tensor((M, N), "float32"),
               cs: T.Tensor((M, N//2), "float32"),
               sn: T.Tensor((M, N//2), "float32"),
               y: T.Tensor((M, N), "float32")):
        with T.Kernel(M, threads=128) as r:
            for j in T.Parallel(N//2):
                y[r,j] = x[r,j]*cs[r,j] - x[r,j+N//2]*sn[r,j]
                y[r,j+N//2] = x[r,j]*sn[r,j] + x[r,j+N//2]*cs[r,j]
    return kernel


torch.manual_seed(39)
m, n = 32, 256
x = torch.randn(m, n, device="cuda")
op = build(m, n)
theta = torch.arange(m, device="cuda")[:, None]*10000.**(-torch.arange(0,n,2,device="cuda")/n)
c, s = theta.cos(), theta.sin()
out = op(x, c, s)
a, b = x.chunk(2, dim=1)
expected = torch.cat([a*c-b*s, b*c+a*s], 1)
torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-5)
print("最大误差", (out-expected).abs().max().item())
print("PASS  TileLang 半区旋转")
