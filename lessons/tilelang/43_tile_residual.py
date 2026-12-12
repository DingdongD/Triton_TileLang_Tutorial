"""残差与行缩放融合"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(x: T.Tensor((M, N), "float32"),
               skip: T.Tensor((M, N), "float32"),
               w: T.Tensor((M,), "float32"),
               y: T.Tensor((M, N), "float32")):
        with T.Kernel(M, threads=128) as r:
            for j in T.Parallel(N):
                y[r,j] = x[r,j] + skip[r,j] * w[r]
    return kernel


torch.manual_seed(43)
m, n = 32, 256
x = torch.randn(m, n, device="cuda")
op = build(m, n)
w = torch.linspace(0, 1, m, device="cuda")
skip = torch.randn_like(x)
out = op(x, skip, w)
expected = torch.addcmul(x, skip, w[:, None])
torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-5)
print("最大误差", (out-expected).abs().max().item())
print("PASS  残差与行缩放融合")
