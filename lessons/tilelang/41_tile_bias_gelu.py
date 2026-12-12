"""偏置与 GELU 融合"""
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
            for j in T.Parallel(N):
                z = x[r,j] + w[j]
                y[r,j] = z * 0.5 * (1.0 + T.tanh(0.7978845608 * (z + 0.044715*z*z*z)))
    return kernel


torch.manual_seed(41)
m, n = 32, 256
x = torch.randn(m, n, device="cuda")
op = build(m, n)
w = torch.randn(n, device="cuda")
out = op(x, w)
expected = torch.nn.functional.gelu(x+w, approximate="tanh")
torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-5)
print("最大误差", (out-expected).abs().max().item())
print("PASS  偏置与 GELU 融合")
