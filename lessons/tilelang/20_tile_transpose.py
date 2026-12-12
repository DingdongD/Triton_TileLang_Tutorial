"""TileLang 二维转置"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N, B):
    @T.prim_func
    def kernel(x: T.Tensor((M, N), "float32"),
               y: T.Tensor((N, M), "float32")):
        with T.Kernel(T.ceildiv(M, B), T.ceildiv(N, B), threads=128) as (r, c):
            for i, j in T.Parallel(B, B):
                if r * B + i < M and c * B + j < N:
                    y[c * B + j, r * B + i] = x[r * B + i, c * B + j]
    return kernel


m, n = 49, 65
x = torch.arange(m*n, device="cuda", dtype=torch.float32).view(m, n)
op = build(m, n, 16)
y = op(x)
torch.testing.assert_close(y, x.T)
print("转置前后", tuple(x.shape), tuple(y.shape))
print("PASS  TileLang 二维转置")
