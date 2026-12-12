"""TileLang 稳定 Softmax"""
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
            peak = T.alloc_fragment((1,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.copy(x[r, :], a)
            T.reduce_max(a, peak, dim=0)
            for j in T.Parallel(N):
                a[j] = T.exp(a[j] - peak[0])
            T.reduce_sum(a, total, dim=0)
            for j in T.Parallel(N):
                a[j] = a[j] / total[0]
            T.copy(a, y[r, :])
    return kernel


x = torch.randn(32, 256, device="cuda") * 3 + 1000
op = build(*x.shape)
y = op(x)
torch.testing.assert_close(y, x.softmax(1), atol=1e-6, rtol=1e-5)
print("前三行概率和", y.sum(1)[:3].tolist())
print("PASS  TileLang 稳定 Softmax")
