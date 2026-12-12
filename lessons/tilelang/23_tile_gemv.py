"""矩阵向量乘 GEMV"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(a: T.Tensor((M, N), "float32"),
               x: T.Tensor((N,), "float32"),
               out: T.Tensor((M,), "float32")):
        with T.Kernel(M, threads=128) as r:
            products = T.alloc_fragment((N,), "float32")
            dot = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(N):
                products[j] = a[r, j] * x[j]
            T.reduce_sum(products, dot, dim=0)
            T.copy(dot, out[r:r+1])
    return kernel


torch.manual_seed(6)
a = torch.randn(127, 512, device="cuda")
x = torch.randn(512, device="cuda")
op = build(*a.shape)
y = op(a, x)
ref = torch.mv(a, x)
torch.testing.assert_close(y, ref, atol=3e-5, rtol=1e-5)
print("最大误差", (y - ref).abs().max().item())
print("PASS  矩阵向量乘 GEMV")
