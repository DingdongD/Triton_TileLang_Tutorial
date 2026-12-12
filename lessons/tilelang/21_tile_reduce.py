"""TileLang 行最大值"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(x: T.Tensor((M, N), "float32"),
               y: T.Tensor((M,), "float32")):
        with T.Kernel(M, threads=128) as r:
            a = T.alloc_fragment((N,), "float32")
            result = T.alloc_fragment((1,), "float32")
            T.copy(x[r, :], a)
            T.reduce_max(a, result, dim=0)
            T.copy(result, y[r:r+1])
    return kernel


x = -torch.rand(37, 512, device="cuda") - 2
op = build(*x.shape)
y = op(x)
torch.testing.assert_close(y, x.amax(1))
print("前三行最大值", y[:3].tolist())
print("PASS  TileLang 行最大值")
