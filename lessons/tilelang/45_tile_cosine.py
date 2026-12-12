"""向量余弦相似度"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(x: T.Tensor((M, N), "float32"),
               y: T.Tensor((M, N), "float32"),
               out: T.Tensor((M,), "float32")):
        with T.Kernel(M, threads=128) as r:
            tmp = T.alloc_fragment((N,), "float32")
            dot = T.alloc_fragment((1,), "float32")
            xx = T.alloc_fragment((1,), "float32")
            yy = T.alloc_fragment((1,), "float32")
            for j in T.Parallel(N):
                tmp[j] = x[r,j]*y[r,j]
            T.reduce_sum(tmp, dot, dim=0)
            for j in T.Parallel(N):
                tmp[j] = x[r,j]*x[r,j]
            T.reduce_sum(tmp, xx, dim=0)
            for j in T.Parallel(N):
                tmp[j] = y[r,j]*y[r,j]
            T.reduce_sum(tmp, yy, dim=0)
            for i in T.Parallel(1):
                dot[i] = dot[i] / (T.max(T.sqrt(xx[i]), 1e-8)*T.max(T.sqrt(yy[i]), 1e-8))
            T.copy(dot, out[r:r+1])
    return kernel


x, y = torch.randn(2, 32, 256, device="cuda")
x[0].zero_()
x[1].copy_(y[1])
out = build(*x.shape)(x, y)
torch.testing.assert_close(out, torch.nn.functional.cosine_similarity(x, y))
print("零向量和相同向量", out[:2].tolist())
print("PASS  向量余弦相似度")
