"""二维最大池化"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(H, W):
    @T.prim_func
    def kernel(x: T.Tensor((H, W), "float32"),
               y: T.Tensor((H//2, W//2), "float32")):
        with T.Kernel(H//2, threads=128) as r:
            for j in T.Parallel(W//2):
                a = T.max(x[2*r, 2*j], x[2*r, 2*j+1])
                b = T.max(x[2*r+1, 2*j], x[2*r+1, 2*j+1])
                y[r,j] = T.max(a,b)
    return kernel


x = -torch.rand(65, 259, device="cuda")
op = build(*x.shape)
out = op(x)
ref = torch.nn.functional.max_pool2d(x[None, None], 2, 2)[0, 0]
torch.testing.assert_close(out, ref)
print("丢弃不完整窗口后", tuple(out.shape))
print("PASS  二维最大池化")
