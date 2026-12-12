"""同样的向量加法，改由 TileLang 分配并行工作。"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(N, BLOCK):
    @T.prim_func
    def kernel(x: T.Tensor((N,), "float32"),
               y: T.Tensor((N,), "float32"),
               z: T.Tensor((N,), "float32")):
        with T.Kernel(T.ceildiv(N, BLOCK), threads=128) as bx:
            for i in T.Parallel(BLOCK):
                pos = bx * BLOCK + i
                if pos < N:
                    z[pos] = x[pos] + y[pos]
    return kernel


torch.manual_seed(42)
for n in [256, 1003]:
    x, y = torch.randn(2, n, device="cuda")
    op = build(n, 256)
    z = op(x, y)
    torch.testing.assert_close(z, x + y)
    print(f"n={n}  末项={z[-1].item():.5f}")
print("PASS  TileLang 向量加法")
