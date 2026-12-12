"""三维网格批量矩阵乘"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(B, M, N, K):
    @T.prim_func
    def kernel(a: T.Tensor((B, M, K), "float16"),
               b: T.Tensor((B, K, N), "float16"),
               c: T.Tensor((B, M, N), "float32")):
        with T.Kernel(N//64, M//64, B, threads=128) as (x, y, z):
            lhs = T.alloc_shared((64, 32), "float16")
            rhs = T.alloc_shared((32, 64), "float16")
            acc = T.alloc_fragment((64, 64), "float32")
            T.clear(acc)
            for k in T.Pipelined(K//32, num_stages=2):
                T.copy(a[z, y*64:y*64+64, k*32:k*32+32], lhs)
                T.copy(b[z, k*32:k*32+32, x*64:x*64+64], rhs)
                T.gemm(lhs, rhs, acc)
            T.copy(acc, c[z, y*64:y*64+64, x*64:x*64+64])
    return kernel


batch, m, n, k = 3, 64, 128, 96
assert m % 64 == n % 64 == k % 32 == 0
a = torch.randn(batch, m, k, device="cuda", dtype=torch.float16)
b = torch.randn(batch, k, n, device="cuda", dtype=torch.float16)
a[1].zero_()
op = build(batch, m, n, k)
y = op(a, b)
torch.testing.assert_close(y, torch.bmm(a.float(), b.float()), atol=2e-4, rtol=1e-4)
print("每批范数", y.norm(dim=(1, 2)).tolist())
print("PASS  三维网格批量矩阵乘")
