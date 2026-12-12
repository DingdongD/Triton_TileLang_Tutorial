"""融合 ReLU，观察生成的 CUDA 源码。"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N, K, S=64, BK=32):
    @T.prim_func
    def kernel(a: T.Tensor((M, K), "float16"),
               b: T.Tensor((K, N), "float16"),
               c: T.Tensor((M, N), "float32")):
        with T.Kernel(N // S, M // S, threads=128) as (bx, by):
            left = T.alloc_shared((S, BK), "float16")
            right = T.alloc_shared((BK, S), "float16")
            acc = T.alloc_fragment((S, S), "float32")
            T.clear(acc)
            for t in T.Pipelined(K // BK, num_stages=2):
                T.copy(a[by * S, t * BK], left)
                T.copy(b[t * BK, bx * S], right)
                T.gemm(left, right, acc)
            # 完成所有 K 分块的求和后，才可以使用非线性函数。
            for i, j in T.Parallel(S, S):
                acc[i, j] = T.max(acc[i, j], 0.0)
            T.copy(acc, c[by * S, bx * S])
    return kernel


torch.manual_seed(1)
m, n, k = 128, 192, 64
assert m % 64 == n % 64 == k % 32 == 0, "本课仅支持整块"
a = torch.randn(m, k, device="cuda", dtype=torch.float16)
b = torch.randn(k, n, device="cuda", dtype=torch.float16)
op = build(m, n, k)
out = op(a, b)
ref = (a.float() @ b.float()).relu()
torch.testing.assert_close(out, ref, atol=2e-4, rtol=1e-4)
print("shape", tuple(out.shape), "max error", (out - ref).abs().max().item())
src = op.get_kernel_source()
print("CUDA 源码字符数", len(src))
print("\n".join(line for line in src.splitlines() if "gemm" in line or "max(" in line)[:900])
print("PASS  TileLang GEMM + ReLU")
