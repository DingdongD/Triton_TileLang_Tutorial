"""TileLang FlashAttention 前向"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(N, D, B):
    scale = D ** -0.5

    @T.prim_func
    def kernel(Q: T.Tensor((N, D), "float16"),
               K: T.Tensor((N, D), "float16"),
               V: T.Tensor((N, D), "float16"),
               O: T.Tensor((N, D), "float32")):
        with T.Kernel(N//B, threads=128) as bx:
            q = T.alloc_shared((B, D), "float16")
            k = T.alloc_shared((B, D), "float16")
            v = T.alloc_shared((B, D), "float16")
            s = T.alloc_fragment((B, B), "float32")
            p = T.alloc_shared((B, B), "float16")
            out = T.alloc_fragment((B, D), "float32")
            peak = T.alloc_fragment((B,), "float32")
            old = T.alloc_fragment((B,), "float32")
            total = T.alloc_fragment((B,), "float32")
            curr = T.alloc_fragment((B,), "float32")
            T.copy(Q[bx*B, 0], q)
            T.fill(peak, -T.infinity("float32"))
            T.clear(total)
            T.clear(out)
            for t in T.serial(N//B):
                T.copy(K[t*B, 0], k)
                T.copy(V[t*B, 0], v)
                T.clear(s)
                T.gemm(q, k, s, transpose_B=True)
                for i, j in T.Parallel(B, B):
                    s[i, j] = s[i, j] * scale
                T.copy(peak, old)
                T.reduce_max(s, peak, dim=1, clear=False)
                for i, j in T.Parallel(B, B):
                    s[i, j] = T.exp(s[i, j] - peak[i])
                T.reduce_sum(s, curr, dim=1)
                for i in T.Parallel(B):
                    total[i] = total[i]*T.exp(old[i]-peak[i]) + curr[i]
                for i, j in T.Parallel(B, D):
                    out[i, j] *= T.exp(old[i]-peak[i])
                T.copy(s, p)
                T.gemm(p, v, out)
            for i, j in T.Parallel(B, D):
                out[i, j] = out[i, j] / total[i]
            T.copy(out, O[bx*B, 0])
    return kernel


torch.manual_seed(37)
n, d, block = 128, 64, 64
assert n % block == 0
q, k, v = torch.randn(3, n, d, device="cuda", dtype=torch.float16)
op = build(n, d, block)
out = op(q, k, v)
ref = (q.float() @ k.float().T * d**-0.5).softmax(-1) @ v.float()
torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
print("误差", (out-ref).abs().max().item())
print("PASS  TileLang FlashAttention 前向")
