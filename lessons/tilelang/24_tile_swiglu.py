"""融合 SwiGLU"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def build(M, N):
    @T.prim_func
    def kernel(x: T.Tensor((M, 2*N), "float32"),
               out: T.Tensor((M, N), "float32")):
        with T.Kernel(M, threads=128) as r:
            for j in T.Parallel(N):
                gate = x[r, j]
                value = x[r, j + N]
                out[r, j] = gate / (1.0 + T.exp(-gate)) * value
    return kernel


x = torch.randn(23, 1024, device="cuda")
gate, value = x.chunk(2, dim=1)
op = build(23, 512)
y = op(x)
ref = torch.nn.functional.silu(gate) * value
torch.testing.assert_close(y, ref)
print("输入输出", tuple(x.shape), tuple(y.shape))
print("PASS  融合 SwiGLU")
