"""自动调优 SAXPY"""
import torch
import triton
import triton.language as tl


@triton.autotune(configs=[
    triton.Config({"B": 128}, num_warps=2),
    triton.Config({"B": 512}, num_warps=4),
    triton.Config({"B": 1024}, num_warps=8),
], key=["n"])
@triton.jit
def saxpy(x, y, out, alpha, n, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(x + j, j < n, other=0.)
    b = tl.load(y + j, j < n, other=0.)
    tl.store(out + j, alpha * a + b, j < n)


for n in (8193, 1048576):
    x, y = torch.randn(2, n, device="cuda")
    out = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n, meta["B"]),)
    saxpy[grid](x, y, out, 1.25, n)
    torch.testing.assert_close(out, 1.25*x + y)
    print(n, "选中参数", saxpy.best_config)
print("PASS  自动调优 SAXPY")
