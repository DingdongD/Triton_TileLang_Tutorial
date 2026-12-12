"""从标量到 tl.dot · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def matmul(a, b, c, D: tl.constexpr):
    i = tl.arange(0, D)
    offset = i[:, None] * D + i[None, :]
    x = tl.load(a + offset)
    y = tl.load(b + offset)
    # 练习 · 将 x、y 做矩阵乘，累加输出类型为 tl.float32，结果赋给 z
    z = tl.dot(x, y, out_dtype=tl.float32)
    tl.store(c + offset, z)


torch.manual_seed(61)
a = torch.randn((16, 16), device="cuda", dtype=torch.float16)
for b in [torch.eye(16, device="cuda", dtype=a.dtype), torch.randn_like(a)]:
    c = torch.empty_like(a, dtype=torch.float32)
    matmul[(1,)](a, b, c, D=16)
    ref = a.float() @ b.float()
    print("左上角", c[0, 0].item(), "最大误差", (c-ref).abs().max().item())
    torch.testing.assert_close(c, ref, atol=1e-4, rtol=1e-4)
print("PASS  从标量到 tl.dot")
