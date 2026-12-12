"""带步长的矩阵复制"""
import torch
import triton
import triton.language as tl


@triton.jit
def copy(x, out, n, src_stride, dst_stride, B: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    a = tl.load(x + row * src_stride + j, j < n, other=0.)
    tl.store(out + row * dst_stride + j, a, j < n)


for m, n in [(1, 1), (7, 129), (33, 33)]:
    src = torch.randn(m, n + 5, device="cuda")[:, :n]
    buf = torch.full((m, n + 2), -42., device="cuda")
    copy[(m, triton.cdiv(n, 128))](src, buf, n, src.stride(0), buf.stride(0), 128)
    torch.testing.assert_close(buf[:, :n], src)
    assert (buf[:, n:] == -42).all()
    print(m, n, "填充列保持原值")
print("PASS  带步长的矩阵复制")
