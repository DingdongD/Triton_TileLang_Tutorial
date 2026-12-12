"""RGBA 通道反色"""
import torch
import triton
import triton.language as tl


@triton.jit
def invert(src, dst, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(src + i, i < n, other=0).to(tl.int32)
    color = tl.where(i % 4 == 3, v, 255 - v)
    tl.store(dst + i, color, i < n)


x = torch.randint(0, 256, (7, 13, 4), dtype=torch.uint8, device="cuda")
x[0, 0] = torch.tensor([0, 128, 255, 77], device="cuda")
y = torch.empty_like(x)
n = x.numel()
invert[(triton.cdiv(n, 128),)](x, y, n, 128)
torch.testing.assert_close(y[..., :3], 255 - x[..., :3])
torch.testing.assert_close(y[..., 3], x[..., 3])
print("首像素", y[0, 0].tolist())
print("PASS  RGBA 通道反色")
