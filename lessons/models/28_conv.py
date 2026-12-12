"""单通道 3×3 卷积"""
import torch
import triton
import triton.language as tl


@triton.jit
def conv(x, w, y, h, width, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row, col = i // width, i % width
    acc = tl.full((B,), 0., tl.float32)
    for di in tl.static_range(3):
        for dj in tl.static_range(3):
            r, c = row + di - 1, col + dj - 1
            valid = (r >= 0) & (r < h) & (c >= 0) & (c < width)
            val = tl.load(x + r*width + c, valid, other=0.)
            acc += val * tl.load(w + di*3 + dj)
    tl.store(y + i, acc, i < h*width)


torch.backends.cudnn.allow_tf32 = False
for h, width in [(1, 1), (3, 7), (33, 65)]:
    x = torch.randn(1, 1, h, width, device="cuda")
    w = torch.randn(1, 1, 3, 3, device="cuda")
    y = torch.empty_like(x)
    conv[(triton.cdiv(h*width, 128),)](x, w, y, h, width, 128)
    torch.testing.assert_close(y, torch.nn.functional.conv2d(x, w, padding=1))
    print(h, width, "左上角", y[0, 0, 0, 0].item())
print("PASS  单通道 3×3 卷积")
