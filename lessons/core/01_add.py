"""每个 program 负责 BLOCK 个元素。最后一块可能不满。"""
import torch
import triton
import triton.language as tl


@triton.jit
def add(x, y, out, n, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < n
    a = tl.load(x + pos, mask=valid, other=0.0)
    b = tl.load(y + pos, mask=valid, other=0.0)
    tl.store(out + pos, a + b, mask=valid)


torch.manual_seed(42)
BLOCK = 256
for n in [1, 255, 256, 257, 1003]:
    x, y = torch.randn(2, n, device="cuda")
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, BLOCK),)
    add[grid](x, y, out, n, BLOCK)
    torch.testing.assert_close(out, x + y)
    print(f"n={n:4}  grid={grid}  末块有效={n-(grid[0]-1)*BLOCK}")
print("PASS  向量加法与 PyTorch 一致")
