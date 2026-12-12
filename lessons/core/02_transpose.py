"""二维 grid。用非方阵和有间隔的切片暴露索引错误。"""
import torch
import triton
import triton.language as tl


@triton.jit
def transpose(x, y, m, n, sr, sc, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    c = tl.program_id(1) * B + tl.arange(0, B)
    src = r[:, None] * sr + c[None, :] * sc
    valid = (r[:, None] < m) & (c[None, :] < n)
    tile = tl.load(x + src, valid, other=0.0)
    dst = c[:, None] * m + r[None, :]
    tl.store(y + dst, tl.trans(tile), tl.trans(valid))


B = 16
for m, n in [(3, 5), (33, 65), (128, 32)]:
    x = torch.arange(m * n * 2, device="cuda").reshape(m, -1)[:, ::2]
    y = torch.empty((n, m), device="cuda", dtype=x.dtype)
    grid = (triton.cdiv(m, B), triton.cdiv(n, B))
    transpose[grid](x, y, m, n, *x.stride(), B)
    torch.testing.assert_close(y, x.T)
    print(f"{m}×{n}  stride={x.stride()}  grid={grid}  → {n}×{m}")
print("PASS  二维转置")
