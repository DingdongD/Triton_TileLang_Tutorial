"""KDA · 分块门控前缀和 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def prefix(g, out, n, D: tl.constexpr, B: tl.constexpr):
    block = tl.program_id(0)
    channel = tl.program_id(1)
    t = block*B + tl.arange(0, B)
    idx = t*D + channel
    log_g = tl.load(g + idx, mask=t < n, other=0.)
    tl.store(out + idx, tl.cumsum(log_g, axis=0), mask=t < n)


torch.manual_seed(64)
for n in [1, 8, 19]:
    d, b = 5, 8
    g = -torch.rand((n, d), device="cuda")
    y = torch.empty_like(g)
    prefix[(triton.cdiv(n, b), d)](g, y, n, d, b)
    ref = torch.cat([chunk.cumsum(0) for chunk in g.split(b)])
    print("长度", n, "各块首个通道的最终保留比例", [c[-1, 0].exp().item() for c in y.split(b)])
    torch.testing.assert_close(y, ref)
print("PASS  KDA · 分块门控前缀和")
