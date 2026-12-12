"""两阶段求和"""
import torch
import triton
import triton.language as tl


@triton.jit
def reduce(x, y, n, B: tl.constexpr):
    block = tl.program_id(0)
    i = block * B + tl.arange(0, B)
    a = tl.load(x + i, i < n, other=0.)
    tl.store(y + block, tl.sum(a, 0))


for n in (7, 8193, 65535):
    # 整数值存到浮点张量中，方便精确对照。
    x = (torch.arange(n, device="cuda") % 7).float()
    groups = triton.cdiv(n, 256)
    partial = torch.empty(groups, device="cuda")
    out = torch.empty(1, device="cuda")
    reduce[(groups,)](x, partial, n, 256)
    reduce[(1,)](partial, out, groups, triton.next_power_of_2(groups))
    torch.testing.assert_close(out[0], x.sum())
    print(n, "→", groups, "→", out.item())
print("PASS  两阶段求和")
