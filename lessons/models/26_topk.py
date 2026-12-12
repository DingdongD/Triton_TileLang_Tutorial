"""MoE 路由 Top-2"""
import torch
import triton
import triton.language as tl


@triton.jit
def top2(x, ids, weights, n, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    s = tl.load(x + r*n + j, j < n, other=-float("inf"))
    first = tl.argmax(s, 0)
    a = tl.max(s, 0)
    rest = tl.where(j == first, -float("inf"), s)
    second = tl.argmax(rest, 0)
    b = tl.max(rest, 0)
    p = 1. / (1. + tl.exp(b-a))
    tl.store(ids + r*2, first)
    tl.store(ids + r*2 + 1, second)
    tl.store(weights + r*2, p)
    tl.store(weights + r*2 + 1, 1.-p)


torch.manual_seed(7)
m, n = 37, 13
assert n >= 2
x = torch.randn(m, n, device="cuda")
ids = torch.empty(m, 2, dtype=torch.int64, device="cuda")
p = torch.empty(m, 2, device="cuda")
top2[(m,)](x, ids, p, n, triton.next_power_of_2(n))
# 此处输入无并列，实际路由要明确并列分数的处理规则。
values, indices = x.topk(2, dim=1)
torch.testing.assert_close(ids, indices)
torch.testing.assert_close(p, values.softmax(1))
print("首个 token 的专家与权重", ids[0].tolist(), p[0].tolist())
print("PASS  MoE 路由 Top-2")
