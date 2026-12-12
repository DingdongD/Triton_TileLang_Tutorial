"""融合交叉熵"""
import torch
import triton
import triton.language as tl


@triton.jit
def xent(x, labels, out, n, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    row = tl.load(x + r*n + j, j < n, other=-float("inf"))
    label = tl.load(labels + r)
    peak = tl.max(row, 0)
    logsum = tl.log(tl.sum(tl.exp(row - peak), 0))
    correct = tl.load(x + r*n + label)
    tl.store(out + r, (peak - correct) + logsum)


torch.manual_seed(4)
m, n = 31, 1003
x = torch.randn(m, n, device="cuda") + 1000
labels = torch.randint(n, (m,), device="cuda")
assert ((labels >= 0) & (labels < n)).all()
loss = torch.empty(m, device="cuda")
xent[(m,)](x, labels, loss, n, triton.next_power_of_2(n))
ref = torch.nn.functional.cross_entropy(x, labels, reduction="none")
torch.testing.assert_close(loss, ref)
print("平均损失", loss.mean().item())
print("PASS  融合交叉熵")
