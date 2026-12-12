"""沿最后一维做 Softmax，并用 autograd 检查梯度。"""
import torch
import triton
import triton.language as tl


@triton.jit
def forward(x, y, n, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.program_id(0) * n + col
    row = tl.load(x + idx, col < n, other=-float("inf"))
    w = tl.exp(row - tl.max(row, 0))
    tl.store(y + idx, w / tl.sum(w, 0), col < n)


@triton.jit
def backward(y, dy, dx, n, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.program_id(0) * n + col
    p = tl.load(y + idx, col < n, other=0.0)
    g = tl.load(dy + idx, col < n, other=0.0)
    tl.store(dx + idx, p * (g - tl.sum(p * g, 0)), col < n)


torch.manual_seed(7)
for n in [1, 13, 128, 513]:
    x = (torch.randn(32, n, device="cuda") - 100).requires_grad_()
    y, dy, dx = torch.empty_like(x), torch.randn_like(x), torch.empty_like(x)
    block = triton.next_power_of_2(n)
    forward[(32,)](x, y, n, block)
    backward[(32,)](y, dy, dx, n, block)
    ref = x.softmax(dim=1)
    ref.backward(dy)
    torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(dx, x.grad, atol=1e-6, rtol=1e-5)
    print(f"n={n:3}  BLOCK={block}  行和={y[0].sum().item():.6f}")
print("PASS  Softmax 前向与反向")
