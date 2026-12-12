"""矩阵乘前向与双输入梯度"""
import torch
import triton
import triton.language as tl


@triton.jit
def mm(a, b, c, sa, sb, sc, sd, K: tl.constexpr):
    # 本课三个维度都取 16 的倍数，支持视图转置。
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.program_id(1) * 16 + tl.arange(0, 16)
    acc = tl.zeros((16, 16), tl.float32)
    for k in range(K // 16):
        t = k * 16 + tl.arange(0, 16)
        left = tl.load(a + i[:, None]*sa + t[None, :]*sb)
        right = tl.load(b + t[:, None]*sc + j[None, :]*sd)
        acc = tl.dot(left, right, acc, input_precision="ieee")
    n = tl.num_programs(1) * 16
    tl.store(c + i[:, None]*n + j[None, :], acc)


def multiply(a, b):
    m, k = a.shape
    n = b.shape[1]
    assert b.shape[0] == k and m % 16 == n % 16 == k % 16 == 0
    out = torch.empty(m, n, device="cuda")
    mm[(m//16, n//16)](a, b, out, *a.stride(), *b.stride(), k)
    return out


torch.manual_seed(42)
x = torch.randn(32, 48, device="cuda", requires_grad=True)
w = torch.randn(48, 64, device="cuda", requires_grad=True)
g = torch.randn(32, 64, device="cuda")
ref = x @ w
ref.backward(g)
for name, actual, expected in [("Y", multiply(x, w), ref),
                               ("dX", multiply(g, w.T), x.grad),
                               ("dW", multiply(x.T, g), w.grad)]:
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    print(name, tuple(actual.shape), "最大误差", (actual-expected).abs().max().item())
print("PASS  矩阵乘前向与双输入梯度")
