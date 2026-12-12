"""综合练习。先按公式写参考，再改写成逐行 kernel。"""
import torch
import triton
import triton.language as tl


@triton.jit
def rms(x, w, y, n, eps, B: tl.constexpr):
    col = tl.arange(0, B)
    pos = tl.program_id(0) * n + col
    a = tl.load(x + pos, col < n, other=0.).to(tl.float32)
    weight = tl.load(w + col, col < n, other=0.)
    scale = 1.0 / tl.sqrt(tl.sum(a * a, axis=0) / n + eps)
    tl.store(y + pos, a * scale * weight, mask=col < n)


torch.manual_seed(17)
eps = 1e-5
for n in [127, 128, 1003]:
    x = torch.randn(64, n, device="cuda")
    x[0].zero_()
    w = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    rms[(64,)](x, w, y, n, eps, triton.next_power_of_2(n))
    ref = x * torch.rsqrt(x.square().mean(1, keepdim=True) + eps) * w
    torch.testing.assert_close(y, ref, atol=2e-6, rtol=1e-5)
    print(f"n={n}  最大绝对误差={(y-ref).abs().max().item():.2e}")
print("PASS  RMSNorm")
