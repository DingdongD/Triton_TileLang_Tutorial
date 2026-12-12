"""LayerNorm 与仿射变换"""
import torch
import triton
import triton.language as tl


@triton.jit
def norm(x, w, bias, out, n, B: tl.constexpr):
    j = tl.arange(0, B)
    i = tl.program_id(0) * n + j
    a = tl.load(x + i, j < n, other=0.)
    mu = tl.div_rn(tl.sum(a, 0), tl.full((), n, tl.float32))
    delta = tl.where(j < n, a - mu, 0.)
    var = tl.sum(delta * delta, 0) / n
    gain = tl.load(w + j, j < n, other=0.)
    offset = tl.load(bias + j, j < n, other=0.)
    tl.store(out + i, delta / tl.sqrt(var + 1.e-5) * gain + offset, j < n)


torch.manual_seed(10)
for n in (13, 128, 257):
    x = torch.randn(32, n, device="cuda") + 2
    x[0].fill_(3.)
    w, b = torch.randn(2, n, device="cuda")
    y = torch.empty_like(x)
    norm[(32,)](x, w, b, y, n, triton.next_power_of_2(n))
    # 常数行的极小均值舍入差会被 rsqrt(eps) 放大，用双精度参考。
    ref = torch.nn.functional.layer_norm(x.double(), (n,), w.double(), b.double()).float()
    torch.testing.assert_close(y[0], b, atol=0, rtol=0)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
    print(n, "常数行的输出与 bias 最大差", (y[0]-b).abs().max().item())
print("PASS  LayerNorm 与仿射变换")
