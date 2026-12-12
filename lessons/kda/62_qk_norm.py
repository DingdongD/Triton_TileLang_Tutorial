"""KDA · Q/K 的 L2 归一化 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def unit(x, y, d, B: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, B)
    idx = row*d + i
    a = tl.load(x + idx, mask=i < d, other=0.).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(a*a, 0) + 1e-6)
    tl.store(y + idx, a * inv, mask=i < d)


torch.manual_seed(62)
for d in (13, 32, 128):
    qk = torch.randn((2, 7, d), device="cuda")
    qk[0, 0].zero_()
    y = torch.empty_like(qk)
    unit[(14,)](qk, y, d, B=triton.next_power_of_2(d))
    ref = qk / torch.sqrt(qk.square().sum(-1, keepdim=True) + 1e-6)
    print("维度", d, "零行与普通行的模长", y[0, :2].norm(dim=-1).tolist())
    torch.testing.assert_close(y, ref)
print("PASS  KDA · Q/K 的 L2 归一化")
