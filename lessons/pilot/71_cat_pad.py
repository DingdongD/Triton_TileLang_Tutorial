"""因果 Conv3D 前的拼接与填充 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def cat_pad(history, x, y, cached, current, P: tl.constexpr, B: tl.constexpr):
    # 单批、单通道的连续帧。输出开头固定保留 P 个历史位置。
    t = tl.program_id(0)
    i = tl.arange(0, B)
    old = cached - P + t
    prev = tl.load(history + old*B + i, mask=(old >= 0) & (t < P), other=0.)
    now = tl.load(x + (t-P)*B + i, mask=(t >= P) & (t-P < current), other=0.)
    tl.store(y + t*B + i, prev + now)


torch.manual_seed(71)
p = 2
x = torch.randn((5, 4, 4), device="cuda")
for cached in [0, 1, 2, 4]:
    old = torch.randn((max(cached, 1), 4, 4), device="cuda")
    y = torch.empty((p+x.size(0), 4, 4), device="cuda")
    cat_pad[(y.size(0),)](old, x, y, cached, x.size(0), p, 16)
    past = old[:cached][-p:]
    ref = torch.cat([x.new_zeros((p-len(past), 4, 4)), past, x])
    print("缓存", cached, "首像素时间线", y[:, 0, 0].tolist())
    torch.testing.assert_close(y, ref)
print("PASS  因果 Conv3D 前的拼接与填充")
