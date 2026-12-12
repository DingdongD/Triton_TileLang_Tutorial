"""精度转换与 FP32 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def square(x, out, B: tl.constexpr):
    i = tl.arange(0, B)
    # 练习 · 将加载的值先转成 tl.float32，赋给 v
    v = tl.load(x + i).to(tl.float32)
    tl.store(out + i, v * v)


x = torch.tensor([1., 8., 256., 300.], device="cuda", dtype=torch.float16)
out = torch.empty_like(x, dtype=torch.float32)
square[(1,)](x, out, B=4)
print("半精度结果", x.square().tolist(), "先升精度", out.tolist())
assert torch.isfinite(out).all()
torch.testing.assert_close(out, x.float().square())
print("PASS  精度转换与 FP32")
