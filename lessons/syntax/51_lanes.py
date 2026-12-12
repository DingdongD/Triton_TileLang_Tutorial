"""tl.arange 与块内下标 · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def indices(out, B: tl.constexpr):
    # 一个实例一次生成 B 个地址。
    local = tl.arange(0, B)
    # 练习 · 算出 global_id，让不同块写到各自位置
    global_id = tl.program_id(0) * B + local
    tl.store(out + global_id, local)


for b in [4, 8]:
    out = torch.full((3 * b,), -1, device="cuda", dtype=torch.int32)
    indices[(3,)](out, B=b)
    print("每个块的局部下标", out.view(3, b).tolist())
    torch.testing.assert_close(out, torch.arange(b, device="cuda", dtype=out.dtype).repeat(3))
print("PASS  tl.arange 与块内下标")
