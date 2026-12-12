"""启动网格与 program_id · 单文件练习，先预测输出再运行。"""
import torch
import triton
import triton.language as tl


@triton.jit
def stamp(out):
    # 每个程序实例写一个整数，互不覆盖。
    # 练习 · 将第 0 维的程序编号赋给 pid
    pid = tl.program_id(0)
    tl.store(out + pid, pid)


for grid in [1, 4, 7]:
    out = torch.full((grid,), -1, device="cuda", dtype=torch.int32)
    stamp[(grid,)](out)
    print("grid", grid, "编号", out.tolist())
    torch.testing.assert_close(out, torch.arange(grid, device="cuda", dtype=out.dtype))
print("PASS  启动网格与 program_id")
