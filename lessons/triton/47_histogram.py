"""原子直方图"""
import torch
import triton
import triton.language as tl


@triton.jit
def histogram(x, counts, n, B: tl.constexpr):
    i = tl.program_id(0)*B + tl.arange(0,B)
    ids = tl.load(x+i, i < n, other=0)
    tl.atomic_add(counts+ids, 1, mask=i < n)


torch.manual_seed(47)
x = torch.randint(32, (10003,), device="cuda", dtype=torch.int32)
counts = torch.zeros(32, device="cuda", dtype=torch.int32)
histogram[(triton.cdiv(len(x),256),)](x, counts, len(x), 256)
torch.testing.assert_close(counts.long(), torch.bincount(x, minlength=32))
print("前五个桶", counts[:5].tolist())
print("PASS  原子直方图")
