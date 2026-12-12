"""行内前缀和"""
import torch
import triton
import triton.language as tl


@triton.jit
def scan(x, inclusive, exclusive, n, B: tl.constexpr):
    j = tl.arange(0, B)
    i = tl.program_id(0) * n + j
    a = tl.load(x + i, j < n, other=0)
    prefix = tl.cumsum(a, axis=0)
    tl.store(inclusive + i, prefix, j < n)
    tl.store(exclusive + i, prefix - a, j < n)


for n in (5, 127, 512):
    x = torch.randint(0, 5, (16, n), device="cuda", dtype=torch.int32)
    a, b = torch.empty_like(x), torch.empty_like(x)
    scan[(16,)](x, a, b, n, triton.next_power_of_2(n))
    ref = x.cumsum(1, dtype=x.dtype)
    torch.testing.assert_close(a, ref)
    torch.testing.assert_close(b, ref - x)
    print(n, "含当前项", a[0, :5].tolist(), "不含", b[0, :5].tolist())
print("PASS  行内前缀和")
