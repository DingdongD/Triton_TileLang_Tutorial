"""分页 KV 缓存读取"""
import torch
import triton
import triton.language as tl


@triton.jit
def unpack(cache, pages, out, d, P: tl.constexpr, D: tl.constexpr):
    token = tl.program_id(0)
    page = tl.load(pages + token // P)
    slot = token % P
    j = tl.arange(0, D)
    # K 和 V 共用一张页表。
    for kv in tl.static_range(2):
        i = ((page*P + slot)*2 + kv)*d + j
        x = tl.load(cache+i, j < d, 0.)
        tl.store(out + (token*2 + kv)*d + j, x, j < d)


n, page_size, d = 45, 16, 48
cache = torch.randn(8, page_size, 2, d, device="cuda")
pages = torch.tensor([6, 1, 4], device="cuda")
assert pages.numel()*page_size >= n and pages.min() >= 0 and pages.max() < len(cache)
out = torch.empty(n, 2, d, device="cuda")
unpack[(n,)](cache, pages, out, d, page_size, triton.next_power_of_2(d))
ref = cache[pages].reshape(-1, 2, d)[:n]
torch.testing.assert_close(out, ref)
print("顺序页", pages.tolist(), "尾页有效数", n % page_size)
print("PASS  分页 KV 缓存读取")
