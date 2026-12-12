"""数组反转与逆操作"""
import torch
import triton
import triton.language as tl


@triton.jit
def reverse(x, out, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(x + n - 1 - i, i < n, other=0)
    tl.store(out + i, value, mask=i < n)


for n in (1, 63, 64, 65, 777):
    x = torch.arange(n, device="cuda")
    out, restored = torch.empty_like(x), torch.empty_like(x)
    grid = (triton.cdiv(n, 64),)
    reverse[grid](x, out, n, 64)
    reverse[grid](out, restored, n, 64)
    torch.testing.assert_close(out, x.flip(0))
    torch.testing.assert_close(restored, x)
    print(n, "首尾", out[0].item(), out[-1].item())
print("PASS  数组反转与逆操作")
