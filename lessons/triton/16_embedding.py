"""Embedding 查表"""
import torch
import triton
import triton.language as tl


@triton.jit
def lookup(table, ids, out, n, vocab, B: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(ids + row)
    j = tl.arange(0, B)
    valid = (token >= 0) & (token < vocab) & (j < n)
    values = tl.load(table + token * n + j, valid, other=0.)
    tl.store(out + row * n + j, values, j < n)


table = torch.randn(29, 81, device="cuda")
ids = torch.tensor([0, 28, 2, 2, -1, 29], device="cuda")
out = torch.empty(len(ids), 81, device="cuda")
lookup[(len(ids),)](table, ids, out, 81, 29, 128)
valid = (ids >= 0) & (ids < len(table))
ref = torch.zeros_like(out)
ref[valid] = table[ids[valid]]
torch.testing.assert_close(out, ref)
print("无效 ID 的向量范数", out[~valid].norm().item())
print("PASS  Embedding 查表")
