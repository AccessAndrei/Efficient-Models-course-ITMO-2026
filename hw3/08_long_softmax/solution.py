import torch
import triton
import triton.language as tl


@triton.jit
def _long_softmax_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    row_start = tl.program_id(0) * T
    tile_offs = tl.arange(0, B1)
    log2e: tl.constexpr = 1.4426950408889634

    row_max = -float("inf")
    for start in range(0, T, B1):
        offs = start + tile_offs
        tile = tl.load(x_ptr + row_start + offs, mask=offs < T, other=-float("inf"))
        row_max = tl.maximum(row_max, tl.max(tile.to(tl.float32), axis=0))

    row_sum = 0.0
    for start in range(0, T, B1):
        offs = start + tile_offs
        tile = tl.load(x_ptr + row_start + offs, mask=offs < T, other=-float("inf"))
        weights = tl.exp2((tile.to(tl.float32) - row_max) * log2e)
        row_sum += tl.sum(weights, axis=0)

    for start in range(0, T, B1):
        offs = start + tile_offs
        mask = offs < T
        tile = tl.load(x_ptr + row_start + offs, mask=mask, other=-float("inf"))
        weights = tl.exp2((tile.to(tl.float32) - row_max) * log2e)
        tl.store(out_ptr + row_start + offs, weights / row_sum, mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    n0, t = x.shape
    b1 = min(128, max(1, triton.next_power_of_2(t) // 2))
    out = torch.empty_like(x)
    _long_softmax_kernel[(n0,)](x, out, n0, t, b1)
    return out
