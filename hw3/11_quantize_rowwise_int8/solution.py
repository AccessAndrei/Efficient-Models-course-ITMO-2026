import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["n_elements", "BLOCK_SIZE"],
)
@triton.jit
def _quantize_rowwise(
    x_ptr, output_ptr, output_maxs, n_elements,
    BLOCK_SIZE: tl.constexpr, P2: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, P2)
    offs = row * BLOCK_SIZE + cols
    mask = cols < BLOCK_SIZE
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)

    absmax = tl.max(tl.abs(x), axis=0)
    divisor = tl.where(absmax == 0, 1.0, absmax)
    q = libdevice.rint(127.0 * tl.div_rn(x, divisor)).to(tl.int8)
    tl.store(output_ptr + offs, q, mask=mask)
    tl.store(output_maxs + row, absmax)


def quantize_rowwise(x: torch.Tensor):
    n_rows, n_cols = x.shape
    p2 = triton.next_power_of_2(n_cols)
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    absmaxs = torch.empty((n_rows,), dtype=torch.float16, device=x.device)
    _quantize_rowwise[(n_rows,)](x, q, absmaxs, x.numel(), BLOCK_SIZE=n_cols, P2=p2)
    return q, absmaxs
