import torch
import triton
import triton.language as tl


@triton.jit
def _long_sum_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.sum(tl.full((1,), 0, x_ptr.dtype.element_ty), axis=0)

    for start in range(0, T, B1):
        offs = start + tl.arange(0, B1)
        tile = tl.load(x_ptr + row * T + offs, mask=offs < T, other=0)
        acc += tl.sum(tile, axis=0)

    tl.store(out_ptr + row, acc)


def sum_triton(x: torch.Tensor) -> torch.Tensor:
    n0, t = x.shape
    b1 = min(128, max(1, triton.next_power_of_2(t) // 2))
    out = torch.empty((n0,), dtype=x.dtype, device=x.device)
    _long_sum_kernel[(n0,)](x, out, n0, t, b1)
    return out
