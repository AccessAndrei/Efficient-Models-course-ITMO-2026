import torch
import triton
import triton.language as tl


@triton.jit
def _outer_add_kernel(x_ptr, y_ptr, z_ptr, N0: tl.constexpr, N1: tl.constexpr):
    row_ids = tl.arange(0, N1)
    col_ids = tl.arange(0, N0)

    x = tl.load(x_ptr + col_ids)
    y = tl.load(y_ptr + row_ids)
    z = y[:, None] + x[None, :]

    offs = row_ids[:, None] * N0 + col_ids[None, :]
    tl.store(z_ptr + offs, z)


def outer_vector_add_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.ndim == y.ndim == 1, 'Ожидаются два вектора.'
    assert x.is_cuda and x.device == y.device, 'Нужен один CUDA device.'

    n0, n1 = x.numel(), y.numel()
    z = torch.empty((n1, n0), dtype=x.dtype, device=x.device)
    _outer_add_kernel[(1,)](x, y, z, n0, n1)
    return z
