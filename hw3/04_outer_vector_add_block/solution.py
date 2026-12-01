import torch
import triton
import triton.language as tl


@triton.jit
def _outer_add_block_kernel(
    x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    offs0 = pid0 * B0 + tl.arange(0, B0)
    offs1 = pid1 * B1 + tl.arange(0, B1)

    mask0 = offs0 < N0
    mask1 = offs1 < N1
    x = tl.load(x_ptr + offs0, mask=mask0)
    y = tl.load(y_ptr + offs1, mask=mask1)
    z = y[:, None] + x[None, :]

    offs = offs1[:, None] * N0 + offs0[None, :]
    mask = mask1[:, None] & mask0[None, :]
    tl.store(z_ptr + offs, z, mask=mask)


def add_vec_block_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.ndim == y.ndim == 1, 'Ожидаются два вектора.'
    assert x.is_cuda and x.device == y.device, 'Нужен один CUDA device.'

    n0, n1 = x.numel(), y.numel()
    b0 = min(32, max(1, triton.next_power_of_2(n0) // 2))
    b1 = min(32, max(1, triton.next_power_of_2(n1) // 2))
    grid = (triton.cdiv(n0, b0), triton.cdiv(n1, b1))
    z = torch.empty((n1, n0), dtype=x.dtype, device=x.device)
    _outer_add_block_kernel[grid](x, y, z, n0, n1, b0, b1)
    return z
