import torch
import triton
import triton.language as tl


@triton.jit
def _mul_relu_block_back_kernel(
    x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr,
):
    pid1 = tl.program_id(0)
    pid0 = tl.program_id(1)
    offs0 = pid0 * B0 + tl.arange(0, B0)
    offs1 = pid1 * B1 + tl.arange(0, B1)

    mask0 = offs0 < N0
    mask1 = offs1 < N1
    x = tl.load(x_ptr + offs0, mask=mask0, other=0)
    y = tl.load(y_ptr + offs1, mask=mask1, other=0)

    offs = offs1[:, None] * N0 + offs0[None, :]
    mask = mask1[:, None] & mask0[None, :]
    dz = tl.load(dz_ptr + offs, mask=mask, other=0)

    u = y[:, None] * x[None, :]
    contributions = tl.where(u > 0, y[:, None] * dz, 0)
    partial_dx = tl.sum(contributions, axis=0)
    tl.atomic_add(dx_ptr + offs0, partial_dx, mask=mask0)


def mul_relu_block_back_triton(
    x: torch.Tensor, y: torch.Tensor, dz: torch.Tensor,
) -> torch.Tensor:
    n0, n1 = x.numel(), y.numel()
    b0 = min(32, max(1, triton.next_power_of_2(n0) // 2))
    b1 = min(32, max(1, triton.next_power_of_2(n1) // 2))
    grid = (triton.cdiv(n1, b1), triton.cdiv(n0, b0))
    dx = torch.zeros(n0, dtype=x.dtype, device=x.device)
    _mul_relu_block_back_kernel[grid](x, y, dz, dx, n0, n1, b0, b1)
    return dx
