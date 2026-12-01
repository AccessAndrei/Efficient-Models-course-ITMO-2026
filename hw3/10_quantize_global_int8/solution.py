import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_stages=1),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_global(x_ptr, absmax_inv_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float64)
    absmax_inv = tl.load(absmax_inv_ptr)
    normalized = (x * absmax_inv).to(tl.float32)
    q = libdevice.rint(127.0 * normalized).to(tl.int8)
    tl.store(output_ptr + offs, q, mask=mask)


def quantize_global(x: torch.Tensor):
    x_flat = x.ravel()
    n_elements = x_flat.numel()
    absmax = x_flat.abs().amax().reshape(1)
    absmax_inv = torch.where(absmax != 0, absmax.double().reciprocal(), 0.0)
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _quantize_global[grid](x_flat, absmax_inv, q, n_elements)
    return q, absmax
