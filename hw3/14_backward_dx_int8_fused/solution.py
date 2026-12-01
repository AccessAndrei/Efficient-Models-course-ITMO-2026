import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
    ],
    key=["B", "IN", "OUT"],
)
@triton.jit
def _backward_dx_fused_kernel(
    dy_ptr, wq_ptr, w_scale_ptr, dx_ptr, B, IN, OUT,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_k = tl.arange(0, BLOCK_K)
    row_mask = rows < B
    col_mask = cols < IN
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for start in range(0, OUT, BLOCK_K):
        k = start + tile_k
        k_mask = k < OUT
        dy = tl.load(
            dy_ptr + rows[:, None] * OUT + k[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0,
        )
        w = tl.load(
            wq_ptr + cols[None, :] * OUT + k[:, None],
            mask=k_mask[:, None] & col_mask[None, :],
            other=0,
        )
        if PER_CHANNEL:
            scale = tl.load(w_scale_ptr + k, mask=k_mask, other=0)
            w = w.to(tl.float32) * scale[:, None]
            dy = dy.to(tl.float32)
        else:
            w = w.to(tl.float16)
        acc = tl.dot(dy, w, acc, input_precision="ieee", out_dtype=tl.float32)

    if not PER_CHANNEL:
        acc *= tl.load(w_scale_ptr)

    offs = rows[:, None] * IN + cols[None, :]
    tl.store(dx_ptr + offs, acc, mask=row_mask[:, None] & col_mask[None, :])


def backward_dx_int8_fused(
    dy: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    per_channel: bool = True,
) -> torch.Tensor:
    """Вернуть dX = dY @ (dequant(W_q))^T, dtype fp16, shape (B, IN)."""
    b, n_out = dy.shape
    n_in = w_q.shape[0]
    dx = torch.empty((b, n_in), dtype=torch.float16, device=dy.device)
    grid = lambda meta: (triton.cdiv(b, meta["BLOCK_M"]), triton.cdiv(n_in, meta["BLOCK_N"]))
    _backward_dx_fused_kernel[grid](
        dy, w_q, w_scale, dx, b, n_in, n_out, PER_CHANNEL=per_channel,
    )
    return dx
