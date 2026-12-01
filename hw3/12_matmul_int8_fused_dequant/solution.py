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
def _forward_int8_fused_kernel(
    x_q_ptr, x_scale_ptr, w_q_ptr, w_scale_ptr, b_ptr, y_ptr, B, IN, OUT,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    tile_k = tl.arange(0, BLOCK_K)
    row_mask = rows < B
    col_mask = cols < OUT
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    for start in range(0, IN, BLOCK_K):
        k = start + tile_k
        k_mask = k < IN
        x = tl.load(
            x_q_ptr + rows[:, None] * IN + k[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0,
        )
        w = tl.load(
            w_q_ptr + k[:, None] * OUT + cols[None, :],
            mask=k_mask[:, None] & col_mask[None, :],
            other=0,
        )
        acc = tl.dot(x, w, acc, out_dtype=tl.int32)

    x_scale = tl.load(x_scale_ptr)
    if PER_CHANNEL:
        w_scale = tl.load(w_scale_ptr + cols, mask=col_mask, other=0)
    else:
        w_scale = tl.load(w_scale_ptr)
    alpha = x_scale * w_scale
    y = acc.to(tl.float32) * alpha

    if b_ptr is not None:
        bias = tl.load(b_ptr + cols, mask=col_mask, other=0)
        y += bias[None, :]

    offs = rows[:, None] * OUT + cols[None, :]
    tl.store(y_ptr + offs, y, mask=row_mask[:, None] & col_mask[None, :])


def matmul_int8_fused(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    per_channel: bool = True,
) -> torch.Tensor:
    """Вернуть Y = dequant(X_q) @ dequant(W_q) + bias, dtype fp16, shape (B, OUT)."""
    b, n_in = x_q.shape
    n_out = w_q.shape[1]
    y = torch.empty((b, n_out), dtype=torch.float16, device=x_q.device)
    grid = lambda meta: (triton.cdiv(b, meta["BLOCK_M"]), triton.cdiv(n_out, meta["BLOCK_N"]))
    _forward_int8_fused_kernel[grid](
        x_q, x_scale, w_q, w_scale, bias, y, b, n_in, n_out, PER_CHANNEL=per_channel,
    )
    return y
