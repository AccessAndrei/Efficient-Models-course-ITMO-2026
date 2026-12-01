import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "GROUP_M": 8}, num_warps=4, num_stages=2),
    ],
    key=["M", "N"],
)
@triton.jit
def _quantize_global_transpose(
    A, absmax_inv_ptr, B, stride_am, stride_an, stride_bn, stride_bm, M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n = tl.cdiv(N, BLOCK_N)
    group_capacity = GROUP_M * tiles_n
    first_m = (pid // group_capacity) * GROUP_M
    group_size = tl.minimum(tiles_m - first_m, GROUP_M)
    local_pid = pid % group_capacity
    tile_m = first_m + local_pid % group_size
    tile_n = local_pid // group_size

    rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = (tile_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    input_offs = rows[:, None] * stride_am + cols[None, :] * stride_an
    x = tl.load(A + input_offs, mask=mask, other=0).to(tl.float64)
    absmax_inv = tl.load(absmax_inv_ptr)
    normalized = (x * absmax_inv).to(tl.float32)
    q = libdevice.rint(127.0 * normalized).to(tl.int8)

    output_offs = cols[:, None] * stride_bn + rows[None, :] * stride_bm
    tl.store(B + output_offs, tl.trans(q), mask=tl.trans(mask))


def quantize_global_transpose(x: torch.Tensor):
    """Return (q_T:int8[N,M], absmax:fp32[1])."""
    m, n = x.shape
    absmax = x.abs().amax().float().reshape(1)
    absmax_inv = absmax.clamp_min(127.0 * 1e-8).double().reciprocal()
    q_t = torch.empty((n, m), dtype=torch.int8, device=x.device)
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),
    )
    _quantize_global_transpose[grid](x, absmax_inv, q_t, *x.stride(), *q_t.stride(), m, n)
    return q_t, absmax
