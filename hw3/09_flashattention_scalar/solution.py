import torch
import triton
import triton.language as tl


@triton.jit
def _flashatt_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr, T, B1: tl.constexpr, LOG2E: tl.constexpr,
):
    head = tl.program_id(0)
    query = tl.load(q_ptr + head).to(tl.float32)
    tile_offs = tl.arange(0, B1)
    m = -float("inf")
    l = 0.0
    acc = 0.0

    for start in range(0, T, B1):
        offs = start + tile_offs
        mask = offs < T
        keys = tl.load(k_ptr + offs, mask=mask, other=0).to(tl.float32)
        values = tl.load(v_ptr + offs, mask=mask, other=0).to(tl.float32)
        scores = tl.where(mask, query * keys, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=0))
        center = tl.where(m_new == -float("inf"), 0.0, m_new)
        scale = tl.exp2((m - center) * LOG2E)
        weights = tl.exp2((scores - center) * LOG2E)
        l = l * scale + tl.sum(weights, axis=0)
        acc = acc * scale + tl.sum(weights * values, axis=0)
        m = m_new

    tl.store(out_ptr + head, acc / l)


def flashatt_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    t = k.numel()
    b1 = min(128, max(1, triton.next_power_of_2(t) // 2))
    out = torch.empty_like(q)
    _flashatt_kernel[(q.numel(),)](q, k, v, out, t, b1, 1.4426950408889634)
    return out
