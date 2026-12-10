import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _flashatt_kernel(q_ptr, k_ptr, v_ptr, out_ptr, T, B1: tl.constexpr, LOG2E: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    score_dtype: tl.constexpr = q_ptr.dtype.element_ty
    acc_dtype: tl.constexpr = tl.float64 if out_ptr.dtype.element_ty == tl.float64 else tl.float32
    query = tl.load(q_ptr + row)
    lanes = tl.arange(0, B1)
    max_score = tl.full((), float("-inf"), acc_dtype)
    denominator = tl.full((), 0.0, acc_dtype)
    mean = tl.full((), 0.0, acc_dtype)
    for tile in range((T - 1) // B1 + 1):
        offsets = tile.to(tl.int64) * B1 + lanes
        mask = offsets < T
        keys = tl.load(k_ptr + offsets, mask=mask, other=0)
        values = tl.load(v_ptr + offsets, mask=mask, other=0).to(acc_dtype)
        scores = (query * keys).to(score_dtype).to(acc_dtype)
        scores = tl.where(mask, scores, float("-inf"))
        tile_max = tl.max(scores, axis=0)
        next_max = tl.maximum(max_score, tile_max, propagate_nan=tl.PropagateNan.ALL)
        # An all-negative-infinity prefix contributes zero until a finite score appears.
        shift = tl.where(next_max == float("-inf"), 0.0, next_max)
        old_shift = (max_score - shift) * LOG2E
        tile_shift = (scores - shift) * LOG2E
        if acc_dtype == tl.float64:
            scale = libdevice.exp2(old_shift)
            weights = libdevice.exp2(tile_shift)
        else:
            scale = tl.exp2(old_shift)
            weights = tl.exp2(tile_shift)
        old_mass = denominator * scale
        denominator = old_mass + tl.sum(weights, axis=0)
        safe_denominator = tl.where(denominator == 0, 1.0, denominator)
        # Keep the weighted accumulator normalized to avoid overflowing its numerator.
        weighted_values = (weights / safe_denominator) * values
        mean = mean * (old_mass / safe_denominator) + tl.sum(tl.where(mask, weighted_values, 0.0), axis=0)
        max_score = next_max

    tl.store(out_ptr + row, tl.where(denominator == 0, float("nan"), mean))


def flashatt_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.ndim <= 1 and k.ndim == v.ndim == 1 and k.shape == v.shape
    T = k.numel()
    score_dtype = torch.result_type(q, k)
    dtype = torch.promote_types(score_dtype, v.dtype)
    out = torch.empty(q.shape, dtype=dtype, device=q.device)
    if T == 0:
        return out.zero_()

    B1 = 1 << min(10, max(0, (T - 1).bit_length() - 1))
    q = q.to(score_dtype).contiguous()
    k = k.to(score_dtype).contiguous()
    _flashatt_kernel[(q.numel(),)](q, k, v.contiguous(), out, T, B1, 1.4426950408889634)
    return out
