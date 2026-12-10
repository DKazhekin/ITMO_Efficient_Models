import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _long_softmax_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * T
    lanes = tl.arange(0, B1)
    num_tiles = (T - 1) // B1 + 1
    acc_dtype: tl.constexpr = tl.float64 if x_ptr.dtype.element_ty == tl.float64 else tl.float32
    log2_e: tl.constexpr = 1.4426950408889634

    maxima = tl.full((B1,), float("-inf"), acc_dtype)
    for tile in range(num_tiles):
        cols = tile.to(tl.int64) * B1 + lanes
        values = tl.load(x_ptr + row_offset + cols, mask=cols < T, other=float("-inf"))
        maxima = tl.maximum(maxima, values.to(acc_dtype))
    row_max = tl.max(maxima, axis=0)

    sums = tl.full((B1,), 0.0, acc_dtype)
    compensation = tl.full((B1,), 0.0, acc_dtype)
    for tile in range(num_tiles):
        cols = tile.to(tl.int64) * B1 + lanes
        mask = cols < T
        values = tl.load(x_ptr + row_offset + cols, mask=mask, other=float("-inf"))
        shifted = (values.to(acc_dtype) - row_max) * log2_e
        if acc_dtype == tl.float64:
            numerator = libdevice.exp2(shifted)
        else:
            numerator = tl.exp2(shifted)
        # Keep small contributions when a lane already holds a large sum.
        increment = tl.where(mask, numerator, 0.0) - compensation
        updated = sums + increment
        compensation = (updated - sums) - increment
        sums = updated
    denominator = tl.sum(sums, axis=0)

    for tile in range(num_tiles):
        cols = tile.to(tl.int64) * B1 + lanes
        mask = cols < T
        values = tl.load(x_ptr + row_offset + cols, mask=mask, other=float("-inf"))
        shifted = (values.to(acc_dtype) - row_max) * log2_e
        if acc_dtype == tl.float64:
            numerator = libdevice.exp2(shifted)
        else:
            numerator = tl.exp2(shifted)
        tl.store(out_ptr + row_offset + cols, numerator / denominator, mask=mask & (row < N0))


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.ndim == 2
    N0, T = x.shape
    # Use a power of two smaller than the width whenever the width exceeds one.
    B1 = 1 << min(10, max(0, (T - 1).bit_length() - 1))
    out = torch.empty((N0, T), dtype=x.dtype, device=x.device)
    _long_softmax_kernel[(N0,)](x.contiguous(), out, N0, T, B1)
    return out
