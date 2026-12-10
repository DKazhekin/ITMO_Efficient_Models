import torch
import triton
import triton.language as tl


@triton.jit
def _long_sum_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    out_dtype: tl.constexpr = out_ptr.dtype.element_ty
    acc_dtype: tl.constexpr = tl.float32 if out_dtype == tl.float16 or out_dtype == tl.bfloat16 else out_dtype
    partial = tl.full((B1,), 0, acc_dtype)
    lanes = tl.arange(0, B1)
    for tile in range((T - 1) // B1 + 1):
        cols = tile.to(tl.int64) * B1 + lanes
        values = tl.load(x_ptr + row * T + cols, mask=cols < T, other=0)
        partial += values.to(acc_dtype)
    tl.store(out_ptr + row, tl.sum(partial, axis=0), mask=row < N0)


def sum_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.ndim == 2
    N0, T = x.shape
    # Use a power of two smaller than the width whenever the width exceeds one.
    B1 = 1 << min(10, max(0, (T - 1).bit_length() - 1))
    dtype = x.dtype if x.is_floating_point() else torch.int64
    out = torch.empty((N0,), dtype=dtype, device=x.device)
    _long_sum_kernel[(N0,)](x, out, N0, T, B1)
    return out
