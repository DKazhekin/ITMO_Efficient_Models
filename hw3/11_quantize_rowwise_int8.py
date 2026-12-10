import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _quantize_values(x, absmax):
    divisor = tl.where(absmax == 0, 1.0, absmax)
    scaled = 127.0 * x
    # Divide first only where the initial multiplication exceeds float32.
    normalized = tl.where(
        tl.abs(scaled) == float("inf"),
        127.0 * tl.div_rn(x, divisor),
        tl.div_rn(scaled, divisor),
    )
    quantized = libdevice.rint(normalized)
    return quantized.to(tl.int8)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["n_elements", "BLOCK_SIZE"],
)
@triton.jit
def _quantize_rowwise(x_ptr, output_ptr, output_maxs, n_elements, BLOCK_SIZE: tl.constexpr, P2: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    row_offset = row * BLOCK_SIZE
    if P2 <= 16_384:
        cols = tl.arange(0, P2)
        offsets = row_offset + cols
        mask = (cols < BLOCK_SIZE) & (offsets < n_elements)
        x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
        absmax = tl.max(tl.abs(x), axis=0)
        tl.store(output_ptr + offsets, _quantize_values(x, absmax), mask=mask)
    else:
        CHUNK: tl.constexpr = 4096
        lanes = tl.arange(0, CHUNK)
        maxima = tl.full((CHUNK,), 0.0, tl.float32)
        for block in range(tl.cdiv(BLOCK_SIZE, CHUNK)):
            cols = block.to(tl.int64) * CHUNK + lanes
            offsets = row_offset + cols
            mask = (cols < BLOCK_SIZE) & (offsets < n_elements)
            x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
            maxima = tl.maximum(maxima, tl.abs(x))
        absmax = tl.max(maxima, axis=0)
        for block in range(tl.cdiv(BLOCK_SIZE, CHUNK)):
            cols = block.to(tl.int64) * CHUNK + lanes
            offsets = row_offset + cols
            mask = (cols < BLOCK_SIZE) & (offsets < n_elements)
            x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
            tl.store(output_ptr + offsets, _quantize_values(x, absmax), mask=mask)
    tl.store(output_maxs + row, absmax)


def quantize_rowwise(x: torch.Tensor):
    assert x.is_cuda and x.ndim == 2 and x.dtype in (torch.float16, torch.float32)
    n_rows, n_cols = x.shape
    output = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    maxs = torch.empty((n_rows,), dtype=torch.float16, device=x.device)
    if n_cols == 0:
        return output, maxs.zero_()
    if n_rows == 0:
        return output, maxs

    x = x.resolve_neg().contiguous()
    _quantize_rowwise[(n_rows,)](x, output, maxs, x.numel(), n_cols, triton.next_power_of_2(n_cols))
    return output, maxs
