import torch
import triton
import triton.language as tl


@triton.jit
def _mul_relu_block_back_kernel(x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    offs0 = tl.program_id(0).to(tl.int64) * B0 + tl.arange(0, B0)
    mask0 = offs0 < N0
    out_dtype: tl.constexpr = dz_ptr.dtype.element_ty
    x = tl.load(x_ptr + offs0, mask=mask0, other=0).to(out_dtype)
    acc_dtype: tl.constexpr = dx_ptr.dtype.element_ty
    partial = tl.full((B0,), 0, acc_dtype)
    num_row_tiles = (N1 - 1) // B1 + 1
    for tile_row in range(tl.program_id(1), num_row_tiles, tl.num_programs(1)):
        offs1 = tile_row.to(tl.int64) * B1 + tl.arange(0, B1)
        mask1 = offs1 < N1
        y = tl.load(y_ptr + offs1, mask=mask1, other=0).to(out_dtype)
        offsets = offs1[:, None] * N0 + offs0[None, :]
        mask = mask1[:, None] & mask0[None, :]
        dz = tl.load(dz_ptr + offsets, mask=mask, other=0)
        # Cast the forward product to its output type before testing its sign.
        product = (x[None, :] * y[:, None]).to(out_dtype)
        grad = (dz * y[:, None]).to(out_dtype)
        grad = tl.where((product > 0) & mask, grad, 0)
        partial += tl.sum(grad.to(acc_dtype), axis=0)

    if tl.num_programs(1) == 1:
        tl.store(dx_ptr + offs0, partial, mask=mask0)
    else:
        tl.atomic_add(dx_ptr + offs0, partial, mask=mask0, sem="relaxed")


def mul_relu_block_back_triton(x: torch.Tensor, y: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda and dz.is_cuda
    N0 = x.numel()
    N1 = y.numel()
    assert dz.shape == (N1, N0)
    B0 = 32
    B1 = 32
    # CUDA limits the second grid dimension to 65,535 blocks.
    grid = (triton.cdiv(N0, B0), min(triton.cdiv(N1, B1), 65_535))
    out_dtype = torch.result_type(x, y)
    dz = dz.to(dtype=out_dtype).contiguous()
    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    dx = torch.zeros_like(x, dtype=acc_dtype)
    _mul_relu_block_back_kernel[grid](x, y, dz, dx, N0, N1, B0, B1)
    return dx.to(x.dtype)
