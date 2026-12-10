import torch
import triton
import triton.language as tl


@triton.jit
def _outer_add_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    offs0 = tl.program_id(0).to(tl.int64) * B0 + tl.arange(0, B0)
    mask0 = offs0 < N0
    dtype: tl.constexpr = z_ptr.dtype.element_ty
    x = tl.load(x_ptr + offs0, mask=mask0, other=0).to(dtype)
    num_row_tiles = (N1 - 1) // B1 + 1
    for tile_row in range(tl.program_id(1), num_row_tiles, tl.num_programs(1)):
        offs1 = tile_row.to(tl.int64) * B1 + tl.arange(0, B1)
        mask1 = offs1 < N1
        y = tl.load(y_ptr + offs1, mask=mask1, other=0).to(dtype)
        offsets = offs1[:, None] * N0 + offs0[None, :]
        if dtype == tl.int1:
            result = x[None, :] | y[:, None]
        else:
            result = x[None, :] + y[:, None]
        tl.store(z_ptr + offsets, result, mask=mask1[:, None] & mask0[None, :])


def add_vec_block_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda
    N0 = x.numel()
    N1 = y.numel()
    B0 = 32
    B1 = 32
    # CUDA limits the second grid dimension to 65,535 blocks.
    grid = (triton.cdiv(N0, B0), min(triton.cdiv(N1, B1), 65_535))
    z = torch.empty((N1, N0), dtype=torch.result_type(x, y), device=x.device)
    _outer_add_block_kernel[grid](x, y, z, N0, N1, B0, B1)
    return z
