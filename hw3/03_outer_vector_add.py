import torch
import triton
import triton.language as tl


@triton.jit
def _outer_add_kernel(x_ptr, y_ptr, z_ptr, N0: tl.constexpr, N1: tl.constexpr):
    rows = tl.arange(0, N1)
    cols = tl.arange(0, N0)
    dtype: tl.constexpr = z_ptr.dtype.element_ty
    x = tl.load(x_ptr + cols).to(dtype)
    y = tl.load(y_ptr + rows).to(dtype)
    offsets = rows[:, None] * N0 + cols[None, :]
    if dtype == tl.int1:
        result = x[None, :] | y[:, None]
    else:
        result = x[None, :] + y[:, None]
    tl.store(z_ptr + offsets, result)


def outer_vector_add_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda
    N0 = x.numel()
    N1 = y.numel()
    z = torch.empty((N1, N0), dtype=torch.result_type(x, y), device=x.device)
    _outer_add_kernel[(1,)](x, y, z, N0, N1)
    return z
