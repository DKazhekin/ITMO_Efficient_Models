import torch
import triton
import triton.language as tl


@triton.jit
def _add_const_kernel(x_ptr, z_ptr, const_val, N: tl.constexpr):
    offsets = tl.program_id(0) * N + tl.arange(0, N)
    x = tl.load(x_ptr + offsets)
    tl.store(z_ptr + offsets, const_val + x)


def add_triton(x: torch.Tensor, const_val: int) -> torch.Tensor:
    assert x.is_cuda
    N = x.numel()
    grid = (1,)
    z = torch.empty_like(x)
    _add_const_kernel[grid](x, z, const_val, N)
    return z
