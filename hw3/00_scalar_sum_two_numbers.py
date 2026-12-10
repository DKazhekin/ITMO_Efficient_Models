import torch
import triton
import triton.language as tl


@triton.jit
def _sum2_kernel(x_ptr, y_ptr, z_ptr):
    x = tl.load(x_ptr)
    y = tl.load(y_ptr)
    tl.store(z_ptr, x + y)


def sum2_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and y.is_cuda
    assert x.numel() == 1 and y.numel() == 1
    z = torch.empty_like(x)
    _sum2_kernel[(1,)](x, y, z)
    return z
