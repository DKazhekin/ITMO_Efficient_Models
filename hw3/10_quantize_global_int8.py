import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}),
        triton.Config({"BLOCK_SIZE": 2048}),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_global(x_ptr, absmax_inv_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
    wide_inv = tl.load(absmax_inv_ptr)
    inv = wide_inv.to(tl.float32)
    if inv == float("inf"):
        # A finite subnormal maximum can have a reciprocal outside float32.
        normalized = (x.to(tl.float64) * wide_inv).to(tl.float32)
    else:
        normalized = x * inv
    quantized = libdevice.rint(127.0 * normalized)
    tl.store(output_ptr + offsets, quantized.to(tl.int8), mask=mask)


def quantize_global(x: torch.Tensor):
    assert x.is_cuda and x.dtype in (torch.float16, torch.float32)
    n_elements = x.numel()
    output = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    if n_elements == 0:
        return output, x.new_zeros((1,))

    x = x.resolve_neg().contiguous()
    absmax = x.abs().amax().reshape(1)
    wide_absmax = absmax.to(torch.float64)
    absmax_inv = torch.where(wide_absmax == 0, 0.0, wide_absmax.reciprocal())
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _quantize_global[grid](x, absmax_inv, output, n_elements)
    return output, absmax
