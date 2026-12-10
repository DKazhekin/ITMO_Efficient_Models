import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "GROUP_M": 8}, num_warps=4, num_stages=2),
    ],
    key=["M", "N"],
)
@triton.jit
def _quantize_global_transpose(
    A, absmax_inv_ptr, B, stride_am, stride_an, stride_bn, stride_bm, M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tiles_m = (M - 1) // BLOCK_M + 1
    tiles_n = (N - 1) // BLOCK_N + 1
    tiles_per_group = GROUP_M * tiles_n
    first_m = pid // tiles_per_group * GROUP_M
    group_m = tl.minimum(tiles_m - first_m, GROUP_M)
    group_pid = pid % tiles_per_group
    pid_m = first_m + group_pid % group_m
    pid_n = group_pid // group_m

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    input_offsets = rows[:, None] * stride_am + cols[None, :] * stride_an
    values = tl.load(A + input_offsets, mask=mask, other=0).to(tl.float32)
    denominator = (1.0 / tl.load(absmax_inv_ptr)).to(tl.float32)
    scaled = 127.0 * values
    # Divide first only where the initial multiplication exceeds float32.
    normalized = tl.where(
        tl.abs(scaled) == float("inf"),
        127.0 * tl.div_rn(values, denominator),
        tl.div_rn(scaled, denominator),
    )
    quantized = libdevice.rint(normalized).to(tl.int8)

    output_offsets = cols[:, None] * stride_bn + rows[None, :] * stride_bm
    tl.store(B + output_offsets, tl.trans(quantized), mask=tl.trans(mask))


def quantize_global_transpose(x: torch.Tensor):
    assert x.is_cuda and x.ndim == 2 and x.dtype in (torch.float16, torch.float32)
    M, N = x.shape
    output = torch.empty((N, M), dtype=torch.int8, device=x.device)
    if x.numel() == 0:
        return output, x.new_zeros((1,), dtype=torch.float32)

    x = x.resolve_neg()
    absmax = x.abs().amax().to(torch.float32).reshape(1)
    absmax_inv = absmax.clamp_min(127.0 * 1e-8).double().reciprocal()

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)

    _quantize_global_transpose[grid](x, absmax_inv, output, *x.stride(), *output.stride(), M, N)
    return output, absmax
