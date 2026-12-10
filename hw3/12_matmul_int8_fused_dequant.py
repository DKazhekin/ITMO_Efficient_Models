import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
    ],
    key=["B", "IN", "OUT", "PER_CHANNEL"],
)
@triton.jit
def _forward_int8_fused_kernel(
    x_q_ptr, x_scale_ptr, w_q_ptr, w_scale_ptr, b_ptr, y_ptr, B, IN, OUT,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PER_CHANNEL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tiles_n = (OUT - 1) // BLOCK_N + 1
    rows = (pid // tiles_n) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid % tiles_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
    for tile in range((IN - 1) // BLOCK_K + 1):
        inner = tile.to(tl.int64) * BLOCK_K + lanes
        x_offsets = rows[:, None] * IN + inner[None, :]
        w_offsets = inner[:, None] * OUT + cols[None, :]
        x_mask = (rows[:, None] < B) & (inner[None, :] < IN)
        w_mask = (inner[:, None] < IN) & (cols[None, :] < OUT)
        x = tl.load(x_q_ptr + x_offsets, mask=x_mask, other=0)
        w = tl.load(w_q_ptr + w_offsets, mask=w_mask, other=0)
        partial = tl.dot(x, w, out_dtype=tl.int32)
        # Keep the running sum out of the tensor core's saturating accumulator.
        acc = tl.inline_asm_elementwise("add.u32 $0, $1, $2;", "=r,r,r", [acc, partial],
                                        dtype=tl.int32, is_pure=True, pack=1)

    x_scale = tl.load(x_scale_ptr)
    if PER_CHANNEL:
        w_scale = tl.load(w_scale_ptr + cols, mask=cols < OUT, other=0)
        alpha = (x_scale * w_scale)[None, :]
    else:
        alpha = x_scale * tl.load(w_scale_ptr)
    # Round the dequantization product before applying the bias.
    y = libdevice.mul_rn(acc.to(tl.float32), alpha)
    if b_ptr is not None:
        bias = tl.load(b_ptr + cols, mask=cols < OUT, other=0).to(tl.float32)
        y = libdevice.add_rn(y, bias[None, :])
    offsets = rows[:, None] * OUT + cols[None, :]
    tl.store(y_ptr + offsets, y, mask=(rows[:, None] < B) & (cols[None, :] < OUT))


def matmul_int8_fused(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    per_channel: bool = True,
) -> torch.Tensor:
    assert x_q.is_cuda and w_q.device == x_q.device
    assert x_q.ndim == w_q.ndim == 2 and x_q.dtype == w_q.dtype == torch.int8
    B, IN = x_q.shape
    assert w_q.shape[0] == IN
    OUT = w_q.shape[1]
    assert x_scale.device == w_scale.device == x_q.device
    assert x_scale.dtype == w_scale.dtype == torch.float32 and x_scale.numel() == 1
    assert w_scale.numel() == (OUT if per_channel else 1)
    if bias is not None:
        assert bias.device == x_q.device and bias.dtype == torch.float16 and bias.shape == (OUT,)
        bias = bias.resolve_neg().contiguous()
    out = torch.empty((B, OUT), dtype=torch.float16, device=x_q.device)
    if out.numel() == 0:
        return out

    def grid(meta):
        return (triton.cdiv(B, meta["BLOCK_M"]) * triton.cdiv(OUT, meta["BLOCK_N"]),)

    with torch.cuda.device(x_q.device):
        _forward_int8_fused_kernel[grid](
            x_q.resolve_neg().contiguous(), x_scale.resolve_neg().contiguous(),
            w_q.resolve_neg().contiguous(), w_scale.resolve_neg().contiguous(),
            bias, out, B, IN, OUT, PER_CHANNEL=per_channel,
        )
    return out
