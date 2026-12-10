import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 16, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    ],
    key=["B", "IN", "OUT", "PER_CHANNEL"],
)
@triton.jit
def _backward_dx_fused_kernel(
    dy_ptr, wq_ptr, w_scale_ptr, dx_ptr, B, IN, OUT,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PER_CHANNEL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tiles_n = (IN - 1) // BLOCK_N + 1
    rows = (pid // tiles_n) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid % tiles_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for tile in range((OUT - 1) // BLOCK_K + 1):
        inner = tile.to(tl.int64) * BLOCK_K + lanes
        dy_offsets = rows[:, None] * OUT + inner[None, :]
        dy_mask = (rows[:, None] < B) & (inner[None, :] < OUT)
        dy = tl.load(dy_ptr + dy_offsets, mask=dy_mask, other=0)
        w_offsets = cols[None, :] * OUT + inner[:, None]
        w_mask = (cols[None, :] < IN) & (inner[:, None] < OUT)
        weights = tl.load(wq_ptr + w_offsets, mask=w_mask, other=0)
        if PER_CHANNEL:
            scale = tl.load(w_scale_ptr + inner, mask=inner < OUT, other=0)
            dequantized = weights.to(tl.float32) * scale[:, None]
            acc = tl.dot(dy.to(tl.float32), dequantized, acc, input_precision="ieee")
        else:
            acc = tl.dot(dy, weights.to(tl.float16), acc)

    if not PER_CHANNEL:
        acc *= tl.load(w_scale_ptr)
    offsets = rows[:, None] * IN + cols[None, :]
    tl.store(dx_ptr + offsets, acc, mask=(rows[:, None] < B) & (cols[None, :] < IN))


def backward_dx_int8_fused(
    dy: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    per_channel: bool = True,
) -> torch.Tensor:
    assert dy.is_cuda and w_q.device == w_scale.device == dy.device
    assert dy.ndim == w_q.ndim == 2 and dy.dtype == torch.float16 and w_q.dtype == torch.int8
    B, OUT = dy.shape
    IN = w_q.shape[0]
    assert w_q.shape[1] == OUT
    assert w_scale.dtype == torch.float32 and w_scale.numel() == (OUT if per_channel else 1)
    dx = torch.empty((B, IN), dtype=torch.float16, device=dy.device)
    if dx.numel() == 0:
        return dx

    def grid(meta):
        return (triton.cdiv(B, meta["BLOCK_M"]) * triton.cdiv(IN, meta["BLOCK_N"]),)

    with torch.cuda.device(dy.device):
        _backward_dx_fused_kernel[grid](
            dy.resolve_neg().contiguous(), w_q.resolve_neg().contiguous(),
            w_scale.resolve_neg().contiguous(), dx, B, IN, OUT, PER_CHANNEL=per_channel,
        )
    return dx
