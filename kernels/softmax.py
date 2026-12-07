import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_fwd_kernel(
    x_ptr,
    y_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass numerically stable row-wise Softmax kernel."""
    row_idx = tl.program_id(0)
    x_row_ptr = x_ptr + row_idx * stride_x_row
    y_row_ptr = y_ptr + row_idx * stride_y_row

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    numerator = tl.exp(x - x_max)
    denominator = tl.sum(numerator, axis=0)
    y = numerator / denominator

    tl.store(y_row_ptr + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Fused row-wise Softmax over the last dimension using Triton."""
    if not x.is_cuda:
        raise ValueError("triton_softmax requires a CUDA tensor.")

    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)

    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    if BLOCK_SIZE > 65536:
        raise ValueError(f"n_cols={n_cols} exceeds single-block limit (65536).")

    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 8192:
        num_warps = 16

    _softmax_fwd_kernel[(n_rows,)](
        x_2d,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y_2d.view(orig_shape)


def pytorch_softmax(x: torch.Tensor) -> torch.Tensor:
    """Standard PyTorch Softmax baseline."""
    return torch.softmax(x.float(), dim=-1).to(x.dtype)
