import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused SwiGLU elementwise kernel: out = silu(gate) * up in one HBM pass."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    silu_gate = gate * (1.0 / (1.0 + tl.exp(-gate)))
    out = silu_gate * up

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU activation: silu(gate) * up."""
    if not gate.is_cuda or not up.is_cuda:
        raise ValueError("triton_swiglu requires CUDA tensors.")
    if gate.shape != up.shape:
        raise ValueError(f"gate shape {gate.shape} must match up shape {up.shape}.")

    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n_elements = out.numel()

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    _swiglu_fwd_kernel[grid](
        gate_c,
        up_c,
        out,
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    return out


def pytorch_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Standard PyTorch eager SwiGLU baseline."""
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)
