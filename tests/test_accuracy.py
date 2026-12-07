import pytest
import torch

from kernels import (
    pytorch_rmsnorm,
    pytorch_softmax,
    pytorch_swiglu,
    triton_rmsnorm,
    triton_softmax,
    triton_swiglu,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU is required to run Triton kernel accuracy tests.",
)


SHAPES = [
    (32, 128),
    (128, 768),
    (256, 1536),      # Non-power-of-2 hidden dimension (mask edge case)
    (512, 4096),      # LLaMA-8B hidden dimension
    (4, 128, 3072),   # 3D (Batch, SeqLen, HiddenDim)
]

DTYPES = [torch.float16, torch.bfloat16]


def _tolerances(dtype: torch.dtype):
    if dtype == torch.float16:
        return dict(atol=1e-3, rtol=1e-3)
    return dict(atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rmsnorm_accuracy(shape, dtype):
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    w = torch.randn(shape[-1], device="cuda", dtype=dtype)

    ref = pytorch_rmsnorm(x, w)
    out = triton_rmsnorm(x, w)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    torch.testing.assert_close(out, ref, **_tolerances(dtype))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_swiglu_accuracy(shape, dtype):
    torch.manual_seed(42)
    gate = torch.randn(shape, device="cuda", dtype=dtype)
    up = torch.randn(shape, device="cuda", dtype=dtype)

    ref = pytorch_swiglu(gate, up)
    out = triton_swiglu(gate, up)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    torch.testing.assert_close(out, ref, **_tolerances(dtype))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_softmax_accuracy(shape, dtype):
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=dtype)

    ref = pytorch_softmax(x)
    out = triton_softmax(x)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    torch.testing.assert_close(out, ref, **_tolerances(dtype))
