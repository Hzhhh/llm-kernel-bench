# LLM Fused Kernel Benchmark (PyTorch vs. Triton)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![Triton](https://img.shields.io/badge/OpenAI-Triton-10b981)
![CUDA](https://img.shields.io/badge/CUDA-NVIDIA%20GPU-76b900)

High-performance **fused GPU kernels** written in **OpenAI Triton** for memory-bandwidth-bound LLM building blocks (**RMSNorm**, **SwiGLU**, and **Row-wise Softmax**), validated against PyTorch eager baselines for numerical accuracy (`FP16` & `BF16`) and benchmarked on real NVIDIA hardware.

---

## Benchmark Results

![LLM Kernel Benchmark Chart](assets/speedup_chart.png)

<!-- BENCHMARK_START -->
**Measured Hardware:** `NVIDIA GeForce RTX 3080` | **PyTorch:** `2.6.0+cu124` | **Triton:** `3.2.0` | **CUDA:** `12.4`

| Operator | Shape (FP16) | PyTorch (ms) | Triton (ms) | Speedup | Triton BW (GB/s) | Max Abs Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RMSNorm** | `4096x4096` | 1.0010 | 0.1009 | **9.92x** | 665.1 | `3.91e-03` |
| **RMSNorm** | `4096x8192` | 1.9644 | 0.1983 | **9.91x** | 677.0 | `3.91e-03` |
| **SwiGLU** | `4096x4096` | 0.9423 | 0.1491 | **6.32x** | 675.2 | `3.91e-03` |
| **SwiGLU** | `4096x11008` | 2.5058 | 0.3936 | **6.37x** | 687.3 | `1.95e-03` |
| **Softmax** | `4096x4096` | 0.4973 | 0.1001 | **4.97x** | 670.3 | `3.81e-06` |
| **Softmax** | `4096x8192` | 0.9915 | 0.1981 | **5.00x** | 677.5 | `3.81e-06` |
<!-- BENCHMARK_END -->

---

## Why These Kernels Are Faster

Standard PyTorch eager implementations of elementwise and reduction layers launch multiple sequential kernels and round-trip intermediate tensors to GPU HBM (High Bandwidth Memory). On modern GPUs, these layers are strictly **memory-bandwidth bound**, not compute bound.

Key optimizations implemented in this repository:
- **Single-Pass Kernel Fusion (`RMSNorm`, `Softmax`)**: Loads input rows from HBM once into on-chip SRAM/registers, performs variance/max/sum reductions in `FP32` for numerical stability, and writes normalized outputs back once.
- **Eliminated Intermediate Allocations (`SwiGLU`)**: Fuses `silu(gate) * up` into a single coalesced 1D tiled pass, cutting HBM traffic from multiple reads/writes down to 2 reads + 1 write.
- **Shape-Adaptive Warp Sizing & Safe Masking**: Dynamically tunes `BLOCK_SIZE` and `num_warps` for common LLM hidden sizes (`4096`, `8192`, `11008`) while safely masking non-power-of-2 dimensions.
- **Strict Numerical Verification**: Automated `pytest` suite checking both `FP16` and `BF16` across 2D and 3D `(Batch, SeqLen, HiddenDim)` tensors.

---

## Project Structure

```text
llm-kernel-bench/
├── kernels/
│   ├── rmsnorm.py          # Single-pass fused RMSNorm kernel + PyTorch baseline
│   ├── swiglu.py           # Fused SwiGLU (silu(gate) * up) kernel + PyTorch baseline
│   └── softmax.py          # Single-pass numerically stable Softmax kernel
├── tests/
│   └── test_accuracy.py    # pytest FP16/BF16 numerical accuracy & edge-shape checks
├── benchmarks/
│   └── run_bench.py        # Median latency, speedup, HBM bandwidth & chart generator
└── assets/
    └── speedup_chart.png   # Generated benchmark visualization
```

---

## Quick Start

```bash
# 1. Install dependencies (Linux + NVIDIA CUDA GPU recommended)
pip install -r requirements.txt

# 2. Verify FP16 & BF16 numerical accuracy against PyTorch
pytest -v

# 3. Run GPU benchmarks, generate chart, and update README metrics
python benchmarks/run_bench.py --update-readme
```

---

## License

MIT License.
