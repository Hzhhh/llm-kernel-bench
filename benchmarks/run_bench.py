import argparse
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import triton

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kernels import (
    pytorch_rmsnorm,
    pytorch_softmax,
    pytorch_swiglu,
    triton_rmsnorm,
    triton_softmax,
    triton_swiglu,
)


def _do_bench_ms(fn) -> float:
    """Measure median kernel latency in milliseconds across Triton 2.x/3.x."""
    res = triton.testing.do_bench(fn, warmup=25, rep=100)
    if isinstance(res, (tuple, list)):
        return float(res[0])
    return float(res)


def _run_suite(dtype: torch.dtype = torch.float16):
    configs = [
        # (op_name, label, M, N)
        ("RMSNorm", "RMSNorm\n(4096x4096)", 4096, 4096),
        ("RMSNorm", "RMSNorm\n(4096x8192)", 4096, 8192),
        ("SwiGLU", "SwiGLU\n(4096x4096)", 4096, 4096),
        ("SwiGLU", "SwiGLU\n(4096x11008)", 4096, 11008),
        ("Softmax", "Softmax\n(4096x4096)", 4096, 4096),
        ("Softmax", "Softmax\n(4096x8192)", 4096, 8192),
    ]

    results = []
    elem_bytes = torch.tensor([], dtype=dtype).element_size()

    for op_name, label, m, n in configs:
        torch.manual_seed(0)
        if op_name == "RMSNorm":
            x = torch.randn((m, n), device="cuda", dtype=dtype)
            w = torch.randn((n,), device="cuda", dtype=dtype)
            ref = pytorch_rmsnorm(x, w)
            out = triton_rmsnorm(x, w)
            pt_ms = _do_bench_ms(lambda: pytorch_rmsnorm(x, w))
            tr_ms = _do_bench_ms(lambda: triton_rmsnorm(x, w))
            # Minimum theoretical HBM traffic: read x + write y + read w
            bytes_moved = (2 * m * n + n) * elem_bytes
        elif op_name == "SwiGLU":
            gate = torch.randn((m, n), device="cuda", dtype=dtype)
            up = torch.randn((m, n), device="cuda", dtype=dtype)
            ref = pytorch_swiglu(gate, up)
            out = triton_swiglu(gate, up)
            pt_ms = _do_bench_ms(lambda: pytorch_swiglu(gate, up))
            tr_ms = _do_bench_ms(lambda: triton_swiglu(gate, up))
            # Read gate + read up + write out
            bytes_moved = (3 * m * n) * elem_bytes
        else:  # Softmax
            x = torch.randn((m, n), device="cuda", dtype=dtype)
            ref = pytorch_softmax(x)
            out = triton_softmax(x)
            pt_ms = _do_bench_ms(lambda: pytorch_softmax(x))
            tr_ms = _do_bench_ms(lambda: triton_softmax(x))
            # Read x + write y
            bytes_moved = (2 * m * n) * elem_bytes

        max_err = float((out.float() - ref.float()).abs().max().item())
        speedup = pt_ms / tr_ms
        pt_gbps = (bytes_moved / (pt_ms * 1e-3)) / 1e9
        tr_gbps = (bytes_moved / (tr_ms * 1e-3)) / 1e9

        results.append(
            {
                "op": op_name,
                "label": label,
                "shape": f"{m}x{n}",
                "dtype": str(dtype).replace("torch.", ""),
                "pytorch_ms": round(pt_ms, 4),
                "triton_ms": round(tr_ms, 4),
                "speedup": round(speedup, 2),
                "pytorch_gbps": round(pt_gbps, 1),
                "triton_gbps": round(tr_gbps, 1),
                "max_abs_err": float(f"{max_err:.2e}"),
            }
        )
        torch.cuda.empty_cache()

    return results


def _plot_results(results, gpu_name: str, out_path: Path):
    labels = [r["label"] for r in results]
    pt_gbps = [r["pytorch_gbps"] for r in results]
    tr_gbps = [r["triton_gbps"] for r in results]
    speedups = [r["speedup"] for r in results]

    x = np.arange(len(labels))
    width = 0.36

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.patch.set_facecolor("#0f172a")

    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0")
        ax.yaxis.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # Panel 1: Effective HBM Bandwidth (GB/s)
    bars_pt = ax1.bar(x - width / 2, pt_gbps, width, label="PyTorch Eager", color="#64748b")
    bars_tr = ax1.bar(x + width / 2, tr_gbps, width, label="Fused Triton", color="#10b981")
    ax1.set_title("Effective HBM Bandwidth (Higher is Better)", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("Bandwidth (GB/s)", color="#cbd5e1", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5, color="#e2e8f0")
    ax1.set_ylim(0, max(tr_gbps) * 1.25)
    ax1.legend(frameon=False, labelcolor="#f8fafc", loc="upper center", ncol=2)

    for bar in bars_tr:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(tr_gbps) * 0.02,
            f"{h:.0f}",
            ha="center",
            va="bottom",
            color="#34d399",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: Speedup vs PyTorch
    colors = ["#10b981" if s >= 1.0 else "#f59e0b" for s in speedups]
    bars_sp = ax2.bar(x, speedups, width=0.52, color=colors)
    ax2.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.2, label="PyTorch Baseline (1.0x)")
    ax2.set_title("Speedup vs. PyTorch Eager (FP16)", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax2.set_ylabel("Speedup (x)", color="#cbd5e1", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5, color="#e2e8f0")
    ax2.set_ylim(0, max(speedups) * 1.22)
    ax2.legend(frameon=False, labelcolor="#f8fafc", loc="upper right")

    for bar, s in zip(bars_sp, speedups):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(speedups) * 0.025,
            f"{s:.2f}x",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"LLM Fused Triton Kernel Benchmark  |  {gpu_name}  (FP16)",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def _format_markdown(results, gpu_name: str) -> str:
    lines = [
        f"**Measured Hardware:** `{gpu_name}` | **PyTorch:** `{torch.__version__}` | **Triton:** `{triton.__version__}` | **CUDA:** `{torch.version.cuda}`",
        "",
        "| Operator | Shape (FP16) | PyTorch (ms) | Triton (ms) | Speedup | Triton BW (GB/s) | Max Abs Error |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| **{r['op']}** | `{r['shape']}` | {r['pytorch_ms']:.4f} | {r['triton_ms']:.4f} "
            f"| **{r['speedup']:.2f}x** | {r['triton_gbps']:.1f} | `{r['max_abs_err']:.2e}` |"
        )
    return "\n".join(lines)


def _update_readme(readme_path: Path, markdown_block: str):
    text = readme_path.read_text(encoding="utf-8")
    pattern = r"(<!-- BENCHMARK_START -->)(.*?)(<!-- BENCHMARK_END -->)"
    replacement = f"\\1\n{markdown_block}\n\\3"
    new_text, count = re.subn(pattern, replacement, text, flags=re.DOTALL)
    if count == 0:
        raise RuntimeError("Could not find BENCHMARK_START/BENCHMARK_END markers in README.md")
    readme_path.write_text(new_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Fused Triton LLM Kernels vs PyTorch.")
    parser.add_argument("--update-readme", action="store_true", help="Automatically update README.md with measured results.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected. Please run this benchmark on an NVIDIA GPU machine (e.g., RTX 3080 / RTX 4090).")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running benchmarks on: {gpu_name} (CUDA {torch.version.cuda}, PyTorch {torch.__version__}, Triton {triton.__version__})")

    results = _run_suite(torch.float16)
    md = _format_markdown(results, gpu_name)
    print("\n" + md + "\n")

    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    chart_path = assets_dir / "speedup_chart.png"
    json_path = assets_dir / "benchmark_results.json"

    _plot_results(results, gpu_name, chart_path)
    json_path.write_text(
        json.dumps({"gpu": gpu_name, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved chart:   {chart_path}")
    print(f"Saved metrics: {json_path}")

    if args.update_readme:
        _update_readme(ROOT / "README.md", md)
        print(f"Updated:       {ROOT / 'README.md'}")


if __name__ == "__main__":
    main()
