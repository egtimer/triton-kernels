"""Benchmark the fused softmax kernel against PyTorch.

Two baselines, for honesty: `torch.softmax` (the optimised library call) and a
naive multi-pass softmax (max, subtract, exp, sum, divide as separate ops). The
fused kernel is checked against torch.softmax first, then timed. Needs CUDA.
Writes bench/results_softmax.json.

    python bench/bench_softmax.py --dtype fp16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from triton_kernels.softmax import HAVE_TRITON, softmax_triton

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
DEFAULT_COLS = [768, 1024, 2048, 4096, 8192]


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    x = x - x.max(dim=-1, keepdim=True).values
    num = torch.exp(x)
    return num / num.sum(dim=-1, keepdim=True)


def torch_softmax(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)


def time_ms(fn, *args, warmup: int = 25, iters: int = 100) -> float:
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run(rows: int, cols: list[int], dtype: torch.dtype) -> list[dict]:
    results = []
    for n in cols:
        x = torch.randn(rows, n, device="cuda", dtype=dtype)
        if not torch.allclose(
            softmax_triton(x).float(), torch_softmax(x).float(), atol=1e-2, rtol=1e-2
        ):
            raise SystemExit(f"kernel disagrees with torch.softmax at rows={rows}, n={n}")
        fused = time_ms(softmax_triton, x)
        torch_ms = time_ms(torch_softmax, x)
        naive_ms = time_ms(naive_softmax, x)
        results.append(
            {
                "rows": rows,
                "n_cols": n,
                "fused_ms": fused,
                "torch_ms": torch_ms,
                "naive_ms": naive_ms,
                "speedup_vs_torch": torch_ms / fused,
                "speedup_vs_naive": naive_ms / fused,
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cols", type=int, nargs="+", default=DEFAULT_COLS)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results_softmax.json")
    args = parser.parse_args(argv)

    if not HAVE_TRITON or not torch.cuda.is_available():
        print("needs Triton and a CUDA device", file=sys.stderr)
        return 1

    results = run(args.rows, args.cols, DTYPES[args.dtype])
    device = torch.cuda.get_device_name()
    args.out.write_text(json.dumps({"device": device, "dtype": args.dtype, "rows": args.rows,
                                    "results": results}, indent=2) + "\n")

    print(f"{device}, {args.dtype}, rows={args.rows}\n")
    print(f"{'n_cols':>8} {'fused ms':>10} {'torch ms':>10} {'naive ms':>10} "
          f"{'vs torch':>9} {'vs naive':>9}")
    for r in results:
        print(
            f"{r['n_cols']:>8} {r['fused_ms']:>10.4f} {r['torch_ms']:>10.4f} "
            f"{r['naive_ms']:>10.4f} {r['speedup_vs_torch']:>8.2f}x {r['speedup_vs_naive']:>8.2f}x"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
