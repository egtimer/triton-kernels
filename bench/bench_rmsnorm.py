"""Benchmark the fused RMSNorm kernel against eager PyTorch.

For a set of (rows, n_cols) shapes it times the fused Triton kernel and the eager
reference, checks they agree, and reports milliseconds and the speedup. Needs a
CUDA device. Writes bench/results_rmsnorm.json.

    python bench/bench_rmsnorm.py
    python bench/bench_rmsnorm.py --dtype fp16 --rows 4096
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from triton_kernels.rmsnorm import HAVE_TRITON, rmsnorm_reference, rmsnorm_triton

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
DEFAULT_COLS = [768, 1024, 2048, 4096, 8192]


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
        w = torch.randn(n, device="cuda", dtype=dtype)
        if not torch.allclose(
            rmsnorm_triton(x, w).float(), rmsnorm_reference(x, w).float(), atol=1e-2, rtol=1e-2
        ):
            raise SystemExit(f"kernel disagrees with reference at rows={rows}, n={n}")
        fused = time_ms(rmsnorm_triton, x, w)
        eager = time_ms(rmsnorm_reference, x, w)
        results.append(
            {"rows": rows, "n_cols": n, "fused_ms": fused, "eager_ms": eager,
             "speedup": eager / fused}
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cols", type=int, nargs="+", default=DEFAULT_COLS)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results_rmsnorm.json")
    args = parser.parse_args(argv)

    if not HAVE_TRITON or not torch.cuda.is_available():
        print("needs Triton and a CUDA device", file=sys.stderr)
        return 1

    results = run(args.rows, args.cols, DTYPES[args.dtype])
    device = torch.cuda.get_device_name()
    args.out.write_text(json.dumps({"device": device, "dtype": args.dtype, "rows": args.rows,
                                    "results": results}, indent=2) + "\n")

    print(f"{device}, {args.dtype}, rows={args.rows}\n")
    print(f"{'n_cols':>8} {'fused ms':>10} {'eager ms':>10} {'speedup':>8}")
    for r in results:
        print(
            f"{r['n_cols']:>8} {r['fused_ms']:>10.4f} "
            f"{r['eager_ms']:>10.4f} {r['speedup']:>7.2f}x"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
