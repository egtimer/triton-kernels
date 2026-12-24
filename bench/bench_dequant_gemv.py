"""Decode-time benchmark: weight-only int8 GEMV (M=1) vs fp16 torch.matmul.

At M=1 the matmul reads the whole weight once and is bound by the bytes it reads,
so int8 weights (half the bytes of fp16) should win. This is the latency-critical
path when an LLM generates one token at a time. For a few LLM-sized linear shapes
it times the fused int8 GEMV against `x @ w_fp16`, checks they agree, and reports
the speedup. Needs CUDA. Writes bench/results_dequant_gemv.json.

    python bench/bench_dequant_gemv.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from triton_kernels.dequant_matmul import HAVE_TRITON, dequant_matmul, quantize_weight_int8

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
# (K, N) for common Llama-style linears: qkv/o proj and the MLP up/down.
DEFAULT_SHAPES = [(4096, 4096), (4096, 11008), (11008, 4096), (4096, 12288)]


def time_ms(fn, *args, warmup: int = 50, iters: int = 200) -> float:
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


def run(shapes: list[tuple[int, int]], dtype: torch.dtype) -> list[dict]:
    results = []
    for k, n in shapes:
        w = torch.randn(k, n, device="cuda", dtype=torch.float32)
        w_q, scale = quantize_weight_int8(w, scale_dtype=dtype)
        w_q, scale = w_q.cuda(), scale.cuda()
        w_fp = w.to(dtype)
        x = torch.randn(1, k, device="cuda", dtype=dtype)
        if not torch.allclose(
            dequant_matmul(x, w_q, scale).float(), (x.float() @ (w_q.float() * scale.float())),
            atol=1e-1, rtol=1e-2,
        ):
            raise SystemExit(f"GEMV disagrees with reference at K={k}, N={n}")
        int8 = time_ms(dequant_matmul, x, w_q, scale)
        fp16 = time_ms(torch.matmul, x, w_fp)
        results.append({"k": k, "n": n, "int8_ms": int8, "fp16_ms": fp16, "speedup": fp16 / int8})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).parent / "results_dequant_gemv.json")
    args = parser.parse_args(argv)

    if not HAVE_TRITON or not torch.cuda.is_available():
        print("needs Triton and a CUDA device", file=sys.stderr)
        return 1

    results = run(DEFAULT_SHAPES, DTYPES[args.dtype])
    device = torch.cuda.get_device_name()
    args.out.write_text(json.dumps({"device": device, "dtype": args.dtype, "m": 1,
                                    "results": results}, indent=2) + "\n")

    print(f"{device}, {args.dtype}, M=1 (decode)\n")
    print(f"{'K':>7} {'N':>7} {'int8 ms':>10} {'fp16 ms':>10} {'speedup':>8}")
    for r in results:
        print(f"{r['k']:>7} {r['n']:>7} {r['int8_ms']:>10.4f} {r['fp16_ms']:>10.4f} "
              f"{r['speedup']:>7.2f}x")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
