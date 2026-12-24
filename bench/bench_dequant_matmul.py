"""Benchmark the fused weight-only int8 matmul against fp16 torch.matmul.

For a fixed weight (K x N) and a range of batch sizes M, times the fused int8
kernel and `x @ w_fp16`, checks the int8 result is close to the fp16 one, and
reports the speedup. The int8 weight also uses half the memory of the fp16 one.
Needs CUDA. Writes bench/results_dequant_matmul.json.

The honest reading: weight-only int8 wins where the matmul is bound by reading
the weight (small M, i.e. decode-time), and cuBLAS fp16 wins where it is bound by
compute (large M, i.e. prefill). The memory saving holds at every M.

    python bench/bench_dequant_matmul.py --k 4096 --n 4096
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from triton_kernels.dequant_matmul import (
    HAVE_TRITON,
    dequant_matmul_reference,
    dequant_matmul_triton,
    quantize_weight_int8,
)

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
DEFAULT_M = [1, 8, 32, 128, 512, 4096]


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


def run(ms: list[int], k: int, n: int, dtype: torch.dtype) -> list[dict]:
    w = torch.randn(k, n, device="cuda", dtype=torch.float32)
    w_q, scale = quantize_weight_int8(w, scale_dtype=dtype)
    w_q, scale = w_q.cuda(), scale.cuda()
    w_fp = w.to(dtype)
    results = []
    for m in ms:
        x = torch.randn(m, k, device="cuda", dtype=dtype)
        fused_out = dequant_matmul_triton(x, w_q, scale)
        ref_out = dequant_matmul_reference(x, w_q, scale)
        if not torch.allclose(fused_out.float(), ref_out.float(), atol=1e-1, rtol=1e-2):
            raise SystemExit(f"kernel disagrees with reference at M={m}")
        fused = time_ms(dequant_matmul_triton, x, w_q, scale)
        fp16 = time_ms(torch.matmul, x, w_fp)
        results.append({"m": m, "fused_int8_ms": fused, "torch_fp16_ms": fp16,
                        "speedup": fp16 / fused})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m", type=int, nargs="+", default=DEFAULT_M)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).parent / "results_dequant_matmul.json")
    args = parser.parse_args(argv)

    if not HAVE_TRITON or not torch.cuda.is_available():
        print("needs Triton and a CUDA device", file=sys.stderr)
        return 1

    results = run(args.m, args.k, args.n, DTYPES[args.dtype])
    device = torch.cuda.get_device_name()
    weight_mib_fp16 = args.k * args.n * 2 / 2**20
    weight_mib_int8 = args.k * args.n * 1 / 2**20
    args.out.write_text(json.dumps(
        {"device": device, "dtype": args.dtype, "k": args.k, "n": args.n,
         "weight_mib_fp16": weight_mib_fp16, "weight_mib_int8": weight_mib_int8,
         "results": results}, indent=2) + "\n")

    print(f"{device}, {args.dtype}, weight {args.k}x{args.n} "
          f"({weight_mib_fp16:.0f} MiB fp16 -> {weight_mib_int8:.0f} MiB int8)\n")
    print(f"{'M':>6} {'int8 ms':>10} {'fp16 ms':>10} {'speedup':>8}")
    for r in results:
        print(f"{r['m']:>6} {r['fused_int8_ms']:>10.4f} {r['torch_fp16_ms']:>10.4f} "
              f"{r['speedup']:>7.2f}x")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
