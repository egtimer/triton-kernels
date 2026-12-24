# triton-kernels

Fused GPU kernels for the hot paths of transformer inference, written in
[Triton](https://github.com/triton-lang/triton). Each kernel ships with a plain
PyTorch reference it is tested against and a benchmark against eager PyTorch, so
every claim here is something you can reproduce on your own card.

## Kernels

| Kernel | What it fuses | Reference |
| --- | --- | --- |
| `rmsnorm` | square, row-mean, rsqrt and the weight scale into one pass over each row | `rmsnorm_reference` |
| `softmax` | row max, subtract, exp, sum and divide into one pass over each row | `softmax_reference` |
| `dequant_matmul` | weight-only int8 dequant folded into a tiled matmul (W8A16) | `dequant_matmul_reference` |

## Why RMSNorm first

RMSNorm runs once per token in every block of a modern LLM. The eager version
materialises several intermediate tensors and reads the row more than once; the
fused kernel reads each row into SRAM once, does the reduction and the scale
there, and writes the result back, so it is bound by memory bandwidth rather than
by launch and traffic overhead. The reduction is done in float32 and the result
is cast back to the input dtype, which is what keeps fp16/bf16 outputs within
tolerance of the reference.

## Results

Measured on a Tesla T4 (fp16, 8192 rows, mean of 100 iterations after warmup).
Numbers are from one card; rerun on yours.

### RMSNorm

`python bench/bench_rmsnorm.py --dtype fp16`, vs the eager PyTorch reference.

| n_cols | fused ms | eager ms | speedup |
| ---: | ---: | ---: | ---: |
| 768 | 0.1039 | 1.1041 | 10.62x |
| 1024 | 0.1397 | 1.4464 | 10.35x |
| 2048 | 0.2845 | 2.8550 | 10.04x |
| 4096 | 0.5800 | 5.6817 | 9.80x |
| 8192 | 1.1420 | 11.3009 | 9.90x |

The eager reference materialises several intermediate tensors and reads each row
more than once; fusing the reduction and the scale into one bandwidth-bound pass
is where the ~10x comes from.

### Softmax

`python bench/bench_softmax.py --dtype fp16`, vs `torch.softmax` (the optimised
library call) and a naive multi-pass softmax.

| n_cols | fused ms | torch ms | naive ms | vs torch | vs naive |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 0.1076 | 0.1427 | 0.6925 | 1.33x | 6.43x |
| 1024 | 0.1371 | 0.1745 | 0.7342 | 1.27x | 5.36x |
| 2048 | 0.2747 | 0.3296 | 1.2767 | 1.20x | 4.65x |
| 4096 | 0.5779 | 0.9359 | 2.4814 | 1.62x | 4.29x |
| 8192 | 1.1403 | 1.6913 | 5.1271 | 1.48x | 4.50x |

The fused kernel beats even `torch.softmax` (1.2-1.6x) by doing the whole row in
one pass, and is ~4-6x over a naive multi-pass softmax.

### Weight-only int8 matmul

The weight is stored int8, which halves its memory (a 4096x4096 weight is 16 MiB
int8 vs 32 MiB fp16) and, more importantly, halves the bytes read to use it.

**Decode (M=1), `python bench/bench_dequant_gemv.py`.** Generating one token at a
time, the matmul reads the whole weight once and is bound by those bytes, so the
int8 GEMV beats fp16 `torch.matmul` on Llama-sized linears:

| K | N | int8 ms | fp16 ms | speedup |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 4096 | 0.0886 | 0.1456 | 1.64x |
| 4096 | 11008 | 0.1829 | 0.4856 | 2.65x |
| 11008 | 4096 | 0.1914 | 0.5550 | 2.90x |
| 4096 | 12288 | 0.2056 | 0.5096 | 2.48x |

Decode is the latency-critical path when serving an LLM, and it is where
weight-only quantization pays off: 1.6-2.9x here, from reading half the weight
bytes.

**Prefill (large M), `python bench/bench_dequant_matmul.py`.** At large batch the
matmul is bound by compute, not weight bytes, and the tiled kernel does not beat
cuBLAS fp16 on a T4 (the int8 weights are upcast to fp16 before `tl.dot`, so there
is no int8 tensor-core path). The memory saving still holds; matching cuBLAS on
throughput would need an int8-MMA accumulation path, which the T4 does not reward
the way newer cards do. The honest split: this wins decode and saves memory; it
does not win prefill.

## Install

```bash
pip install -e .            # reference + tests (CPU is fine)
pip install -e ".[gpu]"     # adds Triton, for the kernel and the benchmark
```

The reference path and its tests run anywhere. The kernel needs a CUDA device.

## Use

```python
import torch
from triton_kernels import rmsnorm

x = torch.randn(4, 2048, device="cuda", dtype=torch.float16)
w = torch.randn(2048, device="cuda", dtype=torch.float16)
y = rmsnorm(x, w)          # fused kernel on CUDA, reference on CPU
```

## Tests

```bash
pytest
```

The reference tests run on CPU. The kernel tests compare the Triton output to the
reference across shapes and dtypes and skip themselves when no CUDA device is
present.

## Benchmark

```bash
python bench/bench_rmsnorm.py --dtype fp16 --rows 8192
```

Times the fused kernel against eager PyTorch across feature widths, checks they
agree first, and writes `bench/results_rmsnorm.json`. Run it on the card you care
about; numbers from one GPU do not transfer to another.

## License

MIT.
