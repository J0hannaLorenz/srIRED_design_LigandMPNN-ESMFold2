# The GPU side: ESMFold2 on your own card

## What is needed, and why

| | needed | why |
|---|---|---|
| chip | NVIDIA with CUDA | the fast fused kernels and fp8 are CUDA-only |
| VRAM | 20 GB, comfortable from 24 GB | 7 GB (fp8) to 13 GB (bf16) for the weights alone, plus activations |
| disk | 40 GB | the ESMFold2 weights are 26.1 GB |
| OS | Linux | `triton`, a dependency of the `esm` package, exists only for linux-x86_64 |
| Python | 3.12 or newer | required by the `esm` package |

ESMFold2 has **6.53 billion parameters** (26.1 GB of weights in fp32). In
video memory they take about **7 GB in fp8** or **13 GB in bf16**.

**fp8 is the default here**, and deliberately so: it runs on **any** CUDA
card and halves the memory the weights need. Only the *speed* advantage
needs compute capability 8.9 (Ada/Hopper); on older cards the weights stay
fp8-small and the arithmetic is promoted.

## Does it have to be CUDA?

Strictly speaking, no — and it is worth being precise about this, because it
is easy to state wrongly. Looking at the source of `esm` 3.5.0: the fast
`triton` kernels are imported inside a `try`/`except` guarded by
`if not torch.cuda.is_available(): raise ImportError`. Without them the
package sets `TRITON_KERNELS_AVAILABLE = False` and every call site checks
`tensor.is_cuda` as well, falling back to an ordinary PyTorch path.
`from_pretrained` even defaults to `device="cpu"`.

So the obstacle is not the code. It is **memory and time**:

- on the CPU the weights need 13 GB (bf16) to 26 GB (fp32) plus activations
- fp8, which would halve that, is unavailable without CUDA because the
  quantisation is itself a triton kernel
- without the fused kernels one structure takes orders of magnitude longer
  than the one to two seconds a card needs

This script therefore requires CUDA and stops without it. If you want to try
the CPU anyway: `--device cpu --esmc-precision bf16` on
`scripts/esmfold2_gpu.py`. That path is untested.

## Three ways to get a card

### 1. An institute cluster — the obvious one

Ask whether your group has access to a GPU node. Then:

```
scp -r 5ocm_workflow <cluster>:~/
ssh <cluster>
cd 5ocm_workflow
bash setup.sh
bash run.sh --sequences 1000
```

Free, unlimited, and the sequences stay in-house.

### 2. Google Colab — quick to try

Works, but **not on the free tier**: the free T4 has 16 GB, which is too
tight. With Colab Pro and an A100 (40 GB) or L4 (24 GB) it runs. Downside:
the weights have to be downloaded again for every new session unless they
live on Google Drive.

### 3. Renting by the hour

RunPod, Lambda, vast.ai and similar rent GPU hours; an A100 costs roughly
one to two euro per hour. For 1000 designs folded once that is well under an
hour of work. Note that the sequences leave the building this way, which may
need clearing with your group first.

## Running times

Measured against the Biohub platform, where one fold took about one second
of pure compute per dimer. On an own A100 expect **one to two seconds per
structure**, plus **one to two minutes once** for loading the model.

| | own GPU |
|---|---|
| 1 000 structures | 30–40 minutes |
| 5 000 structures (1000 designs × 5 folds) | about 3 hours |
| 100 000 structures (1000 × 100) | about 2.5 days |

The gain over a hosted service is not speed per structure but that there is
no daily limit.

## Does LigandMPNN benefit from the GPU too?

Yes, but it is not the bottleneck. `run.py` picks up a GPU by itself
(`torch.device("cuda" if torch.cuda.is_available() else "cpu")`), so nothing
needs changing. LigandMPNN is a small model (about 100 MB of weights);
measured **1.88 s per sequence on a CPU**, so 1000 designs in 32 minutes.
On a GPU expect roughly five to ten times faster — that is an expectation
from experience, not a measurement, since there is no card here to measure
on.

## What is untested

Honestly: **the folding step itself.** There is no NVIDIA card on the
machine this package was built on, so `06g_esmfold2_gpu.sh` and `setup.sh`
could not be executed. What was checked:

- the syntax of every script
- **every class and argument name against the installed package** (esm
  3.5.0): `EsmFold2Model.from_pretrained(..., device=..., esmc_precision=...)`,
  `ESMFold2InputBuilder.fold(model, input, num_loops=..., num_sampling_steps=...,
  num_diffusion_samples=..., seed=...)`, `ProteinInput`, `LigandInput`,
  `PocketConditioning`, `StructurePredictionInput` with the fields
  `sequences` and `pocket`, and `result.complex.to_mmcif()`
- that steps 00 to 05 run through in this folder
- that the consensus step clusters correctly, using real structures: five
  copies of one structure gave 1 cluster at 100 %, five different structures
  gave 2 clusters with the largest at 80 %

If the first real run on a card trips over something, the error message will
say what.
