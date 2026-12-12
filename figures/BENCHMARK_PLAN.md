# 1.1 re-benchmark plan

Written for whoever runs the 1.1 benchmarks, including Claude Code agents
on cluster nodes. Read this file top to bottom before starting. The goal
is to re-measure post-1.0.1 pydreg (PR #42: VRAM/host-RSS reduction,
zero-copy safetensors, `pmv_laplace` exact/unbiased speedups, threaded
pure-Python BGZF+Tabix/bigWig output, and slimmed dependencies) for
(a) the README's Performance section and (b) the updated bioRxiv
technical note.

The previous 1.0 results are archived under `figures/benchmark_results/1.0/`.

## What to run, where

| # | hardware | script | libraries | modes | status |
|---|---|---|---|---|---|
| A | NVIDIA Titan Xp node (the one the published dREG baselines ran on) | `timing_scripts_cuda.sh` | all 12 | fp32 only (compute capability 6.1 has no TF32) | **done** 2026-12-10, see below (**Headline figures.**) |
| B | NVIDIA A100 | `timing_scripts_cuda.sh` | Jurkat_ChROseq_1 | fp32 + tf32 | **done** 2026-12-10, see below |
| C | NVIDIA L40S | `timing_scripts_cuda.sh` | Jurkat_ChROseq_1 | fp32 + tf32 | **done** 2026-12-10, see below |
| D | Apple M5 | `timing_scripts_apple.sh` | Jurkat_ChROseq_1 | mlx + mlx-tf32 | **done** 2026-12-11, see below |
| E | NVIDIA RTX 5080 (desktop) | `timing_scripts_cuda.sh` | Jurkat_ChROseq_1 | fp32 + tf32 | **done** 2026-12-10, see below |

Run A is the only one that has to cover all 12 libraries, because it is the
only one with a like-for-like dREG baseline. B-E feed the cross-hardware table
(walltime, peak RSS, Jaccard vs dREG, TF32 trade-off).

**Don't re-run dREG** unless the Titan Xp node's hardware or software has
changed since the published dREG runs. The baselines are in the HF dataset
(`adamyhe/pydreg-supporting-data`, `dreg/`). If they have to be re-run, use
`timing_scripts_dreg_apptainer.sh`, which took about 19 hours for all 12 last time.

## Code version

Benchmark the current `main`, at or after `019ef1c` (PR #42 merged). Later
`src/` commits on `main` are fine if their `docs/PERF_LOG.md` entry says output is
unchanged and they don't change performance on the backend and threading
layer you run. As of 2026-12-10 the only one is `7521888`. It adds a lock
that is active only under numba's workqueue threading layer and is a no-op
under TBB or OpenMP. Run A (`src/` at `019ef1c`) and run E therefore stay
comparable with runs on later `main`. List the `src/` commits since `019ef1c`
with `git log --oneline 019ef1c..HEAD -- src/`, and put that list in your
report. If any commit there isn't covered above, ask the maintainer before
running.

Record numba's threading layer in your report:

```bash
uv run python -c 'import numba, numpy as np
@numba.njit(parallel=True)
def f(a):
    s = 0.0
    for i in numba.prange(a.size):
        s += a[i]
    return s
f(np.ones(10)); print(numba.threading_layer())'
```

On `workqueue`, `7521888` serializes some concurrent kernels, so timings
may not be comparable. Flag it.

Don't modify anything under `src/` on a benchmark checkout. `env.txt` records
the commit and flags uncommitted `src/` changes, and a run made with them is
not usable.

## Setup on a node

```bash
git clone https://github.com/adamyhe/pydreg && cd pydreg
git checkout main
uv sync --extra gpu          # CUDA nodes; on the Mac: uv sync --extra mlx
DATA_DIR=/path/to/fast/storage bash figures/timing_scripts_download.sh   # skip if the 12 bigWigs are already there
```

`timing_scripts_download.sh` needs `wget`, `bigWigMerge` and
`bedGraphToBigWig` (for the merged Jurkat_ChROseq). Put `DATA_DIR` on fast
local storage if the node has it. The perf log found cold or networked
reads up to 5x slower for feature extraction, and slow enough I/O can
leave the GPU waiting on input.

## Running (CUDA, runs A-C)

```bash
# A: Titan Xp, all 12 libraries, fp32
DATA_DIR=... bash figures/timing_scripts_cuda.sh
# B/C: A100 or L40S, one library, both precisions
DATA_DIR=... MODES="fp32 tf32" LIBS=Jurkat_ChROseq_1 bash figures/timing_scripts_cuda.sh
```

Defaults are `--cores 16 --seed 0`, matching the published runs. Keep
them. Don't pass any `--pmv-laplace-*`, chunk-size or other tuning flags.

**The idle check.** Before every run the script waits until the GPU is
idle (max utilization over 5 samples at most `IDLE_UTIL`=5%, memory in use
at most `IDLE_MEM_MIB`=2048) and the node's 1-minute load average is at
most `MAX_LOAD`=2. It gives up after `WAIT_IDLE`=3600 s rather than
record a contaminated run. On a cluster:

- **Request the node exclusively if you can** (`#SBATCH --exclusive`).
  The load average covers the whole node, so other users' jobs on a shared
  node would keep the check from passing. If you can't get exclusivity,
  set `MAX_LOAD=off`. The GPU checks still apply to your allocated GPU.
  Then note "shared node" in your report, since CPU-side stages
  (extraction, peak calling) can be slowed by neighbours.
- The script uses the GPU SLURM allocated (the first entry of
  `CUDA_VISIBLE_DEVICES`) unless `GPU_ID` is set. Don't set `GPU_ID` under
  SLURM.
- A desktop card that drives a display idles at a few % utilization and
  ~1-2.5 GB of memory. The RTX 5080 needed `IDLE_UTIL=15 IDLE_MEM_MIB=3072`.
  Raise the thresholds only as far as the measured idle baseline, never to
  get past a real job.

**Sizing a SLURM job.** Published 1.0 pydreg times on the Titan Xp ranged from
11.5 min (`K562_groseq`) to 40.8 min (`G1`), ~3.6 h for all 12, with a peak
RSS of 9.8 GiB (`G1`) and 5.3-7.7 GiB on the remaining 11 libraries. 1.1 should
be ~15-20% faster on Titan Xp and ~2-2.5 GiB lower in peak RSS (~3.3-7.5 GiB).
Request 16 CPUs, 1 GPU, 32 GB of memory, and about 5 h for run A or 1 h for
B/C. If a job times out, resubmit the same command: completed libraries are
skipped (`.done` markers), and the one that was interrupted reruns from
scratch.

```bash
#!/bin/bash
#SBATCH --job-name=pydreg-bench-1.1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --exclusive          # drop it, and set MAX_LOAD=off, if the partition doesn't allow it
cd /path/to/pydreg
DATA_DIR=/path/to/data bash figures/timing_scripts_cuda.sh
```

(Add the `--partition`/constraint your cluster uses to land on the right
GPU model, and check `env.txt` afterwards to confirm you got it.)

## Running (Apple, run D)

```bash
BACKENDS="mlx mlx-tf32" LIBS=Jurkat_ChROseq_1 bash figures/timing_scripts_apple.sh
uv run python3 figures/compare_apple_backends.py --libs Jurkat_ChROseq_1
```

Run it under `caffeinate -ims`. An earlier run without it slept and
inflated every stage ~1.9x (`docs/PERF_LOG.md`, 2026-11-21).

## Checking the results

```bash
cd figures && uv run python3 compare_cuda_runs.py    # needs bedtools on PATH
```

The published reference in `adamyhe/pydreg-supporting-data` is run A (pydreg
1.0.1, `src/` at `019ef1c`, Titan Xp, 2026-12-10), which replaced the
2026-11-23 1.0.0 run via dataset PR #2. Runs A-C and E were checked before
PR #2 merged (against 1.0.0); run D was checked after (against 1.1 run A).
Run A matches 1.0.0 to within `2.8e-5`, so either reference gives the
same verdict. **All three fp32 checks (`scores`, `positions`, `peaks`)
should pass**:

- Jaccard vs dREG within 0.001 of the published run (expect essentially
  identical, e.g. `0.999793` on `Jurkat_ChROseq_1`).
- Max score diff vs the published run under `1e-3` (expect `< 1e-4`.
  Different GPU architectures accumulate cuBLAS SGEMM in different orders,
  so scores shift by up to a few `1e-5`. For example, RTX 5080 (Blackwell,
  CC 12.0) differed from 1.0.0 by at most `3.97e-5`).
- `only-frac` under `1e-4` (measured `1.53e-5` on RTX 5080). Any failure on
  fp32 is unexpected: stop and investigate.

For tf32, there is no pass/fail. Expect Jaccard vs dREG around 0.996 and
1.2-1.5x faster end to end.

## What to hand back

1. Leave the full outputs in `OUT_DIR` (default `figures/output/`, which
   git ignores). The bigWigs and BED files go to the HF dataset, and the
   maintainer uploads them. **Don't upload to Hugging Face, push to
   `main`, tag or publish anything.**
2. Copy only the small text artifacts into the repo, mirroring run E:
   `figures/benchmark_results/1.1/<gpu-label>/<mode>/{env.txt,<lib>.time.log,<lib>.log}`
   plus `<gpu-label>/summary.csv` from `compare_cuda_runs.py --gpus <gpu-label>`.
   Commit them on a branch named `bench-1.1-<gpu-label>`, push that
   branch, and stop there.
3. Report: GPU and node (from `env.txt`), whether the node was exclusive,
   the `src/` commits since `019ef1c` and numba's threading layer (see
   "Code version"), the per-library table and the medians `compare_cuda_runs.py` prints,
   any check failures with their numbers, and anything unusual in the
   logs (idle-check waits, retries, warnings beyond the known numba TBB
   one).

## After all runs are in (maintainer)

- **Done (2026-12-11):** Run A's outputs were uploaded to the HF dataset's
  `pydreg/` folder (dataset PR #2), and `plot_walltime.py`, `plot_memory.py`
  (bounds widened to `2-40 GiB` for 1.1's sub-4 GiB runs), and
  `plot_peak_agreement.py` were rerun (`plot_score_exactness.py` left as-is
  for now; 1.1 scores agree with 1.0.0 to within `2.8e-5` vs the plot's
  `0.0257` scale). (Any file in `figures/benchmark_data/` overrides HF, so
  clear out stale ones before regenerating locally.)
- **Done (2026-12-10, PR #44):** Re-ran `figures/gpu_profiling/profile_gpu_all.sh`
  on the Titan Xp node and redrew `figures/plots/gpu_*.svg`.
- **Done (2026-12-11):** Updated `README.md`, `docs/METHODS.md`,
  `docs/OPTIMIZATION.md`, `docs/PERF_LOG.md`, and `figures/hf_data_card.md`
  to 1.1 numbers. The external technical note still needs updating.
- **Done (2026-12-12):** Cut 1.1.0: version bump (`pyproject.toml`,
  `uv.lock`), `CHANGELOG.md`, `CITATION.cff`.

## Run A: Titan Xp (done 2026-12-10)

`cbsugpu01`, NVIDIA TITAN Xp (index 0, CC 6.1), driver 580.196.07, cupy
14.1.1, Xeon E5-2620 v4, `pydreg 1.0.1` (`src/` identical to `019ef1c`), all
12 libraries on local `/workdir`, `--cores 16 --seed 0`, default idle
thresholds. No other users' jobs were running. Artifacts are in
`figures/benchmark_results/1.1/nvidia-titan-xp/`.

All fp32 checks pass on all 12 libraries: max score diff vs published 1.0.0
`2.56e-5`-`2.82e-5`, positions in only one run `4.69e-6`-`2.25e-5`, Jaccard
vs dREG at or above the published 1.0.0 run on 10 of 12 libraries (within `1.5e-5`
below on G1 and Jurkat_PROseq).

| | median | range |
|---|---|---|
| Jaccard vs dREG | 0.999727 | 0.998408-0.999938 |
| wall time | 715.7 s | 577.2 s (`K562_groseq`)-2071.1 s (`G1`) |
| speedup vs dREG | 6.14x | 5.77-6.44x |
| peak RSS | 3.74 GiB | 3.41-6.00 GiB |
| peak RSS reduction vs dREG | 9.64x | 6.32-10.62x |

Versus 1.0 on the same card, the full sweep took ~3.1 h instead of ~3.6 h
(`G1` and `K562_groseq` both ~15% faster), and peak RSS dropped ~2-4 GiB (`G1` 9.8 -> 6.0 GiB).
`env.txt` reports "1 threads" because `nproc` honors `OMP_NUM_THREADS=1` from
the login environment. The 1.0 run reports the same value, and numba still
ran 16 threads.

The `figures/gpu_profiling/` pydreg captures were refreshed on the same card
(dREG captures reused from 1.0; Rgtsvm side unchanged), and
`figures/plots/gpu_*.svg` were redrawn. pydreg is 95-96% GPU-busy during
scoring on all 12 libraries. dREG's total GPU time is a median 6.88x pydreg's
(5.57x busy-only); per operation, pydreg does 12x dREG's work per kernel launch
and 941x per H2D memcpy. Profile from local disk: captures run from the Lustre
repo `.venv` sometimes took 2-13 min to start and showed an 8-23 s idle lead-in
before the first kernel. G3 and G6 were re-captured from a `/workdir` clone
with local HF/numba/CuPy caches (3 s startup, no lead-in).

## Runs B and C: A100 and L40S on Sherlock (done 2026-12-10)

Sherlock (A100: `sh03-16n09`, AMD EPYC 7763; L40S: `sh04-03n09`, Xeon Gold
6426Y), driver 550.163.01, cupy 14.1.1, `pydreg 1.0.1 @ 7521888`,
`Jurkat_ChROseq_1`, `--cores 16 --seed 0`. Both were shared nodes run with
`MAX_LOAD=off`, so the CPU stages may be slightly slowed by neighbouring jobs.
These runs predate the threading-layer reporting rule, so neither recorded
numba's threading layer. Nothing in the timings suggests `workqueue`: the
stages it would serialize got faster than in 1.0. Artifacts are in
`figures/benchmark_results/1.1/{nvidia-a100-sxm4-80gb,nvidia-l40s}/`.

| | A100 fp32 | A100 tf32 | L40S fp32 | L40S tf32 |
|---|---|---|---|---|
| wall time | 353.3 s | 191.0 s (1.85x) | 244.9 s | 177.2 s (1.38x) |
| scoring informative positions | 137.4 s | 42.9 s (3.2x) | 90.9 s | 54.2 s (1.7x) |
| peak calling | 90.6 s | 88.9 s | 63.7 s | 61.5 s |
| peak RSS | 3.76 GiB | 3.68 GiB | 3.73 GiB | 3.66 GiB |
| Jaccard vs dREG | 0.999793 | 0.996177 | 0.999793 | 0.996177 |
| max score diff vs published 1.0.0 | 2.75e-5 (passes) | 2.30e-3 | 2.75e-5 (passes) | 2.30e-3 |
| positions in only one run | 1.69e-5 (passes) | 1.14e-3 | 1.69e-5 (passes) | 1.14e-3 |

All fp32 checks pass. The fp32 score differences match run A's Titan Xp exactly
(Pascal, Ampere and Ada agree bit for bit, as in 1.0; only Blackwell differs).
Compared with 1.0 on the same cards, fp32 wall time is 20% lower on A100
(442.6 -> 353.3 s) and 23% lower on L40S (318.5 -> 244.9 s). Nearly all of the
gain is peak calling (about 36% faster); scoring is unchanged. Peak RSS drops
from about 6.0 to 3.7-3.8 GiB.

## Run D: Apple M5 (done 2026-12-11)

`Mac17,4` (local, AC power), Apple M5 (10-core CPU, 16 GiB unified memory),
macOS 27.2.1, `mlx 0.32.0`, `pydreg 1.0.1 @ 026c5fc` (`src/` commits since
`019ef1c`: `7521888`), `Jurkat_ChROseq_1`, `--cores 10 --seed 0`, under
`caffeinate -ims` with a 5-minute cooldown between `mlx` and `mlx-tf32`.
`numba.threading_layer()` is **`workqueue`** (flagged per "Code version";
under MLX scoring, `7521888`'s lock only affects `infp._scan_chrom`, which
still sped up from 3.15 s to 1.32 s vs 1.0). Artifacts are in
`figures/benchmark_results/1.1/apple-m5/`.

| | mlx (fp32) | mlx-tf32 |
|---|---|---|
| wall time | 1619.24 s (27.0 min) | 1046.63 s (17.4 min, 1.55x) |
| scoring informative positions | 877.00 s | 546.67 s (1.60x) |
| densify + merge (incl. gap-fill/densified scoring) | 643.49 s | 401.38 s |
| peak calling | 89.21 s | 90.26 s |
| writing outputs | 4.68 s | 4.70 s |
| peak RSS | 3.63 GiB | 3.65 GiB |
| Jaccard vs dREG | 0.999598 | 0.994760 |
| max score diff vs published 1.1 run A | 2.50e-4 (passes) | 3.65e-3 |
| positions in only one run | 7.00e-5 (passes) | 1.52e-3 |

All fp32 checks pass against the published 1.1 run A Titan Xp run (Jaccard vs
published pydreg `0.999735` for `mlx`, `0.994706` for `mlx-tf32`). Compared
with 1.0 on the same Mac, peak calling dropped 30-33% (128.2 -> 89.2 s on
`mlx`, 135.0 -> 90.3 s on `mlx-tf32`), output writing dropped 2.75x (12.8 ->
4.7 s), scanning dropped 2.4-2.8x (3.15 -> 1.32 s on `mlx`, 3.05 -> 1.08 s on
`mlx-tf32`), and peak RSS dropped from 4.93 / 6.00 GiB to 3.63 / 3.65 GiB.
Total GPU scoring (`scorer.predict`) ran 2.6-3.0% slower on this daytime run
than in the 1:05 AM 1.0 run, leaving `mlx` wall time slightly faster (1634.0
-> 1619.2 s) and `mlx-tf32` 42 s faster (1088.6 -> 1046.6 s).

## Run E: RTX 5080 (done 2026-12-10)

Ryzen 7 9800X3D (16 threads), WSL2, driver 621.47, cupy 14.1.1,
`pydreg 1.0.1 @ 019ef1c`, `Jurkat_ChROseq_1` on local NVMe, `--cores 16 --seed 0`,
`IDLE_UTIL=15 IDLE_MEM_MIB=3072`. Artifacts are in
`figures/benchmark_results/1.1/nvidia-geforce-rtx-5080/`.

| | fp32 | tf32 |
|---|---|---|
| wall time | 244.45 s (4.07 min) | 190.50 s (3.18 min, 1.28x) |
| scoring informative positions | 96.34 s | 66.11 s (1.46x) |
| densify + merge (incl. gap-fill/densified scoring) | 69.36 s | 55.52 s |
| peak calling | 73.11 s | 63.71 s |
| writing outputs | 3.40 s | 3.56 s |
| peak RSS | 4.01 GiB | 3.85 GiB |
| Jaccard vs dREG | 0.999793 | 0.996170 |
| max score diff vs published 1.0.0 Titan Xp | 3.97e-5 (passes) | 2.29e-3 |
| positions in only one run | 1.53e-5 (passes) | 1.15e-3 |

All fp32 equivalence checks pass against the published 1.0.0 Titan Xp run,
matching dREG at the identical `0.999793` Jaccard (and `0.999874` vs published
1.0.0 pydreg). The ~`4e-6` median / `3.97e-5` max fp32 score difference vs
1.0.0 Pascal/Ampere/Ada GPUs comes from Blackwell (SM 120) cuBLAS SGEMM
accumulation order (the same ~`2e-5` distance from the float64 NumPy reference
as RTX 3080), slightly improved by PR #42's float64-derived `sq_sv`.

---

*For archived 1.0 per-node notes (RTX 3080, Apple M5, A100, L40S), see git
history or `figures/benchmark_results/1.0/`.*
