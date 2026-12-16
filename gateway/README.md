# pydreg ACCESS Gateway

Apptainer container and SLURM submission script for running pydreg on
Bridges-2 (PSC), intended as a drop-in replacement for the dREG gateway
backend.

## Setup

Build the container once on the cluster:

```bash
apptainer build pydreg.sif pydreg.def
```

This bakes in Python 3.12, `libgomp1` (for Numba OpenMP parallelism), CuPy
and the minimal CUDA 12 libraries bundled by `pydreg[gpu]` (`cublas`,
`cudart`, `nvrtc`), pydreg itself, and the pretrained model weights cached
under `/opt/pydreg/hf_cache` — fully isolated from whatever modules or
libraries the cluster has loaded, with no compute-node internet access
needed at runtime.

## Running a job

```bash
sbatch submit_pydreg.sh /path/to/plus.bw /path/to/minus.bw /path/to/output_prefix
```

Any additional arguments after the output prefix are forwarded to `pydreg`
(for example, `--seed 0` or `--tf32`).

## SLURM configuration

The script defaults to a single V100-16GB on the `GPU-shared` partition
with 16 CPU cores. Edit the `#SBATCH` directives to change resources:

| Directive | Default | Notes |
|---|---|---|
| `-p` | `GPU-shared` | Shared GPU partition (1 GPU). Use `GPU` for a full 8-GPU node. |
| `--gpus` | `v100-16:1` | Any non-H100 GPU costs the same SU rate: `v100-16:1`, `v100-32:1`, `l40s-48:1`. H100 (`h100-80:1`) is 2x. `l40s-48:1` is ~2.8x faster than a Titan Xp in pydreg 1.1 (4.1 min on Jurkat ChRO-seq, 3.0 min with `--tf32`). |
| `-A` | `YOUR_ACCESS_ALLOCATION` | Your ACCESS allocation ID. |
| `--cpus-per-task` | `16` | pydreg's `--cores` is set to match. More cores = faster peak calling. |
| `--mem` | `16G` | Peak RSS is 3.4–6.0 GiB across all 12 benchmarked libraries in pydreg 1.1; 16G leaves generous headroom. |
| `-t` | `02:00:00` | Conservative; across all 12 benchmarked libraries in pydreg 1.1, walltime is 9.6–34.5 min on a Titan Xp with 16 cores (and ~2.8x faster on an L40S). |

## Cost

In pydreg 1.1, a typical job takes ~15 min (0.25 GPU-hr) on older/midrange
GPUs (Titan Xp 12-library median 11.9 min, mean 15.6 min; ~5 min on an L40S
at the same SU rate). ACCESS Credit cost per ~15 min job varies by cluster:

| Cluster | Credits / GPU-hr | Credits per pydreg job (~15 min) |
|---|---|---|
| Bridges-2 (PSC) | 53.846 | ~13.5 |
| Expanse (SDSC) | 53.846 | ~13.5 |
| Delta (NCSA) | 66 | ~16.5 |
| DeltaAI (NCSA) | 132 | ~33 |

Allocation capacity on Bridges-2 at ~13.5 credits/run:

| Allocation tier | Credits | Approx. pydreg runs | Review |
|---|---|---|---|
| Explore | 400,000 | ~29,700 | Automated |
| Discover | 1,500,000 | ~111,000 | Staff reviewed |
| Accelerate | 3,000,000 | ~223,000 | Panel reviewed |

## Airavata integration

The existing dREG gateway calls `apptainer exec --nv ... dreg run_dREG` with
bind-mounted input/output directories. The pydreg equivalent:

```bash
# dREG (old):
apptainer exec --nv --bind "$DATA:/data,$OUT:/out" dreg.sif \
    dreg run_dREG /data/plus.bw /data/minus.bw /out/prefix /data/model.rdata 16 0

# pydreg (new):
apptainer exec --nv --bind "$DATA,$OUT" pydreg.sif \
    pydreg "$DATA/plus.bw" "$DATA/minus.bw" "$OUT/prefix" --cores 16 --verbose
```

No model file argument — pretrained weights are baked into the container
(downloaded from Hugging Face into `/opt/pydreg/hf_cache` at build time and
read offline at runtime via `HF_HOME`).

## Upgrading pydreg

Rebuild the container:

```bash
apptainer build pydreg.sif pydreg.def
```

To pin a specific version, edit `pydreg.def` to
`pip install --no-cache-dir "pydreg[gpu]==1.1.0"`.
