---
name: hpc-parallelizer
description: >-
  Designs and tunes OpenMP CPU scheduling, MPI + OpenMP hybrid orchestration without
  oversubscription, and CUDA/OpenMP GPU offloading on NVIDIA RTX 3050. Use during
  Blocks 2, 3, and 4 parallelization work.
---

# HPC Parallelizer (OpenMP, MPI, GPU)

## Target Cluster Architecture
- **Lab Evaluation Cluster (4 identical networked WSL2 PCs):** Each node runs Debian/Ubuntu under WSL2 on a hybrid **`Intel(R) Core(TM) i5-14400F`** (6 P-cores with HT / 12 threads + 4 E-cores without HT / 4 threads = **10 physical cores / 16 logical threads per node**, virtualized as `8x2` by Hyper-V in WSL2; `detect_physical_cores()` reconstructs the exact `10` physical cores; **40 physical cores / 64 logical threads total**) + `15.54 GiB` RAM + **1x NVIDIA RTX 3050 8 GB** (~9 TFLOPS FP32, throttled **1:64 in FP64**).
- **Home Dev Workstation (`PC-Casa` WSL2):** AMD Ryzen 5 3600 (6 physical cores / 12 logical threads, `7.72 GiB` RAM) + NVIDIA RTX 2060.

## Block-by-Block Rules

### Block 2: OpenMP on Shared-Memory CPU
- **Hipatia View (`ray_tracing`):** Severe load imbalance across cells (`shared_wall_cells` skip immediately, angular windows differ) and heterogeneous P+E core speeds. Benchmark `schedule(static)` vs `schedule(dynamic, chunk)` vs `schedule(guided)` and document optimal chunk size.
- **Hipatia Rad:** Parallelize `beam_irradiance`, Perez sky matrix assembly (`diffuse_irradiance`), and multi-RHS triangular solves / BLAS calls (`reflected_irradiance`) with thread-safe BLAS control (`OPENBLAS_NUM_THREADS=1` inside parallel regions to avoid oversubscription).
- **Hipatia Thermal:** **NEVER parallelize the outer time loop** (`0..8760`) due to the 100-hour loop-carried dependency. Parallelize only the spatial `N_th` axis with a conditional threshold `if(n_th >= threshold)` to avoid paying ~15,000 OpenMP barriers/year on `base` ($N_{\text{th}} = 61$). Empirically locate the crossover point across `base..xlarge`.

### Block 3: MPI + OpenMP Hybrid Orchestration
- Overlap Branch 1 (`run_geometry_model` $\rightarrow$ `run_radiation_model`) concurrently with Branch 2 (`run_thermal_model`), and/or distribute cells across the 4 MPI nodes.
- Enforce **zero oversubscription**: $\text{ranks\_per\_node} \times \text{OMP\_NUM\_THREADS} \le 16$ per Lab WSL2 node ($\le 12$ on PC-Casa), noting that `hwloc`/OpenMPI under WSL2 sees Hyper-V's virtualized `8x2` topology.
- Separately instrument `T_COM` (MPI serialization + transfers) and `T_PROC` (compute).

### Block 4: GPU Acceleration (RTX 3050)
- Target FP32-friendly, massively parallel kernels in `View`/`Rad` (`ray_tracing`, Perez sky evaluation, matrix multiplications), verifying `19/19` tolerances (`atol = 1e-4`).
- Explain and measure why `Thermal` is unfavorable on RTX 3050 (8,761 sequential sync steps + strict FP64 requirement hitting the 1:64 FP64 hardware limit).
- Always call `cudaDeviceSynchronize()` before stopping timers and report `T_PCIe` (`H2D` + `D2H`) separately from `T_Kernel`.
