---
name: python-profiler-oracle
description: >-
  Profiles the official Python/NumPy reference baseline and captures deterministic
  micro-snapshots (.npz with allow_pickle=False) for C++ verification. Use during
  baseline measurement and before porting any model or function to C++.
---

# Python Profiler & Micro-Oracle

## Purpose
Establish accurate sequential Python baseline timings ($T_{\text{Python}}$) and generate lightweight, deterministic input/output snapshots from the official reference without ever modifying `modules/`, `data/`, or `practice/infrastructure/`.

## Procedure

1. **Profile Baseline Performance (`T_Python`):**
   - Run profiling harnesses from `benchmarks/` (using `cProfile`, `pyinstrument`, or `line_profiler`) across both `--sky-model isotropic` and `--sky-model anisotropic` (and available `--problem-size` levels).
   - Measure total `execute_models` wall time as well as per-model breakdown (`run_geometry_model`, `run_radiation_model`, `run_thermal_model`) and internal hotspot functions (`obstacles_precalculation`, `ray_tracing`, `weights_sky_patches`, `view_factors`, `beam_irradiance`, `diffuse_irradiance`, `reflected_irradiance`, `surface_balance`, `long_wave_radiation`).
   - Save raw CSV/text profiling evidence under `benchmarks/results/`.

2. **Capture Deterministic Micro-Snapshots:**
   - Use external instrumentation or monkeypatched wrapper scripts inside `benchmarks/` (never editing `modules/`) to capture exact function inputs and outputs.
   - Store snapshots in `.oracle_snapshots/<model>/<function>.npz` using `np.savez(..., allow_pickle=False)` with explicit shapes and `float64`/`int64` dtypes.
   - Verify snapshots are excluded from Git (`.oracle_snapshots/` is in `.gitignore`).

3. **Validation:**
   - Re-load generated `.npz` files with `np.load(..., allow_pickle=False)` to confirm integrity, expected shapes, and zero `NaN`/`Inf` values before handing off to C++ development.
