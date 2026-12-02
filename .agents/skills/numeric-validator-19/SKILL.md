---
name: numeric-validator-19
description: >-
  Executes independent contract auditing, ASAN/UBSAN memory checks, micro-snapshot
  comparisons, and official 19/19 validator checks across isotropic and anisotropic
  sky models. Use to verify every C++, OpenMP, MPI, or GPU milestone.
---

# Numeric Validator (19/19 Checks & Memory Auditor)

## Strict 4-Stage Verification Protocol

The verifier must NEVER edit production code (`cpp/` or `practice/student/`). Run these stages in strict order:

### Stage 1: Contract & Static Audit
1. Check `git status` and `git diff` to verify `modules/`, `practice/infrastructure/`, `practice/run_practice.py`, and `data/` are completely untouched.
2. Inspect `cpp/` and `practice/student/` to confirm zero hardcoded problem sizes and zero reads of `data/references/` or `expected/`.
3. Verify that any drastic algorithmic change relative to Python includes a written technical justification note.

### Stage 2: Memory & Undefined Behavior Audit
1. Build and run C++ micro-tests (and/or Python bridge test) under `Sanitize` (`-fsanitize=address,undefined`) or `valgrind --leak-check=full`.
2. Require **0 memory leaks**, **0 out-of-bounds accesses**, and **0 undefined behavior reports**.

### Stage 3: Micro-Snapshot Validation
1. Compare C++ outputs against `.oracle_snapshots/<model>/<fn>.npz`.
2. Report `max_abs_err`, `max_rel_err`, the first diverging index `(i, j, t)` if any exceeds tolerance, and assert zero `NaN`/`Inf`.
3. Micro tolerances:
   - View / Rad: `atol = 1e-4`, `rtol = 1e-6`
   - Thermal: `atol = 1e-8`, `rtol = 1e-9`, exact convergence flags, iteration counts in `[1, 100]` within $\pm 1$.

### Stage 4: Official Macro Validation (19/19 Checks)
1. Activate `.venv` and execute:
   - `python -m practice.run_practice --sky-model isotropic --problem-size <size>`
   - `python -m practice.run_practice --sky-model anisotropic --problem-size <size>`
   covering `base` (and `medium`, `large`, `xlarge` as required by the milestone).
2. Require **19/19 checks OK** (`3 View + 6 Rad + 10 Thermal`), `RESULTADO GLOBAL: CORRECTO`, and zero `NaN`/`Inf` in `practice/outputs/report.json`.
   - Radiation tolerances: `atol = 1e-4 W/m²`, `rtol = 1e-6` (`+0.05 W/m²` on 1-decimal CSV; `atol = 0.05 MWh`, `rtol = 1e-6` on annual balance).
   - Thermal tolerances: `atol = 1e-8`, `rtol = 1e-9`, exact boolean convergence, integer iteration counts in `[1, 100]` (`±1`).
