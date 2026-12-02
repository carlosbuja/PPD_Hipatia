---
name: hipatia-contract-guard
description: >-
  Enforces repository boundaries, dynamic sizing rules, contract preservation, and
  documented algorithmic flexibility for the Hipatia challenge. Use before designing
  interfaces, editing production or student code, or auditing changes.
---

# Hipatia Contract Guard

## Sacred Rules & Repository Boundaries

1. **Untouchable Paths (Zero edits allowed):**
   - `modules/**`
   - `practice/infrastructure/**`
   - `practice/run_practice.py`
   - `data/**`
   - Never read from `data/references/` or `expected/` inside student code (`practice/student/`, `cpp/`) to compute, shortcut, or spoof outputs.

2. **Allowed Paths:**
   - `practice/student/` (`execution.py`, `geometry_model.py`, `radiation_model.py`, `thermal_model.py`, `__init__.py`).
   - New implementation, benchmarking, documentation, and agent automation folders (`cpp/`, `benchmarks/`, `docs/memoria/`, `.agents/`).

3. **Zero Hardcoded Sizes:**
   - Strictly forbidden to hardcode problem dimensions in C/C++ or Python wrappers:
     - `1416`, `2832`, `5664`, `11328` (urban cells $N$)
     - `2282`, `4652`, `9362`, `21242` (sky patches $P$)
     - `61`, `305`, `1220`, `3050` (thermal cells $N_{\text{th}}$)
     - `8760` or `8761` (must be parameterized dynamically from input dimensions, e.g. $T$).
   - All buffers must be dynamically allocated and indexed with `size_t` using contiguous 1D `row-major` offsets (`i * cols + j`).

4. **Contract & Parallelism Constraints:**
   - Preserve exact signatures and return types in `practice/infrastructure/contracts.py` (`ExecutionResults`, `GeometryOutput`, `RadiationOutput`, `ThermalOutput`).
   - Use exclusively **OpenMP** and **MPI** in C/C++ for CPU parallelism (plus CUDA/`#pragma omp target` for Block 4 GPU).

5. **Priority on 19/19 Checks + Documented Algorithmic Flexibility:**
   - Passing the official **19/19 checks** within tolerances across all scales (`base..xlarge`) is the supreme priority.
   - C++/HPC implementations do **not** have to mirror Python line by line; structural redesigns (loop fusion, single LU factorization, spatial culling) are encouraged for speed **provided that**:
     - The underlying physical problem and outputs remain mathematically valid within official tolerances.
     - Any **drastic algorithmic redesign** relative to the Python reference includes an explicit technical justification in `docs/memoria/B<1-4>_*.md` (explaining Python baseline, C++ redesign, numerical equivalence/tolerance impact, and speedup/complexity gain).

## Audit Verification Steps

1. Inspect `git status` and `git diff` to confirm zero modifications in `modules/`, `practice/infrastructure/`, `practice/run_practice.py`, or `data/`.
2. Grep `cpp/` and `practice/student/` for forbidden hardcoded literals or references to `data/references` / `expected`.
3. Confirm any drastic algorithmic change has a matching justification section in `docs/memoria/`.
