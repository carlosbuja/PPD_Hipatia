---
name: cpp-flat-porting
description: >-
  Guides Block 1 sequential C++17 porting and optimization using contiguous 1D
  row-major buffers, size_t indexing, extern C ABI for ctypes, and CMake Release
  and Sanitize profiles. Use when translating View, Rad, or Thermal to C++.
---

# C++17 Flat 1D Porting & Optimization

## Technical Standards

1. **Contiguous 1D Memory & `size_t` Indexing:**
   - Represent all 2D/3D tensors as flat contiguous 1D arrays in `row-major` order (`idx = static_cast<size_t>(i) * cols + static_cast<size_t>(j)`).
   - Always use `size_t` for dimensions, offsets, and strides to prevent 32-bit integer overflow at `xlarge` scale ($N = 11\,328$, $P = 21\,242$).
   - Zero hardcoded sizes (`1416`, `2282`, `61`, `8760`, etc.). Receive dimensions dynamically through C structs or parameters.

2. **Clean `extern "C"` ABI & Memory Hygiene:**
   - Declare pure C headers in `cpp/include/` (`extern "C"`) compatible with Python `ctypes` and reusable across OpenMP, MPI, and CUDA layers.
   - Guarantee zero memory leaks (`free`/`delete[]` matched, or RAII internal buffers behind C API boundaries) and zero `NaN`/`Inf` outputs.

3. **Numerical Precision & Algorithmic Redesigns:**
   - **Hipatia Thermal:** Strictly `double` (FP64) across the entire timestep loop (`atol = 1e-8`, `rtol = 1e-9`) and avoid floating-point reassociations that alter iteration counts beyond $\pm 1$.
   - **Hipatia Rad (`reflected_irradiance`):** Factorize $(I - \text{diag}(\rho)\cdot\text{VF})$ via **a single LU decomposition `O(N^3)`** outside the hourly loop, then solve across all $T$ hourly columns (`O(N^2 \cdot T)`), replacing repeated solves inside the time loop.
   - **Hipatia View / Rad:** Evaluate FP64 vs FP32 carefully against `atol = 1e-4 W/m²`, `rtol = 1e-6`, and energy balance `atol = 0.05 MWh`. Use FP64 accumulators for energy balances.
   - **Documenting Drastic Changes:** Whenever C++ significantly restructures the Python reference algorithm, attach a technical note detailing *what* changed, *why* it preserves equivalence within 19/19 tolerances, and *what* speedup/complexity gain it achieves.

4. **CMake Build Profiles & Instrumentation:**
   - `Release`: `-O3 -Wall -Wextra -Werror -fopenmp` (plus `-march=native` when compiling locally).
   - `Sanitize`: `-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer`.
   - Zero warnings allowed (`-Werror`).
   - Measure `T_empaquetado` (`T_pack`, Python $\leftrightarrow$ flat 1D ctypes marshaling) separately from `T_PROC` (pure C++ compute).
