---
name: benchmark-methodology
description: >-
  Automates rigorous HPC performance experiments with warm-up runs, >=5 repetitions,
  boxplots, and strict separation of language gain vs parallel speedup across Amdahl
  and Gustafson dimensions. Use when benchmarking or generating plots in benchmarks/.
---

# HPC Benchmark Methodology (Tema 4)

## Mandatory Experimental Rules

1. **Statistical Protocol:**
   - Always discard **1 warm-up execution** before recording timings.
   - Run **$N \ge 5$ independent repetitions** per configuration.
   - Persist raw per-run timings to CSV under `benchmarks/results/` and plot distributions using **boxplots** (plus median/IQR) in `matplotlib` (never report single-shot runs).
   - Explicitly separate overheads: `T_pack` (Python $\leftrightarrow$ C++), `T_COM` / `T_PCIe` (MPI/GPU transfers), and `T_PROC` (net compute).

2. **Strict Separation of Language Gain vs Parallel Speedup:**
   - **NEVER** report $T_{\text{Python}} / T_{\text{C++}(N)}$ as parallel speedup.
   - Report both separately:
     - **Sequential Language Gain:** $G_{\text{lang}} = \frac{T_{\text{Python}}}{T_{\text{C++}(1)}}$
     - **Parallel Speedup:** $S_N = \frac{T_{\text{C++}(1)}}{T_{\text{C++}(N)}}$
     - **Parallel Efficiency:** $E_N = \frac{S_N}{N}$
     - **Parallelizable Fraction (Amdahl):** $P = \frac{1 - 1/S_N}{1 - 1/N}$

3. **2D Experimental Matrix (Amdahl $\times$ Gustafson):**
   - **Strong Scaling (Amdahl):** Fix problem size (`base`, `medium`, `large`, `xlarge`) and sweep threads ($1..16$ local / $1..20$ lab node) and MPI ranks ($1..4$ nodes).
   - **Scaled Size (Gustafson):** Sweep `--problem-size` (`base`, `medium`, `large`, `xlarge`) across both `--sky-model isotropic` and `--sky-model anisotropic` and plot scaled efficiency.
