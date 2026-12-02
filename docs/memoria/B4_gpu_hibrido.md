# B4 — Aceleración en GPU y Ejecución Híbrida CPU–GPU (NVIDIA RTX 3050)

> [!NOTE]
> Documento vivo del **Bloque 4 (1,50 pts)**. Analiza el desempeño de CUDA / `#pragma omp target` sobre NVIDIA GeForce RTX 3050 (8 GB VRAM, alta capacidad FP32 ~9 TFLOPS, recorte 1:64 en FP64) frente a CPU OpenMP.

---

## 1. Idoneidad de los Modelos para RTX 3050 (FP32 vs FP64 1:64)

- **Kernels favorables (`View` / `Rad`):**
  - `ray_tracing`, ensamblado de parches de Perez (`diffuse_irradiance`) y productos matriciales densos admisibles en **FP32 (`float`)** cumpliendo `atol = 1e-4 W/m²`, `rtol = 1e-6` y balance `atol = 0.05 MWh`.
- **Por qué `Thermal` penaliza en RTX 3050:**
  - $8.761$ pasos temporales estrictamente secuenciales con sincronizaciones por paso/iteración (baja ocupación de cómputo por paso frente a la latencia de lanzamiento de kernel y transferencias).
  - Requisito estricto de **FP64 (`double`)** por `atol = 1e-8`, lo que choca con el recorte de hardware **1:64 en FP64** de la arquitectura Ampere GeForce RTX 3050.

---

## 2. Protocolo de Medición GPU (`T_PCIe` vs `T_Kernel`)

- Sincronización obligatoria con `cudaDeviceSynchronize()` antes de detener los cronómetros.
- Separación explícita de:
  - `T_PCIe` (`H2D` + `D2H` + preparación de buffers).
  - `T_Kernel` (ejecución pura en dispositivo).
  - Comparación honesta frente a CPU OpenMP paralela (`T_GPU_Total` vs `T_CPU_OMP`), incluyendo resultados desfavorables en escalas pequeñas o en `Thermal`.

---

## 3. Justificación de Rediseños Algorítmicos Drásticos respecto a Python

> [!IMPORTANT]
> Documentar aquí cualquier cambio drástico de algoritmo o precisión (ej. conversión FP64 $\rightarrow$ FP32 en kernels de `View`/`Rad`, reordenación SoA/AoS para coalescencia de memoria en GPU o fusión de kernels).

- **Qué hacía la referencia Python / CPU C++:** *(Completar en Fase 4).*
- **Qué se rediseñó en GPU (CUDA / OpenMP target):** *(Completar en Fase 4).*
- **Equivalencia matemática e impacto en tolerancias (19/19):** *(Completar en Fase 4 con error máximo en `View`/`Rad` y balance MWh).*
- **Ganancia de complejidad y tiempo:** *(Completar en Fase 4).*

---

## 4. Tabla de Resultados GPU vs CPU OpenMP

| Kernel / Submodelo | Escala | Precisión | `T_PCIe` (s) | `T_Kernel` (s) | `T_GPU_Total` (s) | `T_CPU_OMP` (s) | Speedup GPU vs OMP | Checks (`19/19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ray_tracing` | — | `FP32` | — | — | — | — | — | — |
| `diffuse / Perez` | — | `FP32` | — | — | — | — | — | — |
| `Thermal` *(análisis)* | — | `FP64` | — | — | — | — | — | — |
