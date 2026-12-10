# B5 — Metodología Experimental (Amdahl × Gustafson) e Ingeniería con IA

> [!NOTE]
> Documento vivo del **Bloque 5 (1,50 pts, memoria obligatoria)**. Consolida la batería estadística experimental (Tema 4), las respuestas de defensa técnica y la trazabilidad completa de agentes IA, prompts, skills, tokens y bugs corregidos desde el Día 1.

---

## 1. Protocolo Estadístico y Separación de Métricas (Tema 4)

- **Regla de muestreo:** 1 ejecución de *warm-up* descartada + $N \ge 5$ repeticiones independientes por configuración, almacenadas en CSV bajo `benchmarks/results/` y representadas con *boxplots* (`matplotlib`).
- **Separación obligatoria de métricas:**
  - **Ganancia secuencial de lenguaje:** $G_{\text{lang}} = \frac{T_{\text{Python}}}{T_{\text{C++}(1)}}$
  - **Speedup paralelo real:** $S_N = \frac{T_{\text{C++}(1)}}{T_{\text{C++}(N)}}$
  - **Eficiencia paralela:** $E_N = \frac{S_N}{N}$
  - **Fracción paralelizable (Ley de Amdahl):** $P = \frac{1 - 1/S_N}{1 - 1/N}$

---

## 2. Estudio Bidimensional: Amdahl × Gustafson

### 2.1 Escalabilidad Fuerte (Ley de Amdahl)
- Barrido de hilos ($1 \dots 16$ local / $1 \dots 20$ nodo Lab 6P+8E) y nodos MPI ($1 \dots 4$) a tamaño fijo (`base`, `medium`, `large`, `xlarge`).
- *(Insertar tablas, CSVs referenciados y rutas a boxplots en Fase 4).*

### 2.2 Escalabilidad por Tamaño (Ley de Gustafson)
- Evolución de rendimiento y eficiencia escalada a través de `base` ($1\times$), `medium` ($2\times/5\times$), `large` ($4\times/20\times$) y `xlarge` ($8\times/50\times$) en `isotropic` y `anisotropic`.
- *(Insertar tablas y figuras en Fase 4).*

---

## 3. Síntesis de las 6 Cuestiones Clave de Defensa Técnica

1. **Dependencia temporal de 100 h y punto de cruce espacial en `Thermal`:** Evidencia secuencial de Hito 1.3 en PC-Casa (`AMD Ryzen 5 3600`, `OPENBLAS_NUM_THREADS=1`, [`b1_thermal_profile_python.json`](../../benchmarks/results/b1_thermal_profile_python.json) y [`b1_thermal_cpp_seq.json`](../../benchmarks/results/b1_thermal_cpp_seq.json)): en cada uno de los `8.761` pasos horarios, la convolución conductiva CTF acumula `h = min(step, n_roots)` estados previos (`n_roots = 19` raíces activas sobre buffer CTF de `n_coeff = 100` h) de temperaturas y flujos (`Ts_i`, `Ts_o`, `qs_i`, `qs_o`), y el predictor lineal inicializa el punto fijo como $2 T_{\text{step}-1} - T_{\text{step}-2}$, generando una dependencia *loop-carried* estricta que prohíbe paralelizar el eje temporal. Al escalar en C++17 monohilo (`29.189–29.190` iteraciones de punto fijo/año, lo que exigiría `>15.000` barreras anuales en OpenMP), `base` ($N_{\text{th}} = 61$) tarda apenas **`0,0969–0,1074 s`** (~`3,3 µs`/iteración, donde la sincronización de barreras penalizaría frente a 1 hilo), mientras que `medium` ($N_{\text{th}} = 305$) sube a **`0,5000–0,5441 s`**, `large` ($N_{\text{th}} = 1.220$) a **`2,1061–2,1917 s`** y `xlarge` ($N_{\text{th}} = 3.050$) a **`5,7081–6,1110 s`**, dejando caracterizada la línea base para calibrar empíricamente el umbral condicional `if (n_cells >= threshold)` en el Bloque 2.
2. **FP32 vs FP64 (recorte 1:64) en GPU NVIDIA RTX 3050:** *(Resumen con evidencias de B4).*
3. **Desequilibrio de carga y `schedule` dinámico en CPU híbrida 6P+8E (`ray_tracing`):** *(Resumen con evidencias de B2).*
4. **Factorización LU única en `reflected_irradiance` (`Hipatia Rad`):** Evidencia secuencial de Hito 1.2 en PC-Lab (`i5-14400F`, `OPENBLAS_NUM_THREADS=1`, [`b1_rad_cpp_seq.json`](../../benchmarks/results/b1_rad_cpp_seq.json)): la matriz $(I - \text{diag}(\rho)\cdot\text{VF})$ se factoriza en `double` una única vez con `LAPACKE_dgetrf` en `LAPACK_COL_MAJOR` ($O(N^3)$: `0,0364 s` en `base` y `0,2873 s` en `medium`), mientras que la resolución `LAPACKE_dgetrs` + producto `cblas_dgemm` compactados sobre $K_{\text{rad}} = 4.129$ horas activas ($O(N^2 \cdot K_{\text{rad}})$) supone `0,6223 s` (`base`) y `2,2374 s` (`medium`), rebajando `reflected_irradiance` en `1,50–1,56×` frente a NumPy FP32 y dejando el bloque BLAS Nivel-3 listo para escalado multihilo en B2/B3.
5. **Interpretación conjunta de Amdahl vs Gustafson en el clúster de 4 nodos:** *(Resumen con evidencias de B3 y B5).*
6. **Separación entre ganancia de lenguaje ($G_{\text{lang}}$), sobrecostes (`T_pack`, `T_COM`, `T_PCIe`) y Speedup paralelo real ($S_N$):** Al cierre del Bloque 1 secuencial queda aislada en los tres submodelos la barrera de empaquetado frente al cómputo neto `T_PROC`: en `Hipatia View` ([`b1_view_cpp_seq.json`](../../benchmarks/results/b1_view_cpp_seq.json), PC-Casa) `T_pack` supone el **`26,79 %`** en `base` (`0,0507 s`) y **`22,44 %`** en `medium` (`0,1565 s`) debido al desempaquetado LUT de `cell.viewed_surfaces` (`dtype=object`) exigido por el contrato; al reutilizar *zero-copy* `district._hipatia_flat_view` en `Hipatia Rad` ([`b1_rad_cpp_seq.json`](../../benchmarks/results/b1_rad_cpp_seq.json), PC-Lab), `T_pack` cae a **`5,6–11,6 ms`** (**`0,24–0,64 %`** de `T_C++(1)`); y en `Hipatia Thermal` ([`b1_thermal_cpp_seq.json`](../../benchmarks/results/b1_thermal_cpp_seq.json), PC-Casa), el puente *zero-copy* directo sobre `float64`/`int32`/`bool` mantiene `T_pack` en **`0,19–2,67 ms`** (`0,2–2,7 ms`, apenas **`0,01–0,20 %`** de `T_C++(1)` desde `base` hasta `xlarge`). Las ganancias secuenciales totales de lenguaje $G_{\text{lang}} = T_{\text{Py}} / T_{\text{C++}(1)}$ medidas sobre la misma máquina son **`9,66–11,04×`** en `View`, **`1,79–1,80×`** en `Rad (iso)`, **`2,91×`** en `Rad (aniso)` y **`22,00–24,39×`** en `Thermal (base)` (descendiendo a `6,06–6,67×` en `medium`, `2,97–3,11×` en `large` y **`2,22–2,25×`** en `xlarge` conforme diluye el peso relativo del overhead de intérprete Python frente a los vectores de `3.050` celdas). *(Completar con $S_N$, $E_N$, $T_{\text{COM}}$ y $T_{\text{PCIe}}$ en B2–B4).*

---

## 4. Auditoría de Metodología e Ingeniería Asistida por IA

- **Arquitectura multiagente documentada:** 8 roles (`00_orquestador` .. `07_git_sync_gatekeeper`) en `.agents/prompts/` + 8 skills en `.agents/skills/`.
- **Criterios de selección de modelos LLM:** Asignación diferenciada por complejidad de razonamiento vs coste de tokens adoptando de forma exclusiva el ecosistema Gemini de última generación en Antigravity / T3 Code por restricción de cuota de tokens en Claude: **`Orchestrator (Carbon)`** (`gemini-pro-orchestrator`) y **`Gemini 4 Carbon` / `Hydrogen`** (`gemini-4-carbon`, `gemini-4-hydrogen`) para orquestación, arquitectura de memoria plana, desarrollo C++17/HPC y síntesis técnica; y **`Gemini 4 Neon`** (`gemini-4-neon`) / **`Orchestrator (Neon)`** (`gemini-pro-orchestrator-neon`) para perfilado, verificación independiente, baterías estadísticas y Git gatekeeping. Quedan descartados los modelos Claude y prohibidos los alias heredados `Pro`/`Flash` a partir de la auditoría de cierre del Hito 1.1 y en los Hitos 1.2 y 1.3.
- **Resumen consolidado desde `.agents/logs/ai_engineering_log.md`:** *(Consolidar tabla final de tokens In/Out, hitos y catálogo de errores de IA y humanos cazados durante el proyecto).*
