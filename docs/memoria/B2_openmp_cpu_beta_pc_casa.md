# B2 (Versión Beta Complementaria — PC-Casa) — Paralelismo con OpenMP en CPU

> [!WARNING]
> **Versión Beta Complementaria (Estimación en PC-Casa):** Este documento recoge las pruebas y calibraciones preliminares ejecutadas en **PC-Casa** (`AMD Ryzen 5 3600`, `6` núcleos físicos / `12` hilos SMT, WSL2 `7,72 GiB` RAM, `OPENBLAS_NUM_THREADS=1`). Los resultados oficiales de evaluación medidos en hardware de laboratorio (incluyendo `View+Rad xlarge 19/19` y análisis híbrido `P-core / E-core`) residen en el documento principal **[`B2_openmp_cpu.md`](B2_openmp_cpu.md)**, y los ficheros de datos asociados a esta versión beta se conservan etiquetados en [`benchmarks/results/beta_pc_casa/`](../../benchmarks/results/beta_pc_casa/).

> [!NOTE]
> Documento complementario del **Bloque 2 (2,50 pts, mín. 1,25)**. Registra la paralelización intra-modelo con OpenMP en C++17 sobre CPU en **PC-Casa**, la auditoría `19/19` + `ASAN/UBSAN/LSAN` en esa máquina y el estudio preliminar **Amdahl × Gustafson** previo al relevo en **PC-Lab**.

---

## 1. Estrategias OpenMP por Submodelo y Calibración Empírica

### 1.1 `Hipatia View`: Bloques Deterministas en `obstacles` y Planificación Dinámica en `ray_tracing`

La interfaz C [`cpp/include/hipatia_view.h`](../../cpp/include/hipatia_view.h) expone `num_threads`, `omp_schedule` (`HipatiaOmpSchedule` en [`cpp/include/hipatia_flat_types.h`](../../cpp/include/hipatia_flat_types.h)) y `omp_chunk_size`, además de cronometrar internamente 4 subetapas (`patches_prepare_time_seconds`, `obstacles_time_seconds`, `ray_tracing_time_seconds`, `view_factors_weights_time_seconds`). La paralelización de [`cpp/src/view/hipatia_view.cpp`](../../cpp/src/view/hipatia_view.cpp) cubre las 4 fases:

1. **Preparación de parches y celdas (`prepare_cells`) + *first-touch* paralelo:** Cálculo paralelo de normales, áreas, *azimuth*, *zenith* y máscaras `is_shared_wall` por celda, seguido de una inicialización paralela con `schedule(static)` de las matrices densas $N \times P$ (`transmissivity_patches` y `viewed_labels`) para fijar las páginas físicas en memoria (*first-touch* NUMA/caché).
2. **Pre-cálculo de obstáculos (`obstacles_precalculation`) en bloques ordenados `32×32`:** En lugar de usar secciones críticas sobre un único vector de candidatos, se parte el espacio `(orig_idx, obs_idx)` en bloques de `32` celdas (`kOrigBlockSize = 32`, `kObsBlockSize = 32`). Cada hilo procesa independientemente una fila `orig_idx`, recorre los bloques de obstáculos secuencialmente filtrando los 7 criterios geométricos y emite `candidates[orig_idx]` con `obs_idx` **estrictamente creciente** (idéntico al orden secuencial exigido por `F2.6` y los desempates en `ray_tracing`).
3. **Trazado de rayos (`ray_tracing`) con planificación configurable:** Los bucles por celda se ejecutan sin estado mutable compartido entre filas (cada celda escribe exclusivamente su fila `i * P + p`). El valor por defecto en producción es `schedule(dynamic, 16)` (`kDefaultRtChunk = 16`).
4. **Factores de vista y pesos de cielo (`view_factors` + `weights_sky_patches`):** Puesta a cero previa paralela fila a fila y cálculo paralelo independiente de `vf_row[0..N+1]` y `weights_sky_patches[i]`.

#### Medición real del desequilibrio de carga en `ray_tracing` (`b2_openmp_cpu_results.json`)

El análisis por celda sobre la geometría urbana (`exp1_view_schedules.imbalance_stats` en [`b2_openmp_cpu_results_beta_casa.json`](../../benchmarks/results/beta_pc_casa/b2_openmp_cpu_results_beta_casa.json)) confirma un fuerte desequilibrio estructural:

| Escala | Celdas ($N$) | `shared_wall_cells` (omisión instantánea) | Celdas con `0` candidatos | Mediana candidatos | Media candidatos | `p90` / `p99` | Máximo candidatos | Coeficiente de Gini |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 1.416 | 48 (`3,39 %`) | 254 (`17,94 %`) | 32,0 | 42,02 | 98,0 / 138,0 | 164 | **0,5041** |
| `medium` | 2.832 | 96 (`3,39 %`) | 502 (`17,73 %`) | 62,0 | 82,48 | 192,0 / 272,7 | 319 | **0,5024** |

Casi un **18 %** de las celdas no tienen ningún obstáculo candidato (mientras el percentil 99 supera `4,3×` la mediana) y además los índices contiguos corresponden a celdas de la misma superficie urbana (patios o fachadas agrupadas).

#### Comparativa empírica de 11 planificadores OpenMP (`1` warm-up + `5` repeticiones)

| Planificador OpenMP | `base` `6T` `ray_tracing` (s) | `base` `6T` $S_{\text{RT}}$ | `base` `12T` `ray_tracing` (s) | `base` `12T` $S_{\text{RT}}$ | `medium` `6T` `ray_tracing` (s) | `medium` `6T` $S_{\text{RT}}$ | `medium` `12T` `ray_tracing` (s) | `medium` `12T` $S_{\text{RT}}$ | `medium` `12T` `T_PROC` (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Secuencial `1T`* | *0,030378* | *1,00×* | *0,030378* | *1,00×* | *0,152864* | *1,00×* | *0,152864* | *1,00×* | *0,423957* |
| `static` (bloque) | 0,007657 | 3,97× | 0,006673 | 4,55× | 0,035391 | 4,32× | 0,029330 | 5,21× | 0,089046 |
| `static,1` | 0,006744 | 4,50× | 0,006641 | 4,57× | 0,029709 | 5,15× | 0,018573 | 8,23× | 0,074573 |
| `static,16` | 0,007874 | 3,86× | 0,006886 | 4,41× | 0,031561 | 4,84× | 0,022359 | 6,84× | 0,078471 |
| `dynamic,1` | 0,005929 | 5,12× | 0,004741 | 6,41× | 0,028506 | 5,36× | 0,017153 | 8,91× | 0,071814 |
| `dynamic,4` | 0,005747 | 5,29× | 0,004767 | 6,37× | 0,028805 | 5,31× | **0,016970** | **9,01×** | 0,072640 |
| `dynamic,8` | 0,006088 | 4,99× | 0,005138 | 5,91× | 0,033790 | 4,52× | 0,017271 | 8,85× | **0,071659** |
| **`dynamic,16`** *(defecto)* | **0,005711** | **5,32×** | 0,004632 | 6,56× | 0,029176 | 5,24× | 0,017593 | **8,69×** | 0,073352 |
| `dynamic,32` | 0,005750 | 5,28× | **0,003776** | **8,04×** | 0,028932 | 5,28× | 0,017942 | 8,52× | 0,072161 |
| `dynamic,64` | 0,006318 | 4,81× | 0,003921 | 7,75× | 0,029356 | 5,21× | 0,018618 | 8,21× | 0,074079 |
| `guided,1` | 0,006939 | 4,38× | 0,004974 | 6,11× | 0,036817 | 4,15× | 0,023115 | 6,61× | 0,077894 |
| `guided,8` | 0,008094 | 3,75× | 0,004813 | 6,31× | 0,035226 | 4,34× | 0,022758 | 6,72× | 0,077416 |

**Conclusión de planificación:** En `medium 12T`, `schedule(static)` por bloques contiguos queda limitado a **`5,21×`** (`0,029330 s`) por acumular superficies de alta densidad de candidatos en pocos hilos; `guided` (`6,61–6,72×`) entrega los bloques iniciales demasiado grandes a los primeros hilos; `static,1` mitiga la homogeneidad espacial (`8,23×`), pero no tolera asimetría entre núcleos (como la CPU híbrida **6P+4E (`i5-14400F`)** de PC-Lab). Los planificadores **`dynamic` (`chunk` `4..16`)** alcanzan **`8,69–9,01×`** en `ray_tracing` y recortan `T_PROC` total de `0,4240 s` a `0,0717–0,0734 s` (`5,78–5,92×`). Se fija **`schedule(dynamic, 16)`** como defecto equilibrado por amortizar la cola atómica manteniendo grano adaptativo para P-cores/E-cores.

![Comparativa de planificadores OpenMP en Hipatia View (Beta PC-Casa)](../../benchmarks/results/beta_pc_casa/plots/b2_view_schedules_boxplot_beta_casa.png)

---

### 1.2 `Hipatia Rad`: Paralelismo OpenMP Coordinado con OpenBLAS Sin Sobresuscripción

En [`cpp/src/rad/hipatia_rad.cpp`](../../cpp/src/rad/hipatia_rad.cpp) y [`cpp/include/hipatia_rad.h`](../../cpp/include/hipatia_rad.h) se paralelizan las 5 etapas manteniendo el control estricto de los hilos internos de OpenBLAS:

- **Control explícito de hilos OpenBLAS (`OPENBLAS_NUM_THREADS=1`):** Se fuerza `openblas_set_num_threads(1)` al inicio de `hipatia_rad_run` para evitar que cada hilo OpenMP dispare internamente otros $N$ hilos BLAS ($N^2$ hilos totales / sobresuscripción). Únicamente durante la factorización LU densa aislada `LAPACKE_dgetrf` en la matriz $N \times N$ de `reflected_irradiance` cuando `n >= 1024` y `n_threads > 1` se habilita temporalmente `openblas_set_num_threads(n_threads)` (restaurando `1` inmediatamente después).
- **`beam_irradiance` (`1.2.1`):** *First-touch* paralelo por celda en todos los búferes de salida (`beam_irradiance`, `diffuse_irradiance`, `reflected_irradiance`, `global_irradiance`, `unoccluded_*`, `surf_unoccluded_reflected`) y cálculo paralelo en filas `[0..N)`. En modo `AVERAGE`, las horas activas se evalúan con independencia por celda.
- **`diffuse_irradiance` Isótropo y Anisótropo Perez:**
  - En modo `isotropic`, una única pasada paralela por celda funde la reducción de visibilidad de cielo y la escala horaria por `diffuse_horiz[t]`.
  - En modo `anisotropic-perez`, cada hilo mantiene su máscara local `patch_need_occ[P]` (evitando escrituras atómicas sobre parches visibles), la síntesis solar de coeficientes de Perez es paralela, la acumulación del factor de normalización `norm_sum` (para `l_scaled`) se realiza por buffers privados de hilo combinados **en orden estricto de identificador `tid`** (`0..n_threads-1`) para garantizar determinismo numérico y replicar el `rtol`/`atol` oficial, y el producto matricial `(N × P) · (P × K_act)` se particiona con `schedule(dynamic, 1)` sobre bloques de **`64` celdas** invocando cada hilo a `cblas_dgemm` monohilo (`1T`).
- **`reflected_irradiance`:** Ensamblaje paralelo de $A_{\text{col}} = (I - \text{diag}(\rho) \cdot \text{VF})$ y conversión de `B`, factorización LU única $O(N^3)$, partición paralela en bloques de columnas de $K_{\text{act}}$ RHS (`LAPACKE_dgetrs` 1T por hilo) y producto final por franjas de filas de `VF` con `cblas_dgemm` monohilo (`1T`).
- **`epilogue` Fusionado:** Suma de `global_irradiance`, métricas mensuales/anuales por celda en paralelo y acumulación del balance energético horario (`eb_abs`, `eb_sky`, `eb_sink`, `eb_lost`) en vectores locales por hilo reducidos finalmente en orden determinista de `tid`.

---

### 1.3 `Hipatia Thermal`: Dependencia Temporal de 100 h, Equipo Persistente y Punto de Cruce Espacial

#### Por qué está prohibido paralelizar el eje temporal (`0..8760`)
En cada paso horario `step = 0..8760`, la convolución conductiva CTF acumula `h = min(step, n_roots)` estados previos (`n_roots = 19` sobre historial de hasta `n_coeff = 100 h`) de `(Ts_i, Ts_o, qs_i, qs_o)`, y el predictor inicial del punto fijo depende de $2 T_{\text{step}-1} - T_{\text{step}-2}$. Esta dependencia *loop-carried* obliga a que todo el paralelismo OpenMP sea **exclusivamente espacial** (sobre las $N_{\text{th}}$ celdas en cada paso e iteración).

#### Diseño de bajo overhead: equipo persistente y reducción de barreras por componentes conexas
En [`cpp/src/thermal/hipatia_thermal.cpp`](../../cpp/src/thermal/hipatia_thermal.cpp) se implementan cuatro optimizaciones para amortizar las `~29.190` iteraciones anuales de punto fijo:

1. **Equipo `#pragma omp parallel` persistente anual:** Un único equipo de hilos vive durante los `8.761` pasos completos (`0..8760`), eliminando ~`30.000` aperturas/cierres `#pragma omp parallel for`.
2. **Sincronización libre de *false sharing* en doble búfer (`alignas(64)`):** Las banderas de convergencia por hilo `ThermalThreadFlags` (`sizeof == 64` verificado por `static_assert`) se duplican en `2 * n_thr` ranuras alternadas por bit de paridad (`sync_gen ^= 1`), evitando colisiones entre iteraciones consecutivas con **1 sola barrera** de lectura/reducción en la fase de convergencia.
3. **Partición alineada a componentes conexas (`all_slices_closed`):** La descomposición BFS de la matriz de factores de vista `FF` permite alinear los rangos `[jb, je)` de los hilos con fronteras de componentes conexas de onda larga cuando es posible. Cuando todos los bloques asignados están cerrados (`all_slices_closed == true`), cada hilo resuelve el sistema lineal `FF` localmente sobre sus propias celdas sin barrera previa ni posterior, bajando de **3 barreras/iteración a solo 1 barrera/iteración**.
4. **Verificación `std::isfinite` en registros:** Sustituye el barrido monohilo final sobre todo el tensor anual de salida, integrando el control en caché L1/registros tras converger cada paso.

#### Experimento 2: Cruce espacial (`N_th = 61..3.050`) y hallazgo de contención SMT

En el experimento de cruce espacial ([`b2_thermal_crossover_raw_beta_casa.csv`](../../benchmarks/results/beta_pc_casa/b2_thermal_crossover_raw_beta_casa.csv), `spatial_threshold = 1` forzado para `1T..12T`), una celda `base` ($N_{\text{th}} = 61$) tarda apenas `0,0947 s` anuales en `1T` (~`3,2 µs`/iteración): paralelizarla cuesta más en barreras OpenMP que el cálculo ahorrado. El punto de cruce empírico (`S_N > 1,0`) aparece entre `N_th = 122` (`4T` alcanza `1,07×`) y `N_th = 244–305` para `6T` (`1,26–1,40×`), fijándose **`kDefaultThermalSpatialThreshold = 256`**.

| Escala ($N_{\text{th}}$) | `1T` `T_PROC` (s) | `2T` forzado ($S_2$) | `4T` forzado ($S_4$) | `6T` forzado ($S_6$) | `8T` forzado ($S_8$) | `12T` forzado ($S_{12}$) | `AUTO` Exp 2 naive `12T` (`S`) | **`AUTO` final con cap SMT (`Exp 3 iso`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (`61`, 1×) | 0,0947 | 0,0920 (`1,03×`) | 0,1941 (`0,49×`) | 0,2482 (`0,38×`) | 0,2990 (`0,32×`) | 0,4464 (`0,21×`) | 0,0951 (`1,00×`) | **0,0941 (`1,00×`, 1T)** |
| `2x` (`122`) | 0,1870 | 0,1264 (`1,48×`) | 0,1753 (`1,07×`) | 0,2314 (`0,81×`) | 0,2712 (`0,69×`) | 0,3760 (`0,50×`) | 0,1898 (`0,99×`) | — |
| `3x` (`183`) | 0,2794 | 0,2042 (`1,37×`) | 0,2131 (`1,31×`) | 0,2708 (`1,03×`) | 0,2919 (`0,96×`) | 0,4377 (`0,64×`) | 0,2829 (`0,99×`) | — |
| `4x` (`244`) | 0,3743 | 0,2409 (`1,55×`) | 0,2299 (`1,63×`) | 0,2977 (`1,26×`) | 0,3026 (`1,24×`) | 0,3976 (`0,94×`) | 0,3780 (`0,99×`) | — |
| `medium` (`305`, 5×) | 0,4783 | 0,3139 (`1,52×`) | **0,3110 (`1,54×`)** | 0,3405 (`1,40×`) | 0,3497 (`1,37×`) | 0,4455 (`1,07×`) | 0,5668 (`0,84×`) | **0,3298 (`1,47×`, 4T)** |
| `large` (`1.220`, 20×) | 1,9678 | 1,1432 (`1,72×`) | 0,9885 (`1,99×`) | 0,9233 (`2,13×`) | **0,8941 (`2,20×`)** | 1,6554 (`1,19×`) | 1,2085 (`1,63×`) | **0,9068 (`2,16×`, 6T)** |
| `xlarge` (`3.050`, 50×) | 5,2328 | 3,0243 (`1,73×`) | 2,0590 (`2,54×`) | **1,8634 (`2,81×`)** | 2,1724 (`2,41×`) | 3,1309 (`1,67×`) | 3,8382 (`1,36×`) | **2,1119 (`2,39×`, 6T)** |

**Diagnóstico de saturación de barreras bajo SMT y ajuste en producción (`num_threads == 0`):** En el Ryzen 5 3600 (`6` núcleos físicos / `12` hilos SMT), la versión inicial de producción lanzaba los `12` hilos lógicos (`AUTO` Exp 2 naive `12T`), degradando `medium` a `0,84×` y `xlarge` a `1,36×` por contención de las ~`29.190` barreras anuales entre pares SMT (observable en el panel derecho de desglose: en `Thermal xlarge`, `Convergence` crece de `0,476 s` en `1T` a `0,763 s` en `6T` y se dispara a `1,886–2,049 s` en `12T`). Tras detectar esto en el Experimento 2, se calibró `hipatia_thermal_run` cuando `num_threads == 0`: aplica un tope por granularidad espacial (`n_cells / 64`, `kMinThermalCellsPerThreadAuto = 64`) y, si `OMP_NUM_THREADS` no está definido y `omp_max >= 8`, limita los hilos automáticos a los núcleos físicos aproximados `max(4, omp_max / 2)` (`4T` en `medium`, `6T` en `large`/`xlarge`), recuperando **`1,47×` en `medium`, `2,16×` en `large` y `2,39×` en `xlarge`** automáticamente sin penalizar los barridos explícitos `in->num_threads >= 1`.

![Cruce Espacial Térmico y Escalabilidad de Gustafson (Beta PC-Casa)](../../benchmarks/results/beta_pc_casa/plots/b2_thermal_crossover_gustafson_beta_casa.png)

---

## 2. Justificación Formal de Rediseños Algorítmicos y de Concurrencia

1. **Pre-cálculo por bloques deterministas `32×32` + `schedule(dynamic, 16)` en `Hipatia View`:**
   - **Qué cambia respecto a la versión secuencial / estándar:** Sustituye la distribución por defecto `schedule(static)` en `ray_tracing` por `schedule(dynamic, 16)` y particiona `obstacles_precalculation` en bloques ordenados `32×32` por fila origen sin bloqueos compartidos.
   - **Equivalencia numérica e impacto en `19/19`:** El orden estricto creciente de `obs_idx` por celda queda invariante frente al bucle secuencial; las salidas `transmissivity_patches` y `view_factors` conservan paridad bit-a-bit `1T == 4T` (`max_abs = 0,0` en `test_view_sanitize` para `static`, `dynamic` y `guided`).
   - **Ganancia:** Acelera `ray_tracing` en `medium 12T` de `5,21×` (`static`, `0,0293 s`) a **`8,69×`** (`dynamic,16`, `0,0176 s`) y `T_PROC` global de `View large` alcanza **`5,87×`** (`1,8700 s` $\rightarrow$ `0,3185 s`).

2. **Coordinación `OpenMP + OpenBLAS 1T` y reducciones ordenadas por `tid` en `Hipatia Rad`:**
   - **Qué cambia:** Desactiva el multihilo interno de OpenBLAS dentro de regiones paralelas OpenMP (`openblas_set_num_threads(1)`), reduce las sumas críticas (`norm_sum` de Perez y el balance energético horario del epílogo) en acumuladores privados combinados por `tid` creciente y particiona el gemm de Perez en bloques dinámicos de `64` celdas.
   - **Equivalencia numérica e impacto en `19/19`:** Garantiza ausencia total de carreras de datos (`0` errores Helgrind/ASAN), determinismo entre ejecuciones independientemente de la planificación del SO y errores máximos idénticos (`<= 1,83e-4 W/m²` frente al oráculo FP32/FP64 en todos los tamaños).
   - **Ganancia:** Evita la caída de rendimiento por $N^2$ hilos de OpenBLAS y escala `T_PROC` hasta **`4,14×` en `Rad isótropo large`** (`15,90 s` $\rightarrow$ `3,84 s`) y **`3,88×` en `Rad anisótropo large`** (`25,34 s` $\rightarrow$ `6,54 s` a `8T`).

3. **Equipo anual persistente con corte por componentes conexas y cap anti-SMT en `Hipatia Thermal`:**
   - **Qué cambia:** Mantiene un equipo `#pragma omp parallel` único para los `8.761` pasos con banderas `alignas(64)` en doble búfer, ajusta particiones de celdas a componentes conexas para reducir de 3 a 1 barrera/iteración, habilita OpenMP solo para `n_cells >= 256` y aplica el tope automático `min(n_cells / 64, omp_max / 2)` cuando `num_threads == 0`.
   - **Equivalencia numérica e impacto en `19/19`:** No paraleliza ni reordena el eje temporal ni las parentizaciones de IEEE-754 `(ea - eb_o) - ed_i` y `(eb_i + ec) - ed_o`; resultado **bit-a-bit idéntico en FP64** entre `1T` y `4T` (`iter_diff = 0`, `max_abs = 4,889e-12` / `5,855e-12`, tolerancia `1e-8`).
   - **Ganancia:** Evita la degradación `0,21–0,49×` en `base` (`N_th = 61`) y el colapso SMT `1,12×` en `12T`, obteniendo **`2,65–2,81×`** en núcleos físicos (`4T–6T`) y **`2,39×` en modo `AUTO` de producción** sobre `xlarge`.

---

## 3. Validación (`19/19 Checks`) y Estudio Bidimensional Amdahl × Gustafson

### 3.1 Auditoría Independiente de 4 Etapas (`Agente 4` — `Gemini 4 Neon`, `PASS 4/4`)

La auditoría independiente verificó `0` cambios en rutas prohibidas (`modules/`, `data/`, `practice/infrastructure/`, `practice/run_practice.py`), `0` literales prohibidos, `0` errores/fugas `ASAN/UBSAN/LSAN` en los 3 binarios multihilo (`test_view_sanitize`, `test_rad_sanitize`, `test_thermal_sanitize`), coincidencia contra micro-snapshots Python (`measure_*_b1.py --stage3-only`) y el panel oficial [`check_control.sh --full`](../../check_control.sh) (**`6 OK | 0 FALLOS`**, `0` valores `NaN`/`Inf` en [`report.json`](../../practice/outputs/report.json)):

| Escala | Cielo | Estado Validador Oficial | Tiempo Wall (`check_control`) | `err_view` | `err_rad` | `err_th` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base` | `isotropic` | **19/19 [OK]** | 9,04 s | `1,00e-04` | `2,20e-01` | `4,77e-12` |
| `base` | `anisotropic` | **19/19 [OK]** | 9,44 s | `1,00e-04` | `2,26e-01` | `5,51e-12` |
| `medium` | `isotropic` | **19/19 [OK]** | 12,69 s | `2,22e-16` | `2,00e-01` | `4,77e-12` |
| `medium` | `anisotropic` | **19/19 [OK]** | 12,94 s | `2,22e-16` | `2,11e-01` | `5,51e-12` |
| `large` | `isotropic` | **19/19 [OK]** | 42,48 s | `2,78e-16` | `2,37e-01` | `4,77e-12` |
| `large` | `anisotropic` | **19/19 [OK]** | 38,56 s | `2,78e-16` | `1,95e-01` | `5,51e-12` |
| `xlarge` (`Thermal`)* | `iso` / `aniso` | **10/10 [OK]** | — | — | — | `4,77e-12` / `5,51e-12` |

*\*Nota PC-Casa (`7,72 GiB` RAM): `check_control.sh --full` valida directamente `Thermal xlarge` (`10/10 [OK]`) omitiendo `View+Rad xlarge` para evitar OOM en WSL2; la validación `19/19 [OK]` completa de `xlarge` queda pendiente de certificación en PC-Lab (`>= 14 GiB` RAM).*

---

### 3.2 Escalabilidad Fuerte (Ley de Amdahl) y por Tamaño (Ley de Gustafson) en `PC-Casa`

Todos los tiempos provienen de [`benchmarks/measure_openmp_b2.py`](../../benchmarks/measure_openmp_b2.py) (`1` *warm-up* descartado + **`5` repeticiones**, medianas exactas de [`b2_strong_gustafson_raw_beta_casa.csv`](../../benchmarks/results/beta_pc_casa/b2_strong_gustafson_raw_beta_casa.csv) y [`b2_openmp_cpu_results_beta_casa.json`](../../benchmarks/results/beta_pc_casa/b2_openmp_cpu_results_beta_casa.json)), midiendo sobre la misma CPU **AMD Ryzen 5 3600 (6C/12T)** tanto $G_{\text{lang}} = T_{\text{Py}} / T_{\text{C++}(1)}$ como el speedup paralelo real $S_N = T_{\text{C++}(1)} / T_{\text{C++}(N)}$, la eficiencia $E_N = S_N / N$ y la fracción paralelizable $P = \frac{1 - 1/S_N}{1 - 1/N}$:

#### A. Escalabilidad Fuerte (Amdahl) — Tamaños mayores ejecutables en PC-Casa

| Submodelo (Escala) | $G_{\text{lang}}$ `PROC` / `TOT` *(base misma CPU)* | Hilos ($N$) | `T_pack` (s) | `T_PROC` (s) | $S_N^{\text{proc}}$ | $E_N^{\text{proc}}$ | Fracción $P$ | `T_total` (s) | $S_N^{\text{total}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`View`** (`large`, $N=5.664$) | `19,62×` / `13,92×` (`base`) | **1** | 0,5182 | 1,8700 | 1,00× | 1,00 | — | 2,3847 | 1,00× |
| | `16,58×` / `12,85×` (`med`) | **2** | 0,5068 | 0,9731 | 1,92× | 0,96 | 0,959 | 1,4997 | 1,59× |
| | | **4** | 0,5014 | 0,5513 | 3,39× | 0,85 | 0,940 | 1,0470 | 2,28× |
| | | **6** | 0,4211 | 0,4166 | 4,49× | 0,75 | 0,933 | 0,8378 | 2,85× |
| | | **8** | 0,4373 | 0,3602 | 5,19× | 0,65 | 0,923 | 0,7976 | 2,99× |
| | | **12** | 0,4242 | **0,3185** | **5,87×** | 0,49 | **0,905** | **0,7353** | **3,24×** |
| **`Rad` Isótropo** (`large`, $N=5.664$) | `1,93×` / `1,91×` (`base`) | **1** | 0,0305 | 15,9005 | 1,00× | 1,00 | — | 15,9444 | 1,00× |
| | | **2** | 0,0310 | 8,5287 | 1,86× | 0,93 | 0,927 | 8,5725 | 1,86× |
| | | **4** | 0,0312 | 5,0921 | 3,12× | 0,78 | 0,906 | 5,1369 | 3,10× |
| | | **6** | 0,0310 | 4,3031 | 3,70× | 0,62 | 0,875 | 4,3700 | 3,65× |
| | | **8** | 0,0300 | 3,9402 | 4,04× | 0,50 | 0,860 | 3,9922 | 3,99× |
| | | **12** | 0,0301 | **3,8391** | **4,14×** | 0,35 | 0,828 | **3,8858** | **4,10×** |
| **`Rad` Anisótropo** (`large`, $N=5.664$) | `2,96×` / `2,94×` (`base`) | **1** | 0,0328 | 25,3412 | 1,00× | 1,00 | — | 25,3915 | 1,00× |
| | | **2** | 0,0301 | 14,6006 | 1,74× | 0,87 | 0,848 | 14,6454 | 1,73× |
| | | **4** | 0,0324 | 8,9346 | 2,84× | 0,71 | 0,863 | 8,9817 | 2,83× |
| | | **6** | 0,0317 | 7,0896 | 3,57× | 0,60 | 0,864 | 7,1352 | 3,56× |
| | | **8** | 0,0324 | **6,5369** | **3,88×** | 0,48 | 0,848 | **6,6014** | **3,85×** |
| | | **12** | 0,0327 | 6,8710 | 3,69× | 0,31 | 0,795 | 6,9347 | 3,66× |
| **`Thermal` Isótropo** (`xlarge`, $N_{\text{th}}=3.050$) | `25,04×` / `24,73×` (`base`) | **1** | 0,0003 | 5,0410 | 1,00× | 1,00 | — | 5,0908 | 1,00× |
| | `2,55×` / `2,52×` (`xlarge`) | **2** | 0,0003 | 2,8559 | 1,77× | 0,88 | 0,867 | 2,8798 | 1,77× |
| | | **4** | 0,0003 | **1,9031** | **2,65×** | 0,66 | 0,830 | **1,9250** | **2,64×** |
| | | **6** | 0,0003 | 1,9176 | 2,63× | 0,44 | 0,744 | 1,9376 | 2,63× |
| | | **8** | 0,0003 | 2,1432 | 2,35× | 0,29 | 0,657 | 2,1629 | 2,35× |
| | | **12** | 0,0003 | 4,4897 | 1,12× | 0,09 | 0,119 | 4,5120 | 1,13× |
| | | **`AUTO`** (`num_threads=0`) | 0,0003 | **2,1119** | **2,39×** | — | — | **2,1306** | **2,39×** |
| **`Thermal` Anisótropo** (`xlarge`, $N_{\text{th}}=3.050$) | `24,83×` / `24,52×` (`base`) | **1** | 0,0003 | 5,0669 | 1,00× | 1,00 | — | 5,1160 | 1,00× |
| | `2,68×` / `2,66×` (`xlarge`) | **6** *(máx.)* | 0,0003 | **1,8829** | **2,69×** | 0,45 | **0,754** | **1,9031** | **2,69×** |
| | | **`AUTO`** (`num_threads=0`) | 0,0003 | **2,2730** | **2,23×** | — | — | **2,2928** | **2,23×** |

#### B. Escalabilidad por Tamaño (Ley de Gustafson) — Evolución `base` $\rightarrow$ `medium` $\rightarrow$ `large` (`xlarge` en `Thermal`)

| Submodelo | `base` `1T` $\rightarrow$ `6T` / `12T` | `medium` `1T` $\rightarrow$ `6T` / `12T` | `large` `1T` $\rightarrow$ `6T` / `12T` | `xlarge` `1T` $\rightarrow$ `6T` / `12T` / `AUTO` |
| :--- | :--- | :--- | :--- | :--- |
| `View` (`T_PROC`) | `0,1065s` $\rightarrow$ `4,55×` (`6T`) / `5,63×` (`12T`, $E=0,47$) | `0,4064s` $\rightarrow$ `4,05×` (`6T`) / `4,92×` (`12T`, $E=0,41$) | `1,8700s` $\rightarrow$ `4,49×` (`6T`) / **`5,87×` (`12T`, $E=0,49$)** | *Pendiente PC-Lab ($\ge 14$ GiB RAM)* |
| `Rad Iso` (`T_PROC`) | `1,2174s` $\rightarrow$ `3,26×` (`6T`) / `2,75×` (`12T`, $E=0,23$) | `4,3657s` $\rightarrow$ `3,47×` (`6T`) / `2,59×` (`12T`, $E=0,22$) | `15,9005s` $\rightarrow$ `3,70×` (`6T`) / **`4,14×` (`12T`, $E=0,35$)** | *Pendiente PC-Lab ($\ge 14$ GiB RAM)* |
| `Rad Aniso` (`T_PROC`) | `2,0937s` $\rightarrow$ `3,47×` (`6T`) / `3,59×` (`12T`, $E=0,30$) | `6,8034s` $\rightarrow$ `3,55×` (`6T`) / `3,07×` (`12T`, $E=0,26$) | `25,3412s` $\rightarrow$ `3,57×` (`6T`) / `3,88×` (`8T`) / `3,69×` (`12T`) | *Pendiente PC-Lab ($\ge 14$ GiB RAM)* |
| `Thermal Iso` (`T_PROC`) | `0,0944s` $\rightarrow$ `1,00×` (`AUTO=1T`) | `0,4838s` $\rightarrow$ `1,39×` (`2T`) / **`1,47×` (`AUTO`)** | `1,9582s` $\rightarrow$ `2,03×` (`6T`) / **`2,16×` (`AUTO`)** | `5,0410s` $\rightarrow$ `2,63×` (`6T`) / `1,12×` (`12T`) / **`2,39×` (`AUTO`)** |
| `Thermal Aniso` (`T_PROC`) | `0,0952s` $\rightarrow$ `1,02×` (`AUTO=1T`) | `0,4789s` $\rightarrow$ `1,42×` (`2T`) / **`1,42×` (`AUTO`)** | `1,9429s` $\rightarrow$ `2,16×` (`4T`) / **`2,12×` (`AUTO`)** | `5,0669s` $\rightarrow$ **`2,69×` (`6T`)** / `1,42×` (`12T`) / **`2,23×` (`AUTO`)** |

#### C. Diagnóstico de Cuellos de Botella por Subetapa (`b2_stage_breakdown_amdahl.png`)

- **En `Hipatia View` (`large`):** Las subetapas nativas escalan con holgura (`obstacles`: `0,7375 s` $\rightarrow$ `0,1213 s`, **`6,08×`**; `ray_tracing`: `0,6254 s` $\rightarrow$ `0,0704 s`, **`8,88×`**; `view_factors+weights`: `0,3889 s` $\rightarrow$ `0,0765 s`, `5,08×`). Sin embargo, `T_pack` (`0,4242 s` secuenciales desempaquetando `cell.viewed_surfaces` hacia listas de Python) pasa de representar el `21,7 %` en `1T` al **`57,7 %` del tiempo total en `12T`**, fijando el techo de Amdahl de `T_total` en **`3,24×`** frente al **`5,87×`** de `T_PROC`.
- **En `Hipatia Rad` (`large`):** `T_pack` es despreciable (`0,03 s`, `< 1 %`), por lo que $S_N^{\text{total}} \approx S_N^{\text{proc}}$. Al crecer a `12T`, `beam` (`1,52 s` $\rightarrow$ `0,22 s`, `6,82×`) y `diffuse Perez` (`9,73 s` $\rightarrow$ `2,60 s`, `3,75×`) escalan bien hasta saturar el ancho de banda de memoria DRAM en `reflected_solve` (`10,88 s` $\rightarrow$ `2,77 s`, saturado alrededor de `~2,6–2,8 s` entre `6T` y `12T` en arquitectura dual-channel DDR4) y la factorización `LAPACKE_dgetrf` (`2,75 s` $\rightarrow$ `0,77 s` en `8T`, empeorando a `1,01 s` en `12T` por hiperhilos).
- **En `Hipatia Thermal` (`xlarge`):** El cómputo útil escala fuertemente de `1T` a `6T` (`convolution`: `1,56 s` $\rightarrow$ `0,39 s`, `4,00×`; `longwave`: `2,33 s` $\rightarrow$ `0,49 s`, `4,74×`; `surface_balance`: `0,47 s` $\rightarrow$ `0,093 s`, `5,02×`), pero la fase de sincronización/barrera **`convergence`** pasa de `0,476 s` (`1T`) a `0,763 s` (`6T`) y salta a **`1,886–2,049 s` en `12T`**, justificando matemáticamente limitar la concurrencia automática a núcleos físicos reales en el Bloque 2 y motivando el **solapamiento entre ramas (`Rama 1 View+Rad || Rama 2 Thermal`) mediante MPI + OpenMP en el Bloque 3**.

> [!IMPORTANT]
> **Relevo completado en PC-Lab (4 nodos WSL2 idénticos con `Intel Core i5-14400F`, `6P+4E`):** En el hardware real de los 4 ordenadores WSL2 interconectados del laboratorio, la topología híbrida del **`Intel Core i5-14400F`** distingue entre núcleos físicos y hilos lógicos: **`6` P-cores con Hyper-Threading (`12` hilos) + `4` E-cores sin Hyper-Threading (`4` hilos) = `10` núcleos físicos y `16` hilos lógicos por nodo** (`40` físicos / `64` lógicos totales, frente a los `8` que devolvería `omp_max / 2` o el `8×2` virtualizado por Hyper-V en WSL2; la estimación previa de `6P+8E = 20` hilos procedía de una referencia inicial previa a verificar `/proc/cpuinfo` en el laboratorio). Los resultados oficiales medidos en hardware de laboratorio (incluyendo `View+Rad xlarge 19/19 [OK]`, la detección exacta de `10` núcleos físicos y las nuevas gráficas oficiales) están documentados en [`B2_openmp_cpu.md`](B2_openmp_cpu.md).

![Escalabilidad Fuerte (Amdahl) en CPU — Boxplots (Beta PC-Casa)](../../benchmarks/results/beta_pc_casa/plots/b2_strong_scaling_speedup_boxplots_beta_casa.png)

![Desglose de Subetapas y Cuellos de Botella (Amdahl) (Beta PC-Casa)](../../benchmarks/results/beta_pc_casa/plots/b2_stage_breakdown_amdahl_beta_casa.png)
