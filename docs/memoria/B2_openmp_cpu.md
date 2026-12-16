# B2 — Paralelismo en Memoria Compartida con OpenMP (CPU)

> [!NOTE]
> Documento oficial del **Bloque 2 (2,50 pts, mín. 1,25)** elaborado íntegramente con mediciones reales en **PC-Lab** (`Intel Core i5-14400F`, `10` núcleos físicos / `16` hilos lógicos, `15,54 GiB` RAM bajo WSL2, `OPENBLAS_NUM_THREADS=1`), que es **uno de los 4 nodos idénticos con WSL2 interconectados que componen el clúster del laboratorio** (`40` núcleos físicos / `64` hilos lógicos totales + `4× NVIDIA RTX 3050`), cubriendo validación completa `19/19 [OK]` desde `base` hasta **`xlarge`** y estudio bidimensional **Amdahl × Gustafson**. Las pruebas preliminares realizadas en PC-Casa (`AMD Ryzen 5 3600`, `7,72 GiB` RAM) se conservan como referencia complementaria en [`B2_openmp_cpu_beta_pc_casa.md`](B2_openmp_cpu_beta_pc_casa.md) y [`benchmarks/results/beta_pc_casa/`](../../benchmarks/results/beta_pc_casa/).

---

## 0. Topología Híbrida Intel (`P-cores + E-cores`) y Detección de Núcleos Físicos

Las CPUs Intel modernas de 12ª–14ª generación emplean una **arquitectura híbrida asimétrica** donde **únicamente los P-cores disponen de *Hyper-Threading* (2 hilos/núcleo), mientras que los E-cores carecen de SMT (1 hilo/núcleo)**:

| Entorno | Composición Física Real | Núcleos Físicos | Hilos Lógicos | Visibilidad bajo WSL2 |
| :--- | :--- | :---: | :---: | :--- |
| **Nodo Clúster Lab / PC-Lab (`Intel Core i5-14400F`, WSL2 — 4 nodos idénticos en red)** | `6` P-cores × `2` hilos (`12` hilos) + `4` E-cores × `1` hilo (`4` hilos) | **`10`** | **`16`** | Hyper-V en WSL2 enmascara `CPUID 0x1A` y virtualiza `sysfs` como `8 cores × 2 threads = 16` (`4` nodos WSL2 = `40` físicos / `64` lógicos). |
| **PC-Casa Desarrollo (`AMD Ryzen 5 3600`, WSL2)** | `6` núcleos homogéneos × `2` hilos SMT | **`6`** | **`12`** | Topología simétrica (`sysfs` expone `6` pares `(package_id, core_id)` reales). |

Tanto la heurística simplista `omp_max / 2` como la lectura directa de `sysfs` bajo la virtualización `8×2` de Hyper-V en WSL2 infravalorarían cada nodo `i5-14400F` de `16T` a `8` núcleos físicos en lugar de **`10`**. Para resolverlo, [`cpp/src/common/omp_utils.h`](../../cpp/src/common/omp_utils.h) implementa `detect_physical_cores()` (expuesto también vía ABI en [`cpp/include/hipatia_flat_types.h`](../../cpp/include/hipatia_flat_types.h) con `hipatia_omp_max_threads()` y `hipatia_detect_physical_cores()`):
1. **En CPUs simétricas (`Ryzen 5 3600` $\rightarrow$ `6`) o en Linux nativo:** lee los pares únicos `(physical_package_id, core_id)` de `/sys/devices/system/cpu/cpu*/topology/`.
2. **Bajo hipervisor WSL2 con topología virtualizada simétrica (`sysfs_cores * 2 == hw_threads`) sobre Intel híbrido de 12ª–14ª generación:** reconstruye los núcleos físicos reales (`6 + (logical - 12)` en familia `i5-` $\rightarrow$ **`10` núcleos físicos exactos** en cada nodo `i5-14400F`, y `8 + (logical - 16)` en `i7`/`i9`).

---

## 1. Estrategias OpenMP por Submodelo y Calibración Empírica

### 1.1 `Hipatia View`: Bloques Deterministas en `obstacles` y Planificación Dinámica en `ray_tracing`

La interfaz C [`cpp/include/hipatia_view.h`](../../cpp/include/hipatia_view.h) expone `num_threads`, `omp_schedule` (`HipatiaOmpSchedule` en [`cpp/include/hipatia_flat_types.h`](../../cpp/include/hipatia_flat_types.h)) y `omp_chunk_size`, además de cronometrar 4 subetapas internas (`patches_prepare_time_seconds`, `obstacles_time_seconds`, `ray_tracing_time_seconds`, `view_factors_weights_time_seconds`). La paralelización en [`cpp/src/view/hipatia_view.cpp`](../../cpp/src/view/hipatia_view.cpp) cubre las 4 fases:

1. **Preparación de parches y celdas (`prepare_cells`) + *first-touch* paralelo:** Cálculo paralelo de normales, áreas, acimutes y máscaras `is_shared_wall` por celda, seguido de inicialización paralela con `schedule(static)` de las matrices densas $N \times P$ (`transmissivity_patches`, `viewed_labels`).
2. **Pre-cálculo de obstáculos (`obstacles_precalculation`) en bloques ordenados `32×32`:** Se divide el espacio `(orig_idx, obs_idx)` en bloques `32×32` (`kOrigBlockSize = 32`, `kObsBlockSize = 32`). Cada hilo procesa independientemente una fila `orig_idx`, recorre los bloques de obstáculos secuencialmente filtrando los 7 criterios geométricos y emite `candidates[orig_idx]` con `obs_idx` **estrictamente creciente** (idéntico al orden secuencial exigido por `F2.6` y los desempates de `ray_tracing`).
3. **Trazado de rayos (`ray_tracing`) con planificación configurable:** Cada celda escribe exclusivamente en su fila `i * P + p`. Por defecto en producción se fija **`schedule(dynamic, 16)`** (`kDefaultRtChunk = 16`).
4. **Factores de vista y pesos de cielo (`view_factors` + `weights_sky_patches`):** Puesta a cero paralela y cálculo paralelo independiente fila a fila.

#### Medición real del desequilibrio de carga en `ray_tracing` (`b2_openmp_cpu_results.json`)

| Escala | Celdas ($N$) | `shared_wall_cells` (omisión instantánea) | Celdas con `0` candidatos | Mediana candidatos | Media candidatos | `p90` / `p99` | Máximo candidatos | Coeficiente de Gini |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 1.416 | 48 (`3,39 %`) | 254 (`17,94 %`) | 32,0 | 42,02 | 98,0 / 138,0 | 164 | **0,5041** |
| `medium` | 2.832 | 96 (`3,39 %`) | 502 (`17,73 %`) | 62,0 | 82,48 | 192,0 / 272,7 | 319 | **0,5024** |

Casi el **18 %** de las celdas no tiene ningún candidato (mientras el percentil 99 supera `4,3×` la mediana) y las filas contiguas corresponden a celdas de una misma fachada o patio, lo que provoca severos desequilibrios en asignaciones estáticas por bloques que se agravan al repartir trabajo entre P-cores rápidos y E-cores más lentos.

#### Comparativa empírica de 11 planificadores OpenMP en `i5-14400F` (`1` *warm-up* + `5` repeticiones, `b2_view_schedule_raw.csv`)

| Planificador OpenMP | `base` `6T` `ray_tracing` (s) | `base` `6T` $S_{\text{RT}}$ | `base` `10T` `ray_tracing` (s) | `base` `10T` $S_{\text{RT}}$ | `base` `16T` `ray_tracing` (s) | `base` `16T` $S_{\text{RT}}$ | `medium` `6T` `ray_tracing` (s) | `medium` `6T` $S_{\text{RT}}$ | `medium` `10T` `ray_tracing` (s) | `medium` `10T` $S_{\text{RT}}$ | `medium` `16T` `ray_tracing` (s) | `medium` `16T` $S_{\text{RT}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Secuencial `1T`* | *0,022385* | *1,00×* | *0,022385* | *1,00×* | *0,022385* | *1,00×* | *0,114570* | *1,00×* | *0,114570* | *1,00×* | *0,114570* | *1,00×* |
| `static` (bloque) | 0,005871 | 3,81× | 0,005013 | 4,47× | 0,004179 | 5,36× | 0,028100 | 4,08× | 0,023528 | 4,87× | 0,022269 | 5,14× |
| `static,1` | 0,005202 | 4,30× | 0,004436 | 5,05× | 0,003182 | 7,03× | 0,022562 | 5,08× | 0,018578 | 6,17× | 0,014484 | 7,91× |
| `static,16` | 0,005447 | 4,11× | 0,004690 | 4,77× | 0,003917 | 5,71× | 0,024030 | 4,77× | 0,024257 | 4,72× | 0,016168 | 7,09× |
| `dynamic,1` | 0,004609 | 4,86× | 0,003299 | 6,79× | **0,002517** | **8,89×** | 0,022647 | 5,06× | **0,016393** | **6,99×** | 0,011931 | 9,60× |
| `dynamic,4` | 0,004482 | 4,99× | 0,003320 | 6,74× | 0,002652 | 8,44× | 0,022983 | 4,99× | 0,016395 | **6,99×** | **0,011896** | **9,63×** |
| `dynamic,8` | **0,004435** | **5,05×** | **0,003280** | **6,82×** | 0,002518 | **8,89×** | 0,022223 | 5,16× | 0,016610 | 6,90× | 0,011946 | 9,59× |
| **`dynamic,16`** *(defecto)* | 0,004439 | 5,04× | 0,003312 | 6,76× | 0,002709 | 8,26× | 0,022391 | 5,12× | 0,016417 | 6,98× | 0,011965 | **9,58×** |
| `dynamic,32` | 0,004582 | 4,89× | 0,003725 | 6,01× | 0,002935 | 7,63× | **0,022181** | **5,17×** | 0,017143 | 6,68× | 0,013145 | 8,72× |
| `dynamic,64` | 0,004761 | 4,70× | 0,004000 | 5,60× | 0,003130 | 7,15× | 0,022866 | 5,01× | 0,017385 | 6,59× | 0,013926 | 8,23× |
| `guided,1` | 0,005610 | 3,99× | 0,003980 | 5,62× | 0,003521 | 6,36× | 0,026688 | 4,29× | 0,023863 | 4,80× | 0,016235 | 7,06× |
| `guided,8` | 0,005653 | 3,96× | 0,004140 | 5,41× | 0,003988 | 5,61× | 0,026953 | 4,25× | 0,022269 | 5,14× | 0,018838 | 6,08× |

**Análisis sobre CPU híbrida (`6P+4E`, `Intel Core i5-14400F` bajo WSL2):** En `medium 16T`, `schedule(static)` por bloques contiguos queda atrapado en **`5,14×`** (`0,02227 s`), y `guided` en **`6,08–7,06×`** porque sus bloques iniciales grandes dejan retrasados a los hilos en E-cores al final del bucle. Inclusivo `static,1` (`7,91×`) asigna igual número de filas a cada P-core que a cada E-core, haciendo esperar al conjunto al ritmo del E-core más lento. En cambio, **`schedule(dynamic, 4..16)`** alcanza **`9,58–9,63×`** en `medium 16T` (y **`8,26–8,89×`** en `base 16T`), manteniendo a los P-cores consumiendo más lotes de trabajo que los E-cores. Además, al observar `T_PROC` global en `base 16T`, **`dynamic,16`** logra el mejor tiempo absoluto (**`0,011297 s`, `5,13×`**) frente a `dynamic,1` (`0,015657 s`, penalizado por contención de cola atómica en lotes pequeños), consolidándose como configuración óptima por defecto.

![Comparativa de planificadores OpenMP en Hipatia View (PC-Lab)](../../benchmarks/results/plots/b2_view_schedules_boxplot.png)

---

### 1.2 `Hipatia Rad`: Coordinación `OpenMP + OpenBLAS 1T` Sin Sobresuscripción

En [`cpp/src/rad/hipatia_rad.cpp`](../../cpp/src/rad/hipatia_rad.cpp) y [`cpp/include/hipatia_rad.h`](../../cpp/include/hipatia_rad.h) se paralelizan las 5 etapas evitando el conflicto multihilo con OpenBLAS:

- **Control explícito anti-sobresuscripción (`OPENBLAS_NUM_THREADS=1`):** Se fuerza `openblas_set_num_threads(1)` al entrar en `hipatia_rad_run`. Solo en la factorización LU densa aislada `LAPACKE_dgetrf` ($N \times N$) cuando `n >= 1024` y `n_threads > 1` se habilita temporalmente `openblas_set_num_threads(n_threads)` (restaurando `1` inmediatamente antes de entrar en la región paralela de resolución).
- **`beam_irradiance`:** *First-touch* paralelo y cálculo por filas `[0..N)`.
- **`diffuse_irradiance` (Isótropo y Anisótropo Perez):** En modo Perez, cada hilo usa su máscara local `patch_need_occ[P]`, el cómputo de luminancias de Perez es paralelo, la acumulación de `norm_sum` se realiza en acumuladores privados combinados **en orden estricto de `tid`** (`0..n_threads-1`) para determinismo total, y el producto $(N \times P) \cdot (P \times K_{\text{act}})$ se reparte con `schedule(dynamic, 1)` por bloques de `64` celdas ejecutando `cblas_dgemm` monohilo (`1T`).
- **`reflected_irradiance` y `epilogue` fusionado:** Ensamblaje paralelo de $A_{\text{col}}$, LU única $O(N^3)$, resolución multi-RHS paralela por bloques de columnas (`LAPACKE_dgetrs` 1T) + multiplicación paralela de filas `VF` (`cblas_dgemm` 1T), y reducción determinista del balance energético por `tid`.

---

### 1.3 `Hipatia Thermal`: Dependencia de 100 h, Equipo Persistente y Cruce Espacial

#### Por qué está prohibido paralelizar el eje temporal (`0..8760`)
En cada paso horario `step = 0..8760`, la convolución CTF acumula `h = min(step, n_roots)` estados previos (`n_roots = 19`, historial `n_coeff = 100 h`) y el predictor de arranque del punto fijo usa $2 T_{\text{step}-1} - T_{\text{step}-2}$. Esta dependencia *loop-carried* prohíbe paralelizar el eje temporal, restringiendo OpenMP exclusivamente al **eje espacial $N_{\text{th}}$**.

#### Diseño de mínima sincronización
En [`cpp/src/thermal/hipatia_thermal.cpp`](../../cpp/src/thermal/hipatia_thermal.cpp):
1. **Equipo `#pragma omp parallel` persistente anual:** Un único equipo para los `8.761` pasos, suprimiendo ~`30.000` aperturas/cierres de regiones paralelas.
2. **Doble búfer `alignas(64)` libre de *false sharing*:** Banderas por hilo `ThermalThreadFlags` (`sizeof == 64`) alternadas por bit de paridad (`sync_gen ^= 1`).
3. **Partición cerrada por componentes conexas BFS (`all_slices_closed`):** Cuando todos los rangos `[jb, je)` quedan alineados con fronteras de componentes conexas de la matriz térmica `FF`, cada hilo resuelve el sistema lineal `FF` localmente sin barreras intermedias, bajando de **3 a 1 barrera por iteración** (`~29.190` barreras anuales totales).
4. **Control `std::isfinite` en registros** sin barrido final adicional.

#### Experimento 2: Cruce espacial (`N_th = 61..3.050`) en `i5-14400F` (`b2_thermal_crossover_raw.csv`)

Con `spatial_threshold = 1` forzado para `1T..16T`, se midió exactamente a partir de qué tamaño espacial el paralelismo supera el coste de las barreras anuales, además del comportamiento con `spatial_threshold = 0` (`num_threads=16` explícito en Exp 2 frente a `num_threads=0` en producción `Exp 3`):

| Escala ($N_{\text{th}}$) | `1T` `T_PROC` (s) | `2T` ($S_2$) | `4T` ($S_4$) | `6T` ($S_6$) | `8T` ($S_8$) | **`10T` físicos ($S_{10}$)** | `12T` ($S_{12}$) | `14T` ($S_{14}$) | `16T` ($S_{16}$) | **Producción `AUTO` (`num_threads=0`, Exp 3 iso/aniso)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (`61`, 1×) | 0,0541 | 0,0817 (`0,66×`) | 0,1141 (`0,47×`) | 0,1386 (`0,39×`) | 0,1499 (`0,36×`) | 0,1722 (`0,31×`) | 0,1914 (`0,28×`) | 0,2048 (`0,26×`) | 0,2501 (`0,22×`) | **`0,0553 s (0,96×)` / `0,0533 s (1,00×)`** *(1T)* |
| `2x` (`122`) | 0,1091 | 0,1121 (`0,97×`) | 0,1448 (`0,75×`) | 0,1753 (`0,62×`) | 0,1826 (`0,60×`) | 0,2081 (`0,52×`) | 0,2121 (`0,51×`) | 0,2113 (`0,52×`) | 0,2510 (`0,43×`) | — |
| `3x` (`183`) | 0,1621 | 0,1522 (`1,06×`) | 0,1602 (`1,01×`) | 0,1892 (`0,86×`) | 0,2126 (`0,76×`) | 0,1980 (`0,82×`) | 0,2233 (`0,73×`) | 0,2491 (`0,65×`) | 0,2983 (`0,54×`) | — |
| `4x` (`244`) | 0,2165 | 0,1735 (`1,25×`) | 0,1723 (`1,26×`) | 0,1924 (`1,12×`) | 0,2213 (`0,98×`) | 0,2270 (`0,95×`) | 0,2325 (`0,93×`) | 0,2482 (`0,87×`) | 0,3062 (`0,71×`) | — |
| `medium` (`305`, 5×) | 0,2771 | 0,2263 (`1,22×`) | **0,2193 (`1,26×`)** | 0,2313 (`1,20×`) | 0,2564 (`1,08×`) | 0,2606 (`1,06×`) | 0,2668 (`1,04×`) | 0,2863 (`0,97×`) | 0,3453 (`0,80×`) | **`0,2009 s (1,45×)` / `0,2260 s (1,23×)`** *(4T)* |
| `large` (`1.220`, 20×) | 1,2119 | 0,7788 (`1,56×`) | 0,5190 (`2,34×`) | 0,5133 (`2,36×`) | 0,5224 (`2,32×`) | **0,5126 (`2,36×`)** | 0,5288 (`2,29×`) | 0,5655 (`2,14×`) | 0,7921 (`1,53×`) | **`0,4992 s (2,61×)` / `0,5014 s (2,65×)`** *(10T)* |
| `xlarge` (`3.050`, 50×) | 3,1822 | 1,9616 (`1,62×`) | 1,3149 (`2,42×`) | **1,1867 (`2,68×`)** | 1,2532 (`2,54×`) | 1,2044 (`2,64×`) | 1,2069 (`2,64×`) | 1,3366 (`2,38×`) | 1,6208 (`1,96×`) | **`1,1864 s (2,63×)` / `1,1471 s (2,73×)`** *(10T)* |

**Interpretación técnica:**
- En `base` (`61` celdas), `1T` tarda apenas `0,054 s` (~`1,85 µs`/iteración): paralelizarla a `16T` hunde el rendimiento a **`0,22×`** (`0,250 s`, `4,6×` más lento). El cruce empírico (`S_N > 1,0`) aparece entre `183` (`2T: 1,06×`) y `244` (`4T: 1,26×`, `6T: 1,12×`), validando **`kDefaultThermalSpatialThreshold = 256`**.
- En `medium`..`xlarge`, al saturar los `16` hilos lógicos (`14T–16T`), los hilos SMT compartidos y los E-cores más lentos retrasan las barreras globales `Convergence` (`16T` cae a `0,80×` en `medium`, `1,53×` en `large` y `1,33–2,09×` en `xlarge`). Por ello, el modo automático de producción (`num_threads == 0`) aplica `min(n_cells / 64, detect_physical_cores())` (`4T` en `medium` y `10T` en `large`/`xlarge` en cada nodo `i5-14400F` del clúster WSL2), logrando **`2,61–2,65×` en `large` y `2,63–2,73×` en `xlarge`** sin intervención manual. *(Nota: en la gráfica siguiente, la línea negra de Exp 2 representa `spatial_threshold = 0` pasando explícitamente `num_threads = 16`, por lo que en `N_th = 305` coincide con `16T`, mientras que en producción `num_threads = 0` limita a `4T` logrando `1,23–1,45×`).*

![Cruce Espacial Térmico y Escalabilidad de Gustafson (PC-Lab)](../../benchmarks/results/plots/b2_thermal_crossover_gustafson.png)

---

## 2. Justificación Formal de Rediseños Algorítmicos y de Concurrencia

1. **Bloques deterministas `32×32` + `schedule(dynamic, 16)` en `Hipatia View`:**
   - **Qué cambia:** Reemplaza `schedule(static)` por `schedule(dynamic, 16)` en `ray_tracing` y particiona `obstacles_precalculation` en bloques `32×32` por fila sin bloqueos.
   - **Equivalencia e impacto `19/19`:** El orden creciente de `obs_idx` es idéntico al secuencial; paridad bit-a-bit **`0,0` exacta** entre `1T` y `16T` en `static`, `dynamic,16` y `guided,1` (`test_view_sanitize` + Control 5/7 `B2.2`).
   - **Ganancia:** Acelera `ray_tracing` en `medium 16T` de `5,14×` (`static`) a **`9,58×`** (`dynamic,16`), y `T_PROC` en `View xlarge` alcanza **`4,79×`** (`4,4642 s` $\rightarrow$ `0,9311 s`, `ray_tracing` `9,62×`).
2. **Coordinación `OpenMP + OpenBLAS 1T` y reducciones por `tid` en `Hipatia Rad`:**
   - **Qué cambia:** Desactiva el multihilo interno de OpenBLAS en regiones OpenMP (`openblas_set_num_threads(1)`), acumula `norm_sum` (Perez) y el balance horario en buffers privados reducidos por `tid` creciente y reparte `cblas_dgemm` en bloques dinámicos de `64` celdas.
   - **Equivalencia e impacto `19/19`:** Cero carreras de datos y determinismo absoluto entre ejecuciones (`1T vs 16T = 0,00e+00`, `16T_A vs 16T_B = 0,0e+00` en `B2.2`).
   - **Ganancia:** Evita la sobresuscripción $N^2$ y escala `Rad xlarge` hasta **`4,25×` (`iso 12T`: `50,16 s` $\rightarrow$ `11,80 s`)** y **`4,06×` (`aniso 12T`: `81,23 s` $\rightarrow$ `20,01 s`)**.
3. **Equipo anual persistente, corte por componentes conexas y `detect_physical_cores()` en `Hipatia Thermal`:**
   - **Qué cambia:** Equipo `#pragma omp parallel` persistente anual con doble búfer `alignas(64)`, partición cerrada por componentes conexas (`1` barrera/iteración), umbral espacial `256` y tope automático de hilos basado en detección híbrida real de núcleos físicos (`detect_physical_cores()`).
   - **Equivalencia e impacto `19/19`:** Mantiene inalterado el eje temporal y la parentización IEEE-754 FP64: `1T vs 16T = 0,00e+00`, `16T_A vs 16T_B = 0,0e+00`, `0` diferencias en `number_iterations` y error macro **`4,77e-12` / `5,51e-12`** frente a `atol = 1e-8`.
   - **Ganancia:** Protege `base` (`0,053–0,055 s`, sin degradación `0,22×`) y logra **`2,61–2,73×` en `AUTO`** (`10T` físicos) en `large` y `xlarge`.

---

## 3. Validación de 7 Controles (`19/19` hasta `xlarge`) y Estudio 2D Amdahl × Gustafson

### 3.1 Panel Independiente [`check_control.sh --full`](../../check_control.sh) (**`7 OK | 0 FALLOS`**)

Se amplió el panel de autoevaluación de `6` a **`7` controles**, incorporando el **Control 5/7 de Paralelización OpenMP (`B2.1..B2.5`)**:
- **B2.1 (Binaria y estática):** Enlace real de `libhipatia_cpp.so` con `libgomp` (`GOMP_parallel`, `omp_get_max_threads`), presencia de `schedule(static/dynamic/guided)` en `View`, `openblas_set_num_threads(1)` en `Rad`, `spatial_threshold` en `Thermal` y ausencia verificada de `#pragma omp` sobre el bucle temporal `step`.
- **B2.2 (Invarianza `1T vs 16T` y repetibilidad `16T_A == 16T_B` anti-*data-race*):** `View` (3 políticas) `diff = 0,0`; `Rad` (`anisotropic` Perez) `1T vs 16T = 0,00e+00`, `rep = 0,0e+00`; `Thermal` (`medium`, $N_{\text{th}}=305 \ge 256$) `1T vs 16T = 0,00e+00`, `rep = 0,0e+00`.
- **B2.3 (Umbral espacial `Thermal`):** `base (AUTO/1T) = 1,02` (`0,0550 s / 0,0540 s`), `large (1T/AUTO) = 2,39×` (`1,2451 s -> 0,5214 s`).
- **B2.4 (*Speedup* `T_PROC` `large` `1T vs 16T`):** `View = 4,95×` (`1,097 s -> 0,222 s`), `Rad (aniso) = 3,87×` (`18,633 s -> 4,819 s`), `Thermal (large AUTO) = 2,39×`.
- **B2.5 + Control 6/7 (Validador Oficial `practice.run_practice`, `0` `NaN`/`Inf`):**

| Escala | Cielo / Hilos | Estado Validador Oficial | Tiempo Wall (`check_control`) | `err_view` | `err_rad` | `err_th` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base` | `anisotropic` (`OMP_NUM_THREADS=1`) | **19/19 [OK]** | 7,49 s | `1,00e-04` | `2,26e-01` | `5,51e-12` |
| `base` | `isotropic` (`16T` / `AUTO`) | **19/19 [OK]** | 6,53 s | `1,00e-04` | `2,20e-01` | `4,77e-12` |
| `base` | `anisotropic` (`16T` / `AUTO`) | **19/19 [OK]** | 7,11 s | `1,00e-04` | `2,26e-01` | `5,51e-12` |
| `medium` | `isotropic` (`16T` / `AUTO`) | **19/19 [OK]** | 8,36 s | `2,22e-16` | `2,00e-01` | `4,77e-12` |
| `medium` | `anisotropic` (`16T` / `AUTO`) | **19/19 [OK]** | 8,95 s | `2,22e-16` | `2,11e-01` | `5,51e-12` |
| `large` | `isotropic` (`16T` / `AUTO`) | **19/19 [OK]** | 20,34 s | `2,78e-16` | `2,37e-01` | `4,77e-12` |
| `large` | `anisotropic` (`16T` / `AUTO`) | **19/19 [OK]** | 21,45 s | `2,78e-16` | `1,95e-01` | `5,51e-12` |
| **`xlarge`** | **`isotropic` (`16T` / `AUTO`)** | **19/19 [OK]** | **68,41 s** | `2,78e-16` | `2,27e-01` | `4,77e-12` |
| **`xlarge`** | **`anisotropic` (`16T` / `AUTO`)** | **19/19 [OK]** | **77,70 s** | `2,78e-16` | `2,33e-01` | `5,51e-12` |

*(Además: `ASAN/UBSAN/LSAN` superados con `0` fugas y `0` errores en los 3 binarios `test_{view,rad,thermal}_sanitize`)*

---

### 3.2 Escalabilidad Fuerte (Amdahl) y por Tamaño (Gustafson) en `PC-Lab` (`i5-14400F`)

Todas las mediciones proceden de [`benchmarks/measure_openmp_b2.py`](../../benchmarks/measure_openmp_b2.py) (`1` *warm-up* descartado + **`5` repeticiones**, medianas de [`b2_strong_gustafson_raw.csv`](../../benchmarks/results/b2_strong_gustafson_raw.csv) y [`b2_openmp_cpu_results.json`](../../benchmarks/results/b2_openmp_cpu_results.json)), comparando $G_{\text{lang}} = T_{\text{Py}} / T_{\text{C++}(1)}$ **sobre la misma CPU `Intel Core i5-14400F`** y separándolo estrictamente de $S_N = T_{\text{C++}(1)} / T_{\text{C++}(N)}$, $E_N = S_N / N$ y $P = \frac{1 - 1/S_N}{1 - 1/N}$:

#### A. Escalabilidad Fuerte (Ley de Amdahl) — Escalas Mayores (`large` y `xlarge`)

| Submodelo (Escala) | $G_{\text{lang}}$ `PROC` / `TOT` *(misma CPU)* | Hilos ($N$) | `T_pack` (s) | `T_PROC` (s) | $S_N^{\text{proc}}$ | $E_N^{\text{proc}}$ | Fracción $P$ | `T_total` (s) | $S_N^{\text{total}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`View`** (`xlarge`, $N=11.328, P=21.242$) | `20,64×` / `14,79×` (`base`) | **1** | 1,2001 | 4,4642 | 1,00× | 1,00 | — | 5,7028 | 1,00× |
| | `15,46×` / `12,06×` (`med`) | **2** | 1,1826 | 2,5517 | 1,75× | 0,87 | 0,857 | 3,7803 | 1,51× |
| | | **4** | 1,1392 | 1,4567 | 3,06× | 0,77 | 0,898 | 2,5932 | 2,20× |
| | | **6** *(P-cores)* | 1,0939 | 1,1665 | 3,83× | 0,64 | 0,886 | 2,2703 | 2,51× |
| | | **10** *(físicos)* | 1,0795 | 1,0174 | 4,39× | 0,44 | 0,858 | 2,0950 | 2,72× |
| | | **12** | 1,0530 | 0,9623 | 4,64× | 0,39 | 0,856 | 2,0111 | 2,84× |
| | | **14** | 1,0694 | 0,9541 | 4,68× | 0,33 | 0,847 | 2,0242 | 2,82× |
| | | **16** *(lógicos)* | 1,0398 | **0,9311** | **4,79×** | 0,30 | 0,844 | **1,9707** | **2,89×** |
| **`Rad` Isótropo** (`xlarge`, $N=11.328$) | `1,80×` / `1,78×` (`base`) | **1** | 0,0340 | 50,1637 | 1,00× | 1,00 | — | 50,2079 | 1,00× |
| | `1,82×` / `1,82×` (`med`) | **6** *(P-cores)* | 0,0367 | 13,2844 | 3,78× | 0,63 | 0,882 | 13,3281 | 3,77× |
| | *(pico `large`: `4,02×` a `14T`)* | **10** *(físicos)* | 0,0366 | 12,3032 | 4,08× | 0,41 | 0,839 | 12,3509 | 4,07× |
| | | **12** | 0,0371 | **11,7979** | **4,25×** | 0,35 | 0,834 | **11,8468** | **4,24×** |
| | | **16** *(lógicos)* | 0,0371 | 12,8297 | 3,91× | 0,24 | 0,794 | 12,8766 | 3,90× |
| **`Rad` Anisótropo** (`xlarge`, $N=11.328$) | `2,88×` / `2,86×` (`base`) | **1** | 0,0322 | 81,2272 | 1,00× | 1,00 | — | 81,2655 | 1,00× |
| | `2,90×` / `2,89×` (`med`) | **6** *(P-cores)* | 0,0354 | 21,0640 | 3,86× | 0,64 | 0,889 | 21,1076 | 3,85× |
| | *(pico `large`: `3,87×` a `10T`)* | **10** *(físicos)* | 0,0359 | 20,5795 | 3,95× | 0,39 | 0,830 | 20,6260 | 3,94× |
| | | **12** | 0,0364 | **20,0109** | **4,06×** | 0,34 | 0,822 | **20,0574** | **4,05×** |
| | | **16** *(lógicos)* | 0,0368 | 21,9114 | 3,71× | 0,23 | 0,779 | 21,9593 | 3,70× |
| **`Thermal` Isótropo** (`xlarge`, $N_{\text{th}}=3.050$) | `21,97×` / `21,62×` (`base`) | **1** | 0,0002 | 3,1229 | 1,00× | 1,00 | — | 3,1624 | 1,00× |
| | `2,69×` / `2,66×` (`xlarge`) | **2** | 0,0002 | 1,9480 | 1,60× | 0,80 | 0,752 | 1,9680 | 1,61× |
| | | **4** | 0,0002 | 1,3474 | 2,32× | 0,58 | 0,758 | 1,3653 | 2,32× |
| | | **6** *(P-cores)* | 0,0002 | 1,1747 | 2,66× | 0,44 | 0,749 | 1,1918 | 2,65× |
| | | **10** *(físicos)* | 0,0002 | 1,1313 | **2,76×** | 0,28 | 0,709 | 1,1487 | **2,75×** |
| | | **12** | 0,0002 | **1,1309** | **2,76×** | 0,23 | 0,696 | **1,1485** | **2,75×** |
| | | **16** *(lógicos)* | 0,0002 | 1,4957 | 2,09× | 0,13 | 0,556 | 1,5184 | 2,08× |
| | | **`AUTO`** (`num_threads=0`) | 0,0002 | **1,1864** | **2,63×** | — | — | **1,2050** | **2,62×** |
| **`Thermal` Anisótropo** (`xlarge`, $N_{\text{th}}=3.050$) | `22,24×` / `21,88×` (`base`) | **1** | 0,0002 | 3,1370 | 1,00× | 1,00 | — | 3,1753 | 1,00× |
| | `2,58×` / `2,55×` (`xlarge`) | **6** *(máx.)* | 0,0002 | **1,0739** | **2,92×** | 0,49 | **0,789** | **1,0909** | **2,91×** |
| | | **10** *(físicos)* | 0,0002 | 1,1358 | 2,76× | 0,28 | 0,709 | 1,1532 | 2,75× |
| | | **16** *(lógicos)* | 0,0002 | 2,3592 | 1,33× | 0,08 | 0,265 | 2,3764 | 1,34× |
| | | **`AUTO`** (`num_threads=0`) | 0,0002 | **1,1471** | **2,73×** | — | — | **1,1645** | **2,73×** |

#### B. Escalabilidad por Tamaño (Ley de Gustafson) — Evolución Completa `base` $\rightarrow$ `medium` $\rightarrow$ `large` $\rightarrow$ `xlarge`

| Submodelo | `base` `1T` $\rightarrow$ `6T` / `10T` / `16T` | `medium` `1T` $\rightarrow$ `6T` / `10T` / `16T` | `large` `1T` $\rightarrow$ `6T` / `10T` / `16T` | **`xlarge` `1T` $\rightarrow$ `6T` / `10T` / `16T` (`AUTO`)** |
| :--- | :--- | :--- | :--- | :--- |
| `View` (`T_PROC`) | `0,0568s` $\rightarrow$ `4,06×` / `4,30×` / `3,39×` (`14T: 4,80×`) | `0,2451s` $\rightarrow$ `3,85×` / `4,02×` / `4,32×` (`12T: 4,59×`) | `1,0031s` $\rightarrow$ `3,85×` / `4,44×` / `4,02×` (`12-14T: 4,70×`) | **`4,4642s` $\rightarrow$ `3,83×` / `4,39×` / `4,79×` ($E_{16}=0,30$)** |
| `Rad Iso` (`T_PROC`) | `0,9013s` $\rightarrow$ `3,11×` / `2,76×` / `2,67×` (`8T: 3,15×`) | `2,9732s` $\rightarrow$ `3,47×` / `3,45×` / `3,45×` (`12T: 3,66×`) | `11,3950s` $\rightarrow$ `3,87×` / `3,83×` / `3,51×` (`14T: 4,02×`) | **`50,1637s` $\rightarrow$ `3,78×` / `4,08×` / `3,91×` (`12T: 4,25×`)** |
| `Rad Aniso` (`T_PROC`) | `1,3992s` $\rightarrow$ `3,04×` / `3,09×` / `2,65×` (`8T: 3,13×`) | `4,8620s` $\rightarrow$ `3,70×` / `3,65×` / `3,38×` (`12T: 3,74×`) | `18,6931s` $\rightarrow$ `3,71×` / `3,87×` / `3,73×` | **`81,2272s` $\rightarrow$ `3,86×` / `3,95×` / `3,71×` (`12T: 4,06×`)** |
| `Thermal Iso` (`T_PROC`) | `0,0531s` $\rightarrow$ `0,96×` / `0,90×` / `0,98×` (**`AUTO: 0,96×`**) | `0,2905s` $\rightarrow$ `1,34×` / `1,15×` / `0,87×` (**`AUTO: 1,45×`**) | `1,3030s` $\rightarrow$ `2,75×` / `2,62×` / `2,08×` (**`AUTO: 2,61×`**) | **`3,1229s` $\rightarrow$ `2,66×` / `2,76×` / `2,09×` (`AUTO: 2,63×`)** |
| `Thermal Aniso` (`T_PROC`) | `0,0532s` $\rightarrow$ `1,00×` / `1,00×` / `1,00×` (**`AUTO: 1,00×`**) | `0,2775s` $\rightarrow$ `1,23×` / `1,06×` / `0,91×` (**`AUTO: 1,23×`**) | `1,3288s` $\rightarrow$ `2,72×` / `2,57×` / `2,11×` (**`AUTO: 2,65×`**) | **`3,1370s` $\rightarrow$ `2,92×` / `2,76×` / `1,33×` (`AUTO: 2,73×`)** |

#### C. Diagnóstico de Cuellos de Botella por Subetapa (`b2_stage_breakdown_amdahl.png`)

- **En `Hipatia View` (`large` y `xlarge`):** Todas las subetapas nativas escalan con holgura hasta `14T–16T` (en `xlarge`: `obstacles` `1,2575 s` $\rightarrow$ `0,3063 s` [`4,11×`]; `ray_tracing` `2,0021 s` $\rightarrow$ `0,2082 s` [`9,62×`]; `vf+weights` `0,9576 s` $\rightarrow$ `0,2473 s` [`3,87×`]). Sin embargo, el desempaquetado secuencial Python `T_pack` (`1,0398–1,2001 s` en `xlarge`, `0,2353–0,2707 s` en `large`) pasa del **`21,0 %`** de `T_total` en `1T` al **`52,8 %` en `16T`** (`53,9 %` en `large 12T`), fijando el techo de Amdahl de `T_total` en **`2,89×`** frente al **`4,79×`** de `T_PROC`.
- **En `Hipatia Rad` (`large` y `xlarge`):** `T_pack` es despreciable (`0,032–0,037 s`, `< 0,3 %` en `xlarge`), por lo que $S_N^{\text{total}} \approx S_N^{\text{proc}}$. El punto óptimo se sitúa entre **`10T` y `12T`** (`4,06–4,25×` en `xlarge`): `beam` (`1,21 s` $\rightarrow$ `0,21 s`) y `diffuse Perez` (`32,12 s` $\rightarrow$ `8,48 s` a `10T`) escalan limpiamente, mientras `reflected_solve` satura el ancho de banda DRAM dual-channel DDR4 en torno a **`~7,4–7,8 s`** (`xlarge`) / **`~2,05–2,13 s`** (`large`) a partir de `6T–10T`, y `LAPACKE_dgetrf` (`Refl LU`) empeora al pasar de `12T` (`3,71–3,74 s`) a `16T` (`4,40–4,77 s`) por contención SMT/E-cores en OpenBLAS.
- **En `Hipatia Thermal` (`xlarge`):** El cómputo útil escala bien de `1T` a `10T–12T` (`convolution` `0,98–1,00 s` $\rightarrow$ `0,22–0,26 s`, `longwave` `1,37–1,41 s` $\rightarrow$ `0,26–0,30 s`, `surface_balance` `0,24–0,25 s` $\rightarrow$ `0,042–0,050 s`), pero la fase de sincronización **`convergence`** crece de `0,35 s` (`1T`) a `0,54–0,64 s` (`10T–12T`) y a `16T` las barreras sufren contención extrema (en `aniso xlarge 16T`, `longwave` salta de `0,30 s` a `1,32 s` y `convergence` a `0,73 s`, cayendo el speedup a `1,33×`). Esto demuestra tanto la necesidad de limitar `AUTO` a núcleos físicos reales (`10T` por nodo `i5-14400F`) como la motivación del **Bloque 3 (solapamiento concurrente `Rama 1 View+Rad || Rama 2 Thermal` con MPI + OpenMP sin sobresuscripción)**.

![Escalabilidad Fuerte (Amdahl) en CPU — Boxplots (PC-Lab)](../../benchmarks/results/plots/b2_strong_scaling_speedup_boxplots.png)

![Desglose de Subetapas y Cuellos de Botella (Amdahl) (PC-Lab)](../../benchmarks/results/plots/b2_stage_breakdown_amdahl.png)
