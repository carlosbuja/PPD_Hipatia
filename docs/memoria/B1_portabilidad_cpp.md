# B1 — Portabilidad y Optimización Secuencial en C++17 (Memoria Plana 1D)

> [!NOTE]
> Documento vivo del **Bloque 1 (2,50 pts, mín. 1,25)**. Se actualiza de forma incremental al cerrar cada hito: Hito 1.1 (`Hipatia View`), Hito 1.2 (`Hipatia Rad`), Hito 1.3 (`Hipatia Thermal`).

---

## 1. Diseño de Memoria Plana 1D y Contratos ABI (`cpp/include/`)

- **Layout:** Vectores contiguos 1D *row-major* (`idx = static_cast<size_t>(i) * cols + static_cast<size_t>(j)`) y estructuras **CSR (*Compressed Sparse Row*)** para colecciones de cardinalidad variable (vértices de superficies, vértices de celdas y triángulos de celdas).
- **Cero literales:** Sin constantes `1416`, `2282`, `4652`, `9362`, `21242`, `61`, `305`, `1220`, `3050` ni `8760` fijas en C/C++. Toda reserva e indexación deriva dinámicamente de los argumentos recibidos en tiempo de ejecución.
- **Precisión numérica:** `double` (FP64) obligatorio en cálculos geométricos críticos, acumuladores de balance y en todo `Thermal` (`atol=1e-8`); almacenamiento mixto `double`/`float` en salidas de `View` (`transmissivity_patches` y `view_factors` en FP32 idénticos al oráculo Python).
- **Contratos ABI C puros (`extern "C"`):**
  - [`cpp/include/hipatia_flat_types.h`](file:///home/pc-home/hipatia-ppd/cpp/include/hipatia_flat_types.h): Define la enumeración `HipatiaViewLabel` para codificar en enteros `int32_t` sin objetos Python las etiquetas de visibilidad por parche: `HIPATIA_LABEL_SELF = -1`, `HIPATIA_LABEL_SKY = -2`, `HIPATIA_LABEL_SINK = -3`, `HIPATIA_LABEL_NONE = -4` (los valores `>= 0` identifican el índice plano de la celda obstáculo impactada).
  - [`cpp/include/hipatia_view.h`](file:///home/pc-home/hipatia-ppd/cpp/include/hipatia_view.h):
    - `HipatiaViewInput`: Agrupa dimensiones dinámicas (`n_surfaces`, `n_cells`, `n_bands`, `band_growth`), parámetros físicos/tolerancias (`max_distance`, `dist_tol`, `vf_limit`, `verbose`) y punteros `const` a buffers planos 1D/CSR de superficies y celdas.
    - `HipatiaViewOutput`: Recibe punteros a buffers NumPy pre-alojados en Python ([`practice/student/geometry_model.py`](file:///home/pc-home/hipatia-ppd/practice/student/geometry_model.py)) para escritura directa *zero-copy* desde C++, además del campo escalar `double proc_time_seconds` cronometrado internamente con `std::chrono::steady_clock`.
    - Funciones ABI exportadas: `size_t hipatia_view_patch_count(size_t n_bands, size_t band_growth)` e `int hipatia_view_run(const HipatiaViewInput* in, HipatiaViewOutput* out)` (devuelve `0` en éxito o códigos negativos `-1..-9` ante violaciones de contrato ABI).

### Tabla de Tensores Planos 1D y CSR

Sea $S = \text{n\_surfaces}$, $N = \text{n\_cells}$, $P = \text{n\_patches}$, $V_s = \text{surf\_vert\_offsets}[S]$ (vértices de superficies), $V_c = \text{cell\_vert\_offsets}[N]$ (vértices de perímetro de celdas) y $T_{\text{tri}} = \text{cell\_tri\_offsets}[N]$ (triángulos totales de celdas). En escala `base`: $S=62$, $N=1.416$, $P=2.282$, $V_s=248$, $V_c=5.752$, $T_{\text{tri}}=2.920$; en `medium`: $S=62$, $N=2.832$, $P=4.652$.

| Módulo | Sentido | Tensor / Campo ABI | Dimensiones Dinámicas | Tipo C | Rol y Justificación de Precisión |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `View` | Entrada | `surf_centroids` | $S \times 3$ | `const double*` | Centroides de superficies; FP64 por distancia al plano (`kPlaneTol = 1e-5`). |
| `View` | Entrada | `surf_normals` | $S \times 3$ | `const double*` | Normales unitarias de superficie; FP64 para proyecciones y `dot < -0.99`. |
| `View` | Entrada | `surf_azimuth` | $S$ | `const double*` | Acimut de superficie (rad); FP64 crítico junto a `py_fmod`. |
| `View` | Entrada | `surf_zenith` | $S$ | `const double*` | Cenit normal $\theta_n$ (rad); FP64 obligatorio por amplificación de $\tan(\theta_n)$ en muros verticales. |
| `View` | Entrada | `surf_vert_offsets` | $S + 1$ | `const size_t*` | Offsets CSR de vértices por superficie (`surf_vert_offsets[S] = V_s`). |
| `View` | Entrada | `surf_verts` | $V_s \times 3$ | `const double*` | Vértices 3D de contorno por superficie en CSR sin padding (FP64). |
| `View` | Entrada | `cell_surface` | $N$ | `const int32_t*` | Índice de superficie padre $[0, S-1]$ para cada celda. |
| `View` | Entrada | `cell_centroids` | $N \times 3$ | `const double*` | Centros de gravedad de celdas (`center_of_gravity`); FP64 como origen de rayos. |
| `View` | Entrada | `cell_normals` | $N \times 3$ | `const double*` | Normales de celda; FP64 para productos escalares y pesos de cielo. |
| `View` | Entrada | `cell_tau` | $N$ | `const double*` | Transmisividad de onda corta por celda; FP64 en productos de cruce. |
| `View` | Entrada | `cell_vert_offsets` | $N + 1$ | `const size_t*` | Offsets CSR de vértices por celda (`cell_vert_offsets[N] = V_c`). |
| `View` | Entrada | `cell_verts` | $V_c \times 3$ | `const double*` | Coordenadas de perímetro (`perimeter_polygon.coordinates`); FP64 para `wn_pnpoly` y ventanas. |
| `View` | Entrada | `cell_tri_offsets` | $N + 1$ | `const size_t*` | Offsets CSR de triángulos por celda (`cell_tri_offsets[N] = T_tri`). |
| `View` | Entrada | `cell_tris` | $T_{\text{tri}} \times 3 \times 3$ | `const double*` | Coordenadas $(A, B, C)$ de cada triángulo CSR; FP64 por `kTriDistEps=1e-12` y `kTriEdgeTol=1e-7`. |
| `View` | Salida | `patch_data` | $P \times 4$ | `double*` | `[Patch_ID, Phi, Beta, AF_patch]`; FP64 para ángulos exactos consumidos por `Rad`. |
| `View` | Salida | `a_all` | $P \times 3$ | `double*` | Vectores dirección unitarios `[East, North, Up]` de los parches en FP64. |
| `View` | Salida | `cosine_zenith_patches` | $P$ | `double*` | $\sin(\beta)$ por parche en FP64. |
| `View` | Salida | `is_shared_wall` | $N$ | `uint8_t*` | Indicador booleano `0`/`1` de celda en muro compartido (`F1`). |
| `View` | Salida | `viewed_labels` | $N \times P$ | `int32_t*` | Etiquetas codificadas (`HipatiaViewLabel` o índice `0..N-1`) *row-major* `c * P + p`. |
| `View` | Salida | `transmissivity_patches` | $N \times P$ | `float*` | Transmisividad acumulada por rayo; FP32 como Python con multiplicación previa en `double`. |
| `View` | Salida | `weights_sky_patches` | $(P / 2) \times N$ | `double*` | Pesos sólido $\times \cos\theta$ (`sky_idx * N + c`); FP64 estricto (`atol=1e-8`, `rtol=1e-9`). |
| `View` | Salida | `view_factors` | $N \times (N + 2)$ | `float*` | Matriz densa de factores de vista (`[0..N-1]`, `Sink`, `Sky`); FP32 acumulado en `double`. |
| `Rad` | — | *(Por completar en Hito 1.2)* | — | — | — |
| `Thermal` | — | *(Por completar en Hito 1.3)* | — | `double` | Obligatorio por `atol=1e-8` |

---

## 2. Hito 1.1 — `Hipatia View` (Secuencial C++17)

- **Funciones portadas en [`cpp/src/view/hipatia_view.cpp`](file:///home/pc-home/hipatia-ppd/cpp/src/view/hipatia_view.cpp):** `create_patches`, `prepare_cells`, `obstacles_precalculation`, `ray_tracing`, `calculate_weights_sky_patches` y `calculate_view_factors`.
- **Puente Python `ctypes`:** [`practice/student/geometry_model.py`](file:///home/pc-home/hipatia-ppd/practice/student/geometry_model.py) empaqueta las entradas en arrays CSR contiguos (`T_pack_in_s`), pre-aloja los 8 buffers NumPy de salida (*zero-copy*), invoca `hipatia_view_run` (`T_proc_cpp_s`) y reconstruye las vistas y `viewed_surfaces` (`T_unpack_out_s`).

### 2.1 Perfilado Python por Etapa (`base` y `medium`)

Mediciones ejecutadas mediante [`benchmarks/profile_and_snapshot_view_b1.py`](file:///home/pc-home/hipatia-ppd/benchmarks/profile_and_snapshot_view_b1.py) y almacenadas en [`benchmarks/results/b1_view_profile_python.json`](file:///home/pc-home/hipatia-ppd/benchmarks/results/b1_view_profile_python.json) (1 ejecución de *warm-up* descartada; `verbose=False` con 3 repeticiones en `base` y 2 en `medium`; más 1 ejecución de diagnóstico `verbose=True` en `base` con un sobrecoste medido de `+0,017933 s` / `+0,86 %` respecto a la mediana).

| Etapa de `Hipatia View` | `base` ($1.416 \times 2.282$) Mediana (s) | `base` (% Total) | `medium` ($2.832 \times 4.652$) Mediana (s) | `medium` (% Total) | Factor `medium / base` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `create_patches` | `0,000841` | `0,04 %` | `0,001853` | `0,03 %` | `2,20×` |
| `prepare_cells` | `0,019322` | `0,92 %` | `0,075364` | `1,12 %` | `3,90×` |
| `obstacles_precalculation` | `0,937104` | **`44,82 %`** | `1,867487` | `27,72 %` | `1,99×` |
| `ray_tracing` | `0,657251` | `31,44 %` | `2,709300` | **`40,21 %`** | `4,12×` |
| `calculate_weights_sky_patches` | `0,200641` | `9,60 %` | `1,094806` | `16,25 %` | `5,46×` |
| `calculate_view_factors` | `0,251840` | `12,05 %` | `0,988704` | `14,67 %` | `3,93×` |
| *Subtotal `weights + view_factors`* | *`0,452481`* | *`21,65 %`* | *`2,083510`* | *`30,92 %`* | *`4,60×`* |
| **Total `T_Python` (mediana)** | **`2,090629`** | **`100 %`** | **`6,737522`** | **`100 %`** | **`3,22×`** |

**Análisis del desplazamiento de cuello de botella al escalar:**
- En `base`, `obstacles_precalculation` acapara el **`44,82 %`** del tiempo total por las operaciones por celda/superficie y la ordenación en Python, seguido de `ray_tracing` (`31,44 %`) y `weights + view_factors` (`21,65 %`).
- Al duplicar el número de celdas ($N: 1.416 \rightarrow 2.832$, $\times 2{,}00$) y parches ($P: 2.282 \rightarrow 4.652$, $\times 2{,}04$) manteniendo constante el número de superficies ($S=62$), `obstacles_precalculation` solo se duplica (`1,99×`, cayendo al `27,72 %`) gracias a la poda por superficie y bola envolvente. En cambio, `ray_tracing` escala cuadráticamente con $N \times P$ ($\times 4{,}12$, pasando al **`40,21 %`**) y el bloque combinado `calculate_weights_sky_patches` + `calculate_view_factors` crece **`4,60×`** (`30,92 %` del total) al materializar y operar matrices densas $N \times P$ y $N \times (N+2)$ en Python/NumPy.

### 2.2 Compilación (`Release` y `Sanitize`), Auditoría de Contrato y ASAN/UBSAN

- **Configuración CMake ([`cpp/CMakeLists.txt`](file:///home/pc-home/hipatia-ppd/cpp/CMakeLists.txt)):** Estándar `C++17` (`CMAKE_CXX_EXTENSIONS OFF`), librería compartida `hipatia_cpp` y ejecutable independiente `test_view_sanitize` ([`cpp/tests/test_view_sanitize.cpp`](file:///home/pc-home/hipatia-ppd/cpp/tests/test_view_sanitize.cpp)).
  - **Perfil `Release` (`cpp/build/libhipatia_cpp.so`):** `-O3 -Wall -Wextra -Werror` $\rightarrow$ **0 errores, 0 warnings**.
  - **Perfil `Sanitize` (`cpp/build-sanitize/test_view_sanitize`):** `-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer` $\rightarrow$ **0 errores, 0 warnings**.
- **Auditoría de Contrato y Endurecimiento ABI:**
  - `0` tamaños literales prohibidos (`1416`, `2282`, `4652`, `9362`, `21242`, `61`, `305`, `1220`, `3050`, `8760`) en `cpp/`.
  - Rutas protegidas (`modules/`, `data/`, `practice/infrastructure/`, `practice/run_practice.py`) 100 % intactas (`git status`); cero lecturas de `data/references/` o `expected/`.
  - Endurecimiento de frontera C++/Python: comprobación explícita en [`cpp/src/view/hipatia_view.cpp`](file:///home/pc-home/hipatia-ppd/cpp/src/view/hipatia_view.cpp) de monotonicidad no decreciente en `cell_surface` (`rc = -8`, garantizando la contigüidad de grupos exigida por `F2.6`), cota superior `int32_t` para `n_cells`/`n_patches` (`rc = -9`) y relleno defensivo a `0.0` de la cola de `weights_sky_patches` si `n_sky_actual < n_sky_patches`; además, [`practice/student/geometry_model.py`](file:///home/pc-home/hipatia-ppd/practice/student/geometry_model.py) incorpora detección de fuentes modificadas por `mtime` (`_lib_needs_rebuild`) y precarga al importar el módulo (`_preload_lib`) para que ni CMake ni `dlopen` contaminen la región cronometrada `execute_models(inputs)`.
- **Ejecución limpia con sanitizers (`cpp/build-sanitize/test_view_sanitize`):**
  1. **Micro-test sintético interno:** 2 superficies verticales enfrentadas, 4 celdas y 62 parches ($n_{\text{bands}}=4, \text{band\_growth}=5$), validando finitud, rangos de etiquetas/transmisividades, detección de cara opuesta y `0` falsos `shared_wall`.
  2. **Snapshot binario plano (`.oracle_snapshots/view/base_view_flat.bin`):** Cabecera `HVW1` v1 de 96 bytes (`47.421.200` bytes totales, $S=62, N=1.416, P=2.282$).
  - **Resultado:** **0 fugas de memoria (LSAN), 0 errores de acceso (ASAN) y 0 comportamientos indefinidos (UBSAN)**.

### 2.3 Validación Micro (`.oracle_snapshots/view/base_view_snapshot.npz`) y Macro (`19/19 OK`)

Verificación ejecutada por [`benchmarks/measure_view_b1.py`](file:///home/pc-home/hipatia-ppd/benchmarks/measure_view_b1.py) y registrada en [`benchmarks/results/b1_view_cpp_seq.json`](file:///home/pc-home/hipatia-ppd/benchmarks/results/b1_view_cpp_seq.json):

- **Comprobaciones exactas de etiquetas y banderas:**
  - `is_shared_wall`: **`0 / 1.416`** discrepancias.
  - `viewed_surfaces`: **`0 / 3.231.312`** discrepancias ($1.416 \times 2.282$ entradas decodificadas contra `-1:'self', -2:'sky', -3:'sink', -4:None, 0..N-1`).
- **Comprobaciones numéricas (`0` NaN, `0` Inf, `exceed_count = 0`):**

| Tensor | Forma | Tipo | `atol` / `rtol` | `max_abs_err` (índice) | `max_rel_err` (índice) | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `patch_data` | `(2282, 4)` | `float64` | `1e-8` / `1e-9` | `5,421e-20` (`[0, 3]`) | `1,238e-16` (`[0, 3]`) | **OK** |
| `a_all` | `(2282, 3)` | `float64` | `1e-8` / `1e-9` | `0,0` (`[0, 0]`) | `0,0` (`[0, 0]`) | **OK** |
| `cosine_zenith_patches` | `(2282,)` | `float64` | `1e-8` / `1e-9` | `0,0` (`[0]`) | `0,0` (`[0]`) | **OK** |
| `weights_sky_patches` | `(1141, 1416)` | `float64` | `1e-8` / `1e-9` | `8,674e-19` (`[0, 0]`) | `3,087e-16` (`[712, 488]`) | **OK** |
| `transmissivity_patches` | `(1416, 2282)` | `float32` | `1e-6` / `1e-6` | `0,0` (`[0, 0]`) | `0,0` (`[0, 0]`) | **OK** |
| `view_factors` | `(1416, 1418)` | `float32` | `1e-4` / `1e-6` | `0,0` (`[0, 0]`) | `0,0` (`[0, 0]`) | **OK** |

- **Validación Macro Oficial (`python -m practice.run_practice`):** **`19/19 [OK]` (`RESULTADO GLOBAL: CORRECTO`)** superada íntegramente en las 4 combinaciones verificadas hasta ahora sin recompilar `libhipatia_cpp.so`:
  - `--problem-size base` ($N=1.416, P=2.282$): `--sky-model isotropic` y `--sky-model anisotropic` $\rightarrow$ **`19/19 OK`**.
  - `--problem-size medium` ($N=2.832, P=4.652$): `--sky-model isotropic` y `--sky-model anisotropic` $\rightarrow$ **`19/19 OK`**.

### 2.4 Conexión con las Cuestiones Clave de Defensa (B2 / B4 / Hito 1.2)

1. **Desequilibrio de carga en `ray_tracing` (Cuestión B2 — CPU híbrida 6P+8E):** En la estadística oficial de `base` (`b1_view_profile_python.json`), de **`2.005.056`** pares posibles ($1.416^2$), **`48`** `shared_wall_cells` salen inmediatamente en $O(1)$ (`F1`: `-67.968` pares), y los filtros `F2.1..F2.7` reducen los pares candidatos a **`59.501`** (`2,97 %`). Sobre ellos, el filtro de ventana angular `F3` descarta **`16.564`** pares (`27,84 %`), ejecutándose únicamente **`42.937`** pares comprobados (`72,16 %`) y **`568.194`** intersecciones rayo-triángulo (`429.875` impactos). La carga por celda origen es altamente irregular (de 0 candidatos a decenas de ellos), lo que en el **Bloque 2** sobre procesadores híbridos Intel 6 P-cores + 8 E-cores obligará a comparar `schedule(static)` frente a `schedule(dynamic, chunk)` y `schedule(guided)` para evitar desequilibrio entre hilos rápidos y lentos.
2. **Precisión mixta FP64/FP32 y proyección a GPU RTX 3050 (Cuestión B4 — recorte 1:64 en FP64):** La geometría sensible (incluyendo `py_fmod` para proteger `tan(theta_n)` en muros verticales) y las reducciones de `view_factors` / `weights_sky_patches` se calculan en `double` (FP64), mientras que las matrices densas de salida `transmissivity_patches` y `view_factors` en `float` (FP32) logran `0,0` de error respecto al oráculo. Esto confirma que en el **Bloque 4** los kernels de intersección de `ray_tracing` podrán operar en FP32 sobre la NVIDIA RTX 3050 evitando su penalización hardware **1:64 en FP64**.
3. **Crecimiento de `T_unpack_out` (`0,0305 s` $\rightarrow$ `0,1303 s`):** La reconstrucción de `cell.viewed_surfaces` como array de objetos Python (`lut[viewed_labels[s:e] + 4]`) escala $\times 4{,}27$ de `base` (`0,030477 s`) a `medium` (`0,130267 s`), suponiendo ya el **`83,2 %`** de `T_pack` (`0,156528 s`) en `medium`. Dado que el validador oficial ([`practice/infrastructure/validation.py`](file:///home/pc-home/hipatia-ppd/practice/infrastructure/validation.py)) comprueba directamente `cell.viewed_surfaces`, el puente mantiene este desempaquetado LUT rápido para cumplir el contrato mientras expone los buffers nativos planos en `district._hipatia_flat_view` para que en **Hito 1.2 (`Hipatia Rad`)** el kernel C++ los consuma sin reempaquetar objetos `dtype=object`.

### 2.5 Trazabilidad Multiagente del Hito 1.1 (Agentes Involucrados y Modelos LLM)

| Rol / Agente | Identificador | Modelo LLM utilizado | Skills aplicadas | Entregable verificado |
| :--- | :--- | :--- | :--- | :--- |
| **0. Agente Orquestador + 1. Analista y Arquitecto de Memoria Plana** | `00_orquestador` / `01_analista_arquitecto` | **Carbon (Gemini Pro Orchestrator)** | `hipatia-contract-guard`, `cpp-flat-porting` | Orquestación bottom-up, análisis estático de `modules/hipatia_view/`, especificación de ABI plana 1D/CSR (`hipatia_flat_types.h`, `hipatia_view.h`) y reglas numéricas (`py_fmod`, CSR, bucketing). |
| **2. Agente de Línea Base y Perfilado** | `02_linea_base_perfilado` (`agente_02_perfilador`) | **Gemini Flash (`flash`)** | `python-profiler-oracle`, `hipatia-contract-guard` | Perfilado de 6 etapas en `base` y `medium` (`benchmarks/profile_and_snapshot_view_b1.py`, `b1_view_profile_python.json`) y oráculo determinista (`base_view_snapshot.npz`, `base_view_flat.bin`). |
| **3. Desarrollador C++ / HPC** | `03_desarrollador_cpp_hpc` (`agente_03_cpp_dev`) | **Gemini Pro (`pro`)** | `cpp-flat-porting`, `hipatia-contract-guard` | `hipatia_flat_types.h`, `hipatia_view.h`, `hipatia_view.cpp`, `CMakeLists.txt`, `test_view_sanitize.cpp`, puente `ctypes` en `practice/student/geometry_model.py` y compilación `Release`/`Sanitize` 0 warnings. |
| **4. Verificador Numérico y Auditor** | `04_verificador_auditor` (`agente_04_verificador`) | **Gemini Flash (`flash`)** | `numeric-validator-19`, `hipatia-contract-guard` | Auditoría independiente de 4 etapas (contrato, `ASAN/LSAN/UBSAN`, micro-snapshot, `19/19 OK` en `base` y `medium` iso/aniso) y `benchmarks/measure_view_b1.py` (`b1_view_cpp_seq.json`). |
| **6. Documentador Paso a Paso** | `06_documentador_paso_a_paso` (`agente_06_documentador`) | **Gemini Pro (`pro`)** | `step-by-step-documenter` | Redacción en caliente de `docs/memoria/B1_portabilidad_cpp.md` y registro de relevo/trazabilidad en `.agents/logs/ai_engineering_log.md`. |
| **0/1/3. Revisión Crítica y Endurecimiento Post-Hito 1.1** | `00_orquestador` / `01_analista_arquitecto` / `03_desarrollador_cpp_hpc` | **`Orchestrator (Carbon)`** (`gemini-pro-orchestrator`) | `hipatia-contract-guard`, `cpp-flat-porting`, `step-by-step-documenter` | Auditoría línea a línea C++ vs Python (`0` reescritura), guardas ABI `-8`/`-9`, `_preload_lib` + `_lib_needs_rebuild`, caché `district._hipatia_flat_view` y política exclusiva Gemini 4. |
| **6/7. Cierre Documental, Auditoría Pre-Push y Sync-Out** | `06_documentador_paso_a_paso` / `07_git_sync_gatekeeper` | **`Orchestrator (Carbon)`** (`gemini-pro-orchestrator`) | `step-by-step-documenter`, `git-sync-gatekeeper`, `hipatia-contract-guard` | Consolidación `B0`/`B1`/`B5`, relevo Multi-PC en `.agents/logs/ai_engineering_log.md`, auditoría Pre-Push (`<50 MB`, `0` rutas prohibidas) y push a `origin/main`. |

> [!NOTE]
> **Actualización de política LLM a partir de esta revisión y para Hito 1.2+:** Los registros históricos iniciales del Hito 1.1 reflejan fielmente los alias `pro`/`flash` usados en aquella ejecución. Desde esta auditoría y para todos los hitos siguientes (`Hito 1.2`..`B5`), por restricción de cuota de tokens en Claude quedan **excluidos los modelos de Claude** y prohibidos `pro`/`flash`, priorizando exclusivamente la familia Google Gemini de última generación en T3 Code (`Orchestrator Carbon/Neon/Argon` y `Gemini 4 Carbon/Hydrogen/Neon`).

---

## 3. Hito 1.2 — `Hipatia Rad` (Secuencial C++17 + LU Única)

- **Funciones portadas:** `beam_irradiance`, `diffuse_irradiance` (`isotropic` y `anisotropic-perez`), `reflected_irradiance`, `global_irradiance`, `energy_balance`.
- **Compilación y ASAN/UBSAN:** *(Pendiente)*
- **Validación Micro + Macro (19/19):** *(Pendiente)*

---

## 4. Hito 1.3 — `Hipatia Thermal` (Secuencial C++17 FP64)

- **Funciones portadas:** bucle temporal `0..T`, `surface_balance`, `long_wave_radiation`.
- **Compilación y ASAN/UBSAN:** *(Pendiente)*
- **Validación Micro + Macro (19/19 en `base..xlarge`):** *(Pendiente)*

---

## 5. Justificación de Rediseños Algorítmicos Drásticos respecto a Python

> [!IMPORTANT]
> Todo rediseño algorítmico que se aparte significativamente de la estructura Python de `modules/` debe quedar justificado aquí antes de validar el hito.

### 5.1 Rediseños Estructurales y de Memoria en `Hipatia View` (Hito 1.1)

1. **CSR plano para vértices y triángulos sin padding (`TriBaryCSR`, `ObsTriCache`) + cortocircuito `foot_inside` en distancia punto-triángulo:**
   - **Qué hacía la referencia Python:** [`ray_tracing.py`](file:///home/pc-home/hipatia-ppd/modules/hipatia_view/ray_tracing.py) alojaba tensores densos `(N, n_tri_max, 3)` rellenando con ceros y `tri_valid=False` las celdas con menos triángulos que el máximo global. Por su parte, [`_point_to_triangle_distances`](file:///home/pc-home/hipatia-ppd/helpers/geometry_helper.py#L1467-L1521) evaluaba vectorizadamente los 3 bordes de cada triángulo antes de seleccionar `np.where(foot_inside, plane_distance, edge_distance)`.
   - **Qué se rediseñó en C++17:** Se emplean offsets CSR estrictos (`cell_vert_offsets`/`cell_verts`, `cell_tri_offsets`/`cell_tris`) sin *padding*, precomputando `TriBaryCSR` de tamaño exacto $T_{\text{tri}}$ y una caché local `ObsTriCache` por celda obstáculo; dentro de `point_to_tri_dist_3d`, si las coordenadas baricéntricas del pie perpendicular cumplen `wa, wb, wc >= -1e-12`, retorna inmediatamente `plane_dist` evitando calcular distancias a las 3 aristas.
   - **Equivalencia matemática y validación (19/19):** Mismas ecuaciones proyectivas y tolerancias (`kTriDistEps = 1e-12`, `kTriEdgeTol = 1e-7`); validado con `0 / 3.231.312` discrepancias en `viewed_surfaces` y `0,0` error en `view_factors`.
   - **Ganancia de complejidad y tiempo:** Reduce consumo de memoria y mejora localidad L1/L2 en celdas arbitrariamente poligonales (clave en `medium..xlarge`) y ahorra 3 proyecciones de segmento + raíces cuadradas en todos los puntos interiores.

2. **Bucketing monotónico $O(N + N_{cc})$ por `orig_idx` (*counting sort* de 2 pasadas) + prefiltro CSR de superficies (`comp_orig_surfs`):**
   - **Qué hacía la referencia Python:** [`obstacles_precalculation.py`](file:///home/pc-home/hipatia-ppd/modules/hipatia_view/obstacles_precalculation.py) escaneaba `np.flatnonzero(compare_surfaces[cell_parent_indices, obs_surf_idx] & cell_is_valid)` sobre todas las $N$ celdas para cada superficie obstáculo y, al terminar el doble bucle, ordenaba globalmente los $N_{cc}$ pares con `np.argsort(cc_origin.astype(np.int64) * n_cells + cc_obstacle, kind='stable')` en $O(N_{cc} \log N_{cc})$.
   - **Qué se rediseñó en C++17:** Se construyen índices CSR `surf_valid_cell_offsets`/`surf_valid_cells` y `comp_orig_surf_offsets`/`comp_orig_surfs` para recorrer únicamente las celdas válidas de superficies potencialmente visibles. Al iterar `obs_idx` en orden estrictamente creciente `0..N-1`, los pares en `cc_pairs` quedan ordenados por `obs_idx`; después, un *counting sort* estable en dos pasadas (`cc_offsets` $\rightarrow$ `bucketed_cc`) agrupa por `orig_idx` manteniendo `obs_idx` ascendente en cada cubo.
   - **Equivalencia matemática y validación (19/19):** Produce exactamente el mismo orden `(orig_idx, obs_idx)` exigido por los grupos de `F2.6` y por los desempates de `ray_tracing`.
   - **Ganancia de complejidad y tiempo:** Rebaja el prefiltrado de superficies de $O(S \cdot N)$ a solo pares comparables y la ordenación de pares de $O(N_{cc} \log N_{cc})$ a tiempo lineal **$O(N + N_{cc})$**.

3. **Preservación exacta de `py_fmod`, decisión `az_wrap` en FP64, orden de pasadas `run1`/`run2` y `std::stable_sort` `(patch, surface)` + selección mínima `<` en `ray_tracing`:**
   - **Qué hacía la referencia Python:** [`prepare_cells.py`](file:///home/pc-home/hipatia-ppd/modules/hipatia_view/prepare_cells.py) aplicaba residuo módulo divisor `(np.pi - x) % (2 * np.pi)` (distinto de `std::fmod` para argumentos negativos) debido a que $\tan(\theta_n)$ amplifica errores ULP en muros casi verticales; `obstacles_precalculation.py` evaluaba `az_wrap` en `float64` antes de convertir los límites de ventana a `float32`; y `ray_tracing.py` expandía `run1`/`run2`, filtraba colisiones en aristas compartidas con `np.unique(pair_patch * n_surfaces + surface, return_index=True)` y elegía el impacto más cercano mediante `np.lexsort((t, pair_patch))`.
   - **Qué se rediseñó en C++17:** Se implementó `py_fmod` con semántica exacta de Python para `prepare_cells` y acimutes, se evalúa `az_wrap` en `double` antes de truncar a `float`, se ejecutan explícitamente Pasada 1 (`run1` sobre todos los candidatos) antes de Pasada 2 (`run2` sobre candidatos `az_wrap`), se agrupan impactos mediante `std::stable_sort` por clave `patch * n_surfaces + surface` (preservando la prioridad `run1` antes de `run2` en aristas) y se toma el menor `t` con `<` estricto.
   - **Equivalencia matemática y validación (19/19):** Evita discrepancias por sensibilidad numérica en muros verticales y garantiza `0 / 3.231.312` diferencias exactas en `viewed_surfaces` y `0,0` error en `transmissivity_patches`.
   - **Ganancia de complejidad y tiempo:** Sustituye expansiones temporales masivas de arrays (`np.repeat`, `np.unique`, `np.lexsort`) por dos pasadas ligeras con un vector compacto `hits` reutilizado por celda origen.

4. **Fusión directa de `calculate_weights_sky_patches` + `calculate_view_factors` leyendo `viewed_labels` secuencialmente:**
   - **Qué hacía la referencia Python:** [`calculate_weights_sky_patches.py`](file:///home/pc-home/hipatia-ppd/modules/hipatia_view/calculate_weights_sky_patches.py) materializaba en memoria una matriz booleana `(N, P)` por comprensión de listas Python (`[[v == 'sky' ...]]`) y un producto completo `cell_normals @ patch_dirs.T` de tamaño `(N, P)` incluyendo parches `sink`, mientras [`calculate_view_factors.py`](file:///home/pc-home/hipatia-ppd/modules/hipatia_view/calculate_view_factors.py) volvía a recorrer `viewed_surfaces` generando 5 máscaras booleanas `(P,)` por celda y usando `np.add.at`.
   - **Qué se rediseñó en C++17:** Ambas etapas se fusionan al final de `hipatia_view_run` leyendo `viewed_labels` directamente en memoria contigua sin asignar ninguna matriz booleana ni `cos_theta` intermedia: primero se acumulan `view_factors` fila a fila en `double` (`sink_acc`, `sky_acc`, contribuciones de celda) omitiendo `SELF`/`NONE`, y luego se recorren únicamente los $P/2$ parches de cielo (`sky_indices`) evaluando el producto escalar en ejes `[E, U, -N]` solo cuando `viewed_labels[c * P + p] == HIPATIA_LABEL_SKY`.
   - **Equivalencia matemática y validación (19/19):** Idéntica aritmética en `double` (`max_abs_err = 8,674e-19` en `weights_sky_patches` y `0,0` en `view_factors`).
   - **Ganancia de complejidad y tiempo:** Elimina asignaciones $O(N \cdot P)$ temporales y reduce a la mitad el cálculo de productos escalares de cielo, contribuyendo decisivamente a la reducción total en `base` (`2,0906 s` $\rightarrow$ `0,1418 s` de cómputo neto) y `medium` (`6,7375 s` $\rightarrow$ `0,5327 s`).

5. **Desempaquetado `ctypes` *zero-copy* en salida + LUT *chunked* de 256 filas (`geometry_model.py`):**
   - **Qué hacía la referencia Python:** Los submodelos Python consumen los atributos `district.patches_data`, `cell.viewed_surfaces` (`dtype=object`), `cell.transmissivity_patches`, `cell.weights_sky_patches` y `district.urban_surfaces_view_factors`. Construir elemento a elemento millones de etiquetas de objeto en Python sería un cuello de botella prohibitivo.
   - **Qué se rediseñó en el puente Python:** Los 8 buffers NumPy se pre-alojan en [`practice/student/geometry_model.py`](file:///home/pc-home/hipatia-ppd/practice/student/geometry_model.py) para que C++ escriba sin copias (*zero-copy*); `transmissivity_patches`, `weights_sky_patches[:, cell_idx]` y `view_factors` se enlazan como vistas directas sin copia. Para poblar `cell.viewed_surfaces` tal como exige el validador oficial ([`practice/infrastructure/validation.py`](file:///home/pc-home/hipatia-ppd/practice/infrastructure/validation.py)), se utiliza una tabla de búsqueda `lut` (`[None, 'sink', 'sky', 'self', 0..N-1]`) aplicada por bloques de 256 filas (`lut[viewed_labels[s:e] + 4]`); adicionalmente se cachean los buffers nativos en `district._hipatia_flat_view` para que `Rad` en Hito 1.2 lea directamente los arrays planos sin re-empaquetar objetos `dtype=object`.
   - **Equivalencia matemática y validación (19/19):** Conserva exactamente los tipos de objeto exigidos por el validador y `modules/hipatia_rad/` (`0 / 3.231.312` discrepancias).
   - **Ganancia de complejidad y tiempo:** Acota la reconstrucción completa de `3,23 M` etiquetas en `base` a `0,0305 s` y de `13,17 M` en `medium` a `0,1303 s`, manteniendo el cumplimiento estricto de `validation.py` y evitando cualquier coste de re-empaquetado `View -> Rad` en Hito 1.2.

### 5.2 Rediseño Previsto: Pre-factorización LU Única en `reflected_irradiance` (`Hipatia Rad`)
- **Qué hacía la referencia Python:** *(Completar tras analizar `modules/hipatia_rad/reflected_irradiance.py` en Hito 1.2).*
- **Qué se rediseñó en C++/HPC:** Factorización LU única de $(I - \text{diag}(\rho)\cdot\text{VF})$ en $O(N^3)$ fuera del bucle horario, seguida de $T$ sustituciones hacia adelante/atrás $O(N^2 \cdot T)$ (LAPACKE `dgetrf`/`dgetrs`).
- **Equivalencia matemática e impacto en tolerancias (19/19):** *(Completar con errores medidos `max_abs_err` / `max_rel_err`).*
- **Ganancia de complejidad y tiempo:** *(Completar con mediciones `T_Python` vs `T_C++(1)`).*

---

## 6. Desglose de Tiempos Secuenciales (`T_pack` vs `T_PROC`) y Ganancia de Lenguaje

Mediciones reproducibles en [`benchmarks/results/b1_view_cpp_seq.json`](file:///home/pc-home/hipatia-ppd/benchmarks/results/b1_view_cpp_seq.json) (1 *warm-up* descartado; 5 repeticiones en `base` y 3 en `medium`, `verbose=False`). Cada columna reporta la mediana estadística independiente de sus repeticiones (`T_pack = T_pack_in + T_unpack_out` medido por ejecución).

| Submodelo | `T_Python` (s) | `T_pack` Python$\leftrightarrow$C++ (s) | `T_PROC` C++17 (s) | `T_C++(1)` Total (s) | Ganancia de Lenguaje $G_{\text{lang}} = T_{\text{Py}} / T_{\text{C++}(1)}$ | Checks (`19/19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `View` (`base`, $1.416 \times 2.282$) | `2,0906` | `0,0507` (`0,0187` in + `0,0305` out) | `0,1418` | `0,1895` | **`11,04×`** total / **`14,74×`** cómputo | **19/19 OK** (`iso` & `aniso`) |
| `View` (`medium`, $2.832 \times 4.652$) | `6,7375` | `0,1565` (`0,0263` in + `0,1303` out) | `0,5327` | `0,6976` | **`9,66×`** total / **`12,65×`** cómputo | **19/19 OK** (`iso` & `aniso`) |
| `Rad (iso)` | — | — | — | — | — | — |
| `Rad (aniso)` | — | — | — | — | — | — |
| `Thermal (iso)` | — | — | — | — | — | — |
| `Thermal (aniso)` | — | — | — | — | — | — |
