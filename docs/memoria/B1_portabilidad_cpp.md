# B1 — Portabilidad y Optimización Secuencial en C++17 (Memoria Plana 1D)

> [!NOTE]
> Documento vivo del **Bloque 1 (2,50 pts, mín. 1,25)**. Se actualiza de forma incremental al cerrar cada hito: Hito 1.1 (`Hipatia View`), Hito 1.2 (`Hipatia Rad`), Hito 1.3 (`Hipatia Thermal`).

---

## 1. Diseño de Memoria Plana 1D y Contratos ABI (`cpp/include/`)

- **Layout:** Vectores contiguos 1D *row-major* (`idx = static_cast<size_t>(i) * cols + static_cast<size_t>(j)`) y estructuras **CSR (*Compressed Sparse Row*)** para colecciones de cardinalidad variable (vértices de superficies, vértices de celdas y triángulos de celdas).
- **Cero literales:** Sin constantes `1416`, `2282`, `4652`, `9362`, `21242`, `61`, `305`, `1220`, `3050`, `8760` ni `8761` fijas en C/C++. Toda reserva e indexación deriva dinámicamente de los argumentos recibidos en tiempo de ejecución.
- **Precisión numérica:** `double` (FP64) obligatorio en cálculos geométricos críticos, acumuladores de balance y en todo `Thermal` (`atol=1e-8`); almacenamiento mixto `double`/`float` en salidas de `View` (`transmissivity_patches` y `view_factors` en FP32 idénticos al oráculo Python).
- **Contratos ABI C puros (`extern "C"`):**
  - [`cpp/include/hipatia_flat_types.h`](../../cpp/include/hipatia_flat_types.h): Define la enumeración `HipatiaViewLabel` para codificar en enteros `int32_t` sin objetos Python las etiquetas de visibilidad por parche (`HIPATIA_LABEL_SELF = -1`, `HIPATIA_LABEL_SKY = -2`, `HIPATIA_LABEL_SINK = -3`, `HIPATIA_LABEL_NONE = -4`, o `0..N-1`), además de las enumeraciones de `Rad`: `HipatiaBeamMode` (`EUCLIDEAN = 0`, `ANGULAR = 1`, `AVERAGE = 2`), `HipatiaSkyModel` (`ISOTROPIC = 0`, `ANISOTROPIC_PEREZ = 1`) y `HipatiaRadMetricIndex` (`0..9`, `HIPATIA_RAD_METRIC_COUNT = 10`).
  - [`cpp/include/hipatia_view.h`](../../cpp/include/hipatia_view.h):
    - `HipatiaViewInput`: Agrupa dimensiones dinámicas (`n_surfaces`, `n_cells`, `n_bands`, `band_growth`), parámetros físicos/tolerancias (`max_distance`, `dist_tol`, `vf_limit`, `verbose`) y punteros `const` a buffers planos 1D/CSR de superficies y celdas.
    - `HipatiaViewOutput`: Recibe punteros a buffers NumPy pre-alojados en Python ([`practice/student/geometry_model.py`](../../practice/student/geometry_model.py)) para escritura directa *zero-copy* desde C++, además del campo escalar `double proc_time_seconds` cronometrado internamente con `std::chrono::steady_clock`.
    - Funciones ABI exportadas: `size_t hipatia_view_patch_count(size_t n_bands, size_t band_growth)` e `int hipatia_view_run(const HipatiaViewInput* in, HipatiaViewOutput* out)` (devuelve `0` en éxito o códigos negativos `-1..-9` ante violaciones de contrato ABI).
  - [`cpp/include/hipatia_rad.h`](../../cpp/include/hipatia_rad.h):
    - `HipatiaRadInput`: Agrupa dimensiones dinámicas (`n_surfaces`, `n_cells`, `n_patches`, `n_timesteps`, `n_months`, `hours_per_day`), modos (`beam_mode`, `sky_model`), parámetros del terreno (`terrain_first_cell_idx`, `terrain_reflectivity`, `aperture_area`), calendario dinámico (`month_hour_offsets`) y punteros `const` planos 1D reutilizados *zero-copy* desde `district._hipatia_flat_view` y `district.patches_data`.
    - `HipatiaRadOutput`: Recibe punteros a los buffers NumPy pre-alojados en [`practice/student/radiation_model.py`](../../practice/student/radiation_model.py) (`beam/diffuse/reflected/global`, `unoccluded_beam/diffuse`, `surf_unoccluded_reflected` compartido por superficie, `monthly_metrics`, `annual_metrics`), junto a los 6 escalares del balance energético en Joules, diagnósticos horarios y cronometraje interno por subetapa (`proc_time_seconds`, `beam_time_seconds`, `diffuse_time_seconds`, `reflected_lu_time_seconds`, `reflected_solve_time_seconds`, `epilogue_time_seconds`).
    - Función ABI exportada: `int hipatia_rad_run(const HipatiaRadInput* in, HipatiaRadOutput* out)` (devuelve `0` en éxito o códigos negativos `-1..-11` ante violaciones de contrato ABI o fallo en factorización/resolución LU).
  - [`cpp/include/hipatia_thermal.h`](../../cpp/include/hipatia_thermal.h):
    - `HipatiaThermalInput`: Agrupa dimensiones dinámicas (`n_cells`, `n_steps`, `n_coeff_rows`, `n_coeff`, `n_roots`, `max_iterations`), banderas de ejecución (`num_threads` para fijar monohilo `<= 1` en B1 o activar OpenMP en B2; `collect_stage_timings` para instrumentación interna opcional sin penalizar `T_PROC` en producción), escalares físicos/tolerancia (`hc_indoor`, `hc_outdoor`, `sigma`, `rel_tol_pct`) y punteros `const double*` planos 1D *row-major* enlazados *zero-copy* desde `ThermalInput.arrays`.
    - `HipatiaThermalOutput`: Recibe punteros a los 10 buffers NumPy pre-alojados en [`practice/student/thermal_model.py`](../../practice/student/thermal_model.py) (7 matrices `double*` de tamaño `n_steps * n_cells`, el vector `int32_t* number_iterations` y los dos vectores `uint8_t*` `convergence_indoor`/`convergence_outdoor` mapeados directamente sobre `dtype=bool` de NumPy), además de los tiempos internos en segundos (`proc_time_seconds`, `precompute_time_seconds`, `convolution_time_seconds`, `longwave_time_seconds`, `surface_balance_time_seconds`, `convergence_time_seconds`).
    - Función ABI exportada: `int hipatia_thermal_run(const HipatiaThermalInput* in, HipatiaThermalOutput* out)` (devuelve `0` en éxito o códigos de error negativos `-1..-11`: `-1` punteros `in`/`out` nulos; `-2` dimensiones o `max_iterations` cero; `-3` `n_coeff > n_coeff_rows` o `n_roots > n_coeff`; `-4` puntero de entrada nulo; `-5` puntero de salida nulo; `-6` escalar físico no finito o inválido como `hc_outdoor == 0`, `sigma <= 0` o `rel_tol_pct <= 0`; `-7` `NaN`/`Inf` en tensores de entrada; `-8` determinante singular o no finito en sistema $2 \times 2$ de `SurfaceBalance`; `-9` desbordamiento aritmético `size_t` / `lapack_int` / `int32_t`; `-10` matriz de radiosidad de onda larga singular o fallo en `LAPACKE_dgetrf`/`dgetri`/`dgetrs`; `-11` verificación defensiva de salida no finita `NaN`/`Inf`).

### Tabla de Tensores Planos 1D y CSR

Sea $S = \text{n\_surfaces}$, $N = \text{n\_cells}$ (`View`/`Rad`), $P = \text{n\_patches}$, $V_s = \text{surf\_vert\_offsets}[S]$ (vértices de superficies), $V_c = \text{cell\_vert\_offsets}[N]$ (vértices de perímetro de celdas) y $T_{\text{tri}} = \text{cell\_tri\_offsets}[N]$ (triángulos totales de celdas); y en la rama térmica sea $N_{\text{th}} = \text{n\_cells}$, $T_{\text{th}} = \text{n\_steps}$ y $C_{\text{rows}} = \text{n\_coeff\_rows}$. En escala `base`: $S=62$, $N=1.416$, $P=2.282$, $V_s=248$, $V_c=5.752$, $T_{\text{tri}}=2.920$, $N_{\text{th}}=61$, $T_{\text{th}}=8.761$, $C_{\text{rows}}=101$ (`n_coeff=100`, `n_roots=19`, `ff_nnz=294`); en `medium`: $N=2.832, P=4.652, N_{\text{th}}=305$ (`ff_nnz=1.470`); en `large`: $N=5.664, P=9.362, N_{\text{th}}=1.220$ (`ff_nnz=5.880`); y en `xlarge`: $N=11.328, P=21.242, N_{\text{th}}=3.050$ (`ff_nnz=14.700`).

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
| `Rad` | Entrada | `month_hour_offsets` | $M + 1$ ($M=12$ o $0$) | `const size_t*` | Offsets horarios mensuales dinámicos (`NULL` si simulación sub-anual). |
| `Rad` | Entrada | `surf_zenith` | $S$ | `const double*` | Cenit normal por superficie para factor de vista al terreno sin oclusión. |
| `Rad` | Entrada | `cell_surface` | $N$ | `const int32_t*` | Índice de superficie padre $[0, S-1]$ por celda (enlace a `surf_unoccluded_reflected`). |
| `Rad` | Entrada | `cell_normals` | $N \times 3$ | `const double*` | Normales `[E, N, U]` de celda; cuantizadas internamente vía `float` para fidelidad de signo rasante. |
| `Rad` | Entrada | `cell_areas` | $N$ | `const double*` | Áreas de polígono ($m^2$) para el balance energético anual. |
| `Rad` | Entrada | `cell_rho` | $N$ | `const double*` | Reflectividad de onda corta $\rho_i$ para sistema de radiosidad y balance. |
| `Rad` | Entrada | `cell_tau` | $N$ | `const double*` | Transmisividad $\tau_i$ para pérdidas de radiación transmitida reflejada. |
| `Rad` | Entrada | `patch_data` | $P \times 4$ | `const double*` | `[Patch_ID, az_rad, el_rad, area_fraction]` procedente de `View`. |
| `Rad` | Entrada | `a_all` | $P \times 3$ | `const double*` | Vectores dirección unitarios `[E, N, U]` de parches en FP64. |
| `Rad` | Entrada | `transmissivity_patches` | $N \times P$ | `const float*` | Matriz plana *zero-copy* de transmisividades (`district._hipatia_flat_view`). |
| `Rad` | Entrada | `view_factors` | $N \times (N + 2)$ | `const float*` | Factores de vista densos `[0..N-1, Sink, Sky]` *zero-copy*. |
| `Rad` | Entrada | `solar_az_deg`, `solar_elev_deg`, `beam_horiz`, `diffuse_horiz` | $T$ c/u | `const double*` | Series meteorológicas horarias (`T` dinámico; cuantizadas 1D `float` en modelo Perez). |
| `Rad` | Salida | `beam_irradiance`, `diffuse_irradiance`, `reflected_irradiance`, `global_irradiance`, `unoccluded_beam_irradiance`, `unoccluded_diffuse_irradiance` | $N \times T$ c/u | `float*` | Series horarias por celda ($W/m^2$) enlazadas *zero-copy* a `cell.<comp>_irradiance['hour']`. |
| `Rad` | Salida | `surf_unoccluded_reflected` | $S \times T$ | `float*` | Irradiancia reflejada sin obstáculos compartida *zero-copy* por todas las celdas de cada superficie. |
| `Rad` | Salida | `monthly_metrics` | $N \times 10 \times M$ | `float*` | Métricas mensuales (`(c * 10 + k) * M + m`) contiguas por `(celda, métrica)`. |
| `Rad` | Salida | `annual_metrics` | $N \times 10$ | `double*` | Métricas anuales en FP64 (`beam_sun_hours` exacto entero en `[0, T]`). |
| `Thermal` | Entrada | `coeff_a_ctf_flip`, `coeff_b_ctf_flip`, `coeff_c_ctf_flip`, `coeff_d_ctf_flip` | $C_{\text{rows}} \times N_{\text{th}}$ c/u | `const double*` | Coeficientes CTF invertidos (`row-major`: `k * N_th + j`); FP64 estricto para convolución histórica. |
| `Thermal` | Entrada | `coeff_a0`, `coeff_b0`, `coeff_c0`, `emissivity` | $N_{\text{th}}$ c/u | `const double*` | Coeficientes instantáneos CTF y emisividad de onda larga $\varepsilon_j$; FP64 estricto. |
| `Thermal` | Entrada | `view_factor_matrix` | $N_{\text{th}} \times N_{\text{th}}$ | `const double*` | Matriz `FF` de factores de vista térmicos (`i * N_th + j`); comprimida a CSR + componentes BFS en FP64. |
| `Thermal` | Entrada | `indoor_air_temperature`, `outdoor_air_temperature` | $T_{\text{th}}$ c/u | `const double*` | Series horarias de temperatura del aire interior y exterior (°C) en FP64. |
| `Thermal` | Entrada | `solar_global_irradiance`, `sky_irradiance_eps`, `ground_irradiance_eps` | $T_{\text{th}} \times N_{\text{th}}$ c/u | `const double*` | Series horarias radiativas solar, cielo y suelo (`step * N_th + j`, $W/m^2$) en FP64. |
| `Thermal` | Salida | `surface_temperature_indoor`, `surface_temperature_outdoor`, `surface_heat_flux_indoor`, `surface_heat_flux_outdoor`, `surface_radiant_heat_flux`, `surface_long_radiant_heat_flux`, `surface_radiosity` | $T_{\text{th}} \times N_{\text{th}}$ c/u | `double*` | 7 matrices de estado térmico horario (`step * N_th + j`) escritas *zero-copy* en FP64 estricto (`atol=1e-8`, `rtol=1e-9`). |
| `Thermal` | Salida | `number_iterations` | $T_{\text{th}}$ | `int32_t*` | Contador entero de iteraciones de punto fijo por hora en `[1, 100]` (tolerancia oficial $\pm 1$; error medido `0`). |
| `Thermal` | Salida | `convergence_indoor`, `convergence_outdoor` | $T_{\text{th}}$ c/u | `uint8_t*` | Banderas `0`/`1` escritas *zero-copy* sobre arrays `dtype=bool` de NumPy (`1` byte/elem; `0` discrepancias). |

---

## 2. Hito 1.1 — `Hipatia View` (Secuencial C++17)

- **Funciones portadas en [`cpp/src/view/hipatia_view.cpp`](../../cpp/src/view/hipatia_view.cpp):** `create_patches`, `prepare_cells`, `obstacles_precalculation`, `ray_tracing`, `calculate_weights_sky_patches` y `calculate_view_factors`.
- **Puente Python `ctypes`:** [`practice/student/geometry_model.py`](../../practice/student/geometry_model.py) empaqueta las entradas en arrays CSR contiguos (`T_pack_in_s`), pre-aloja los 8 buffers NumPy de salida (*zero-copy*), invoca `hipatia_view_run` (`T_proc_cpp_s`) y reconstruye las vistas y `viewed_surfaces` (`T_unpack_out_s`).

### 2.1 Perfilado Python por Etapa (`base` y `medium`)

Mediciones ejecutadas mediante [`benchmarks/profile_and_snapshot_view_b1.py`](../../benchmarks/profile_and_snapshot_view_b1.py) y almacenadas en [`benchmarks/results/b1_view_profile_python.json`](../../benchmarks/results/b1_view_profile_python.json) (1 ejecución de *warm-up* descartada; `verbose=False` con 3 repeticiones en `base` y 2 en `medium`; más 1 ejecución de diagnóstico `verbose=True` en `base` con un sobrecoste medido de `+0,017933 s` / `+0,86 %` respecto a la mediana).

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

- **Configuración CMake ([`cpp/CMakeLists.txt`](../../cpp/CMakeLists.txt)):** Estándar `C++17` (`CMAKE_CXX_EXTENSIONS OFF`), librería compartida `hipatia_cpp` y ejecutable independiente `test_view_sanitize` ([`cpp/tests/test_view_sanitize.cpp`](../../cpp/tests/test_view_sanitize.cpp)).
  - **Perfil `Release` (`cpp/build/libhipatia_cpp.so`):** `-O3 -Wall -Wextra -Werror` $\rightarrow$ **0 errores, 0 warnings**.
  - **Perfil `Sanitize` (`cpp/build-sanitize/test_view_sanitize`):** `-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer` $\rightarrow$ **0 errores, 0 warnings**.
- **Auditoría de Contrato y Endurecimiento ABI:**
  - `0` tamaños literales prohibidos (`1416`, `2282`, `4652`, `9362`, `21242`, `61`, `305`, `1220`, `3050`, `8760`) en `cpp/`.
  - Rutas protegidas (`modules/`, `data/`, `practice/infrastructure/`, `practice/run_practice.py`) 100 % intactas (`git status`); cero lecturas de `data/references/` o `expected/`.
  - Endurecimiento de frontera C++/Python: comprobación explícita en [`cpp/src/view/hipatia_view.cpp`](../../cpp/src/view/hipatia_view.cpp) de monotonicidad no decreciente en `cell_surface` (`rc = -8`, garantizando la contigüidad de grupos exigida por `F2.6`), cota superior `int32_t` para `n_cells`/`n_patches` (`rc = -9`) y relleno defensivo a `0.0` de la cola de `weights_sky_patches` si `n_sky_actual < n_sky_patches`; además, [`practice/student/geometry_model.py`](../../practice/student/geometry_model.py) incorpora detección de fuentes modificadas por `mtime` (`_lib_needs_rebuild`) y precarga al importar el módulo (`_preload_lib`) para que ni CMake ni `dlopen` contaminen la región cronometrada `execute_models(inputs)`.
- **Ejecución limpia con sanitizers (`cpp/build-sanitize/test_view_sanitize`):**
  1. **Micro-test sintético interno:** 2 superficies verticales enfrentadas, 4 celdas y 62 parches ($n_{\text{bands}}=4, \text{band\_growth}=5$), validando finitud, rangos de etiquetas/transmisividades, detección de cara opuesta y `0` falsos `shared_wall`.
  2. **Snapshot binario plano (`.oracle_snapshots/view/base_view_flat.bin`):** Cabecera `HVW1` v1 de 96 bytes (`47.421.200` bytes totales, $S=62, N=1.416, P=2.282$).
  - **Resultado:** **0 fugas de memoria (LSAN), 0 errores de acceso (ASAN) y 0 comportamientos indefinidos (UBSAN)**.

### 2.3 Validación Micro (`.oracle_snapshots/view/base_view_snapshot.npz`) y Macro (`19/19 OK`)

Verificación ejecutada por [`benchmarks/measure_view_b1.py`](../../benchmarks/measure_view_b1.py) y registrada en [`benchmarks/results/b1_view_cpp_seq.json`](../../benchmarks/results/b1_view_cpp_seq.json):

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

1. **Desequilibrio de carga en `ray_tracing` (Cuestión B2 — CPU híbrida `6P+4E`, `i5-14400F`):** En la estadística oficial de `base` (`b1_view_profile_python.json`), de **`2.005.056`** pares posibles ($1.416^2$), **`48`** `shared_wall_cells` salen inmediatamente en $O(1)$ (`F1`: `-67.968` pares), y los filtros `F2.1..F2.7` reducen los pares candidatos a **`59.501`** (`2,97 %`). Sobre ellos, el filtro de ventana angular `F3` descarta **`16.564`** pares (`27,84 %`), ejecutándose únicamente **`42.937`** pares comprobados (`72,16 %`) y **`568.194`** intersecciones rayo-triángulo (`429.875` impactos). La carga por celda origen es altamente irregular (de 0 candidatos a decenas de ellos), lo que en el **Bloque 2** sobre procesadores híbridos Intel `6 P-cores + 4 E-cores` (`i5-14400F`) obligará a comparar `schedule(static)` frente a `schedule(dynamic, chunk)` y `schedule(guided)` para evitar desequilibrio entre hilos rápidos y lentos.
2. **Precisión mixta FP64/FP32 y proyección a GPU RTX 3050 (Cuestión B4 — recorte 1:64 en FP64):** La geometría sensible (incluyendo `py_fmod` para proteger `tan(theta_n)` en muros verticales) y las reducciones de `view_factors` / `weights_sky_patches` se calculan en `double` (FP64), mientras que las matrices densas de salida `transmissivity_patches` y `view_factors` en `float` (FP32) logran `0,0` de error respecto al oráculo. Esto confirma que en el **Bloque 4** los kernels de intersección de `ray_tracing` podrán operar en FP32 sobre la NVIDIA RTX 3050 evitando su penalización hardware **1:64 en FP64**.
3. **Crecimiento de `T_unpack_out` (`0,0305 s` $\rightarrow$ `0,1303 s`):** La reconstrucción de `cell.viewed_surfaces` como array de objetos Python (`lut[viewed_labels[s:e] + 4]`) escala $\times 4{,}27$ de `base` (`0,030477 s`) a `medium` (`0,130267 s`), suponiendo ya el **`83,2 %`** de `T_pack` (`0,156528 s`) en `medium`. Dado que el validador oficial ([`practice/infrastructure/validation.py`](../../practice/infrastructure/validation.py)) comprueba directamente `cell.viewed_surfaces`, el puente mantiene este desempaquetado LUT rápido para cumplir el contrato mientras expone los buffers nativos planos en `district._hipatia_flat_view` para que en **Hito 1.2 (`Hipatia Rad`)** el kernel C++ los consuma sin reempaquetar objetos `dtype=object`.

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

- **Funciones portadas en [`cpp/src/rad/hipatia_rad.cpp`](../../cpp/src/rad/hipatia_rad.cpp):** `calculate_beam_irradiance` (modos `euclidean`, `angular` y `average`), `calculate_diffuse_irradiance_isotropic`, `calculate_diffuse_irradiance_anisotropic_perez` (modelo de Perez 1993), `calculate_reflected_irradiance` (factorización LU única `LAPACKE_dgetrf` + resolución `LAPACKE_dgetrs` + producto `cblas_dgemm`), `calculate_global_irradiance`, `calculate_annual_cell_shading_metrics` y `calculate_energy_balance`.
- **Puente Python `ctypes`:** [`practice/student/radiation_model.py`](../../practice/student/radiation_model.py) consume *zero-copy* los tensores planos de `district._hipatia_flat_view` ([`practice/student/geometry_model.py`](../../practice/student/geometry_model.py)) (`T_pack_in_s ≈ 0,8–1,4 ms`), pre-aloja las matrices de salida NumPy (compartiendo `surf_unoccluded_reflected` por superficie padre), ejecuta `hipatia_rad_run` con OpenBLAS fijado a 1 hilo y enlaza vistas 1D contiguas sobre cada `cell` (`T_unpack_out_s ≈ 4,8–10,2 ms`).

### 3.1 Perfilado Python por Etapa en PC-Lab (`Intel(R) Core(TM) i5-14400F`)

Mediciones ejecutadas mediante [`benchmarks/profile_and_snapshot_rad_b1.py`](../../benchmarks/profile_and_snapshot_rad_b1.py) con `OPENBLAS_NUM_THREADS=1` y registradas en [`benchmarks/results/b1_rad_profile_python.json`](../../benchmarks/results/b1_rad_profile_python.json) (1 *warm-up* descartado; `verbose=False` con 3 repeticiones en `base` y 2 en `medium`; más 1 ejecución `verbose=True` en `base` con sobrecoste de `+0,039398 s` / `+2,49 %` en `isotropic` y `+0,092763 s` / `+2,26 %` en `anisotropic`).

| Etapa de `Hipatia Rad` | `base iso` Mediana (s) | `%` | `base aniso` Mediana (s) | `%` | `medium iso` Mediana (s) | `%` | `medium aniso` Mediana (s) | `%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `calculate_beam_irradiance` | `0,289250` | `18,26 %` | `0,301761` | `7,36 %` | `0,851410` | `15,70 %` | `0,862744` | `6,12 %` |
| `calculate_diffuse_irradiance` | `0,037655` | `2,38 %` | `2,533386` | **`61,77 %`** | `0,118614` | `2,19 %` | `8,695982` | **`61,65 %`** |
| `calculate_reflected_irradiance` | `0,988148` | **`62,40 %`** | `1,016390` | `24,78 %` | `3,941185` | **`72,66 %`** | `4,004265` | `28,39 %` |
| `calculate_global_irradiance` | `0,015893` | `1,00 %` | `0,016952` | `0,41 %` | `0,034442` | `0,63 %` | `0,031258` | `0,22 %` |
| `calculate_annual_cell_shading_metrics` | `0,214006` | `13,51 %` | `0,214443` | `5,23 %` | `0,433468` | `7,99 %` | `0,447443` | `3,17 %` |
| `calculate_energy_balance` | `0,021506` | `1,36 %` | `0,021717` | `0,53 %` | `0,045040` | `0,83 %` | `0,063171` | `0,45 %` |
| **Total `T_Python` (mediana)** | **`1,583678`** | **`100 %`** | **`4,101138`** | **`100 %`** | **`5,424166`** | **`100 %`** | **`14,104870`** | **`100 %`** |

**Análisis de cuellos de botella y escalado (`base` $\rightarrow$ `medium`):**
- En `isotropic`, `calculate_reflected_irradiance` concentra el `62,40 %` en `base` y sube al `72,66 %` (`3,99×`) en `medium` porque resolver el sistema denso $N \times N$ y multiplicar $\text{VF} \cdot J$ escala con $O(N^2 \cdot T)$, mientras que `annual_cell_shading_metrics` (`13,51 %` en `base`) penaliza al iterar en Python celda a celda sobre 12 meses.
- En `anisotropic`, el modelo de Perez (`calculate_diffuse_irradiance_anisotropic_perez`) domina ~`61,7 %` en ambas escalas (`2,53 s` $\rightarrow$ `8,70 s`, `3,43×`) al calcular `arccos`, `exp`, luminancias $(P \times T)$ y productos matriciales $(N \times P) \times (P \times T)$ sobre todos los parches y todas las horas (incluidas nocturnas y semiesfera inferior).

### 3.2 Compilación (`Release` y `Sanitize`), Auditoría de Contrato y ASAN/UBSAN

- **Configuración CMake ([`cpp/CMakeLists.txt`](../../cpp/CMakeLists.txt)):** Añade [`cpp/src/rad/hipatia_rad.cpp`](../../cpp/src/rad/hipatia_rad.cpp) a `hipatia_cpp` y el binario [`cpp/tests/test_rad_sanitize.cpp`](../../cpp/tests/test_rad_sanitize.cpp) (`test_rad_sanitize`), localizando `OpenBLAS 0.3.29` y `LAPACKE` mediante `PkgConfig` (con respaldo `find_library`/`find_path`) e incluyendo sus headers como `SYSTEM PRIVATE`. Se definen `FORCE_OPENBLAS_COMPLEX_STRUCT` y `LAPACK_COMPLEX_STRUCTURE` antes de `<cblas.h>`/`<lapacke.h>` para compatibilidad estricta con `-std=c++17 -Wall -Wextra -Werror`.
  - **Perfil `Release` (`cpp/build`):** `-O3 -Wall -Wextra -Werror` $\rightarrow$ **0 errores, 0 warnings**.
  - **Perfil `Sanitize` (`cpp/build-sanitize`):** `-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer` $\rightarrow$ **0 errores, 0 warnings**.
- **Auditoría de Contrato y Control Monohilo BLAS:**
  - `git diff` sobre `modules/`, `practice/infrastructure/`, `practice/run_practice.py` y `data/`: **0 cambios**.
  - `0` tamaños literales prohibidos (`1416`, `2832`, `5664`, `11328`, `2282`, `4652`, `9362`, `21242`, `61`, `305`, `1220`, `3050`, `8760`, `8761`) y `0` rutas `data/references/` o `expected/` en `cpp/` y `practice/student/`.
  - `os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')` antes de importar `numpy` / precargar `libhipatia_cpp.so` en `geometry_model.py` y `radiation_model.py`, reforzado con llamada débil `openblas_set_num_threads(1)` dentro de `hipatia_rad_run`, garantizando ejecución estrictamente monohilo en B1.
- **Ejecución limpia con sanitizers (`OPENBLAS_NUM_THREADS=1 ./cpp/build-sanitize/test_view_sanitize` y `test_rad_sanitize`):**
  1. **Guardas ABI (`-1..-4`) y micro-test sintético (`3` superficies / `3` celdas):** Verifica los 3 modos de directa (`euclidean`, `angular`, `average`) $\times$ 2 modelos de cielo (`isotropic`, `anisotropic-perez`), finitud total y residuo algebraico independiente `< 1e-11` sobre el sistema $3 \times 3$.
  2. **Snapshots binarios planos (`HRAD` v1, `.oracle_snapshots/rad/base_rad_isotropic_flat.bin` y `base_rad_anisotropic_flat.bin`, `322.104.584` bytes c/u):** `0` discrepancias en `beam_sun_hours`, `max_abs = 0,0` en `beam_irradiance`, errores máximos `3,052e-5` / `1,373e-4 W/m²` en `diffuse`, `4,578e-5` / `5,341e-5 W/m²` en `reflected` y `3,981e-3` / `4,850e-3 MWh` en balance energético (`tol = 0,05 MWh`).
  - **Resultado:** **0 fugas de memoria (LSAN), 0 errores de acceso (ASAN) y 0 comportamientos indefinidos (UBSAN)**.

### 3.3 Validación Micro (`.oracle_snapshots/rad/`) y Macro (`19/19 OK`)

Verificación ejecutada por [`benchmarks/measure_rad_b1.py`](../../benchmarks/measure_rad_b1.py) y almacenada en [`benchmarks/results/b1_rad_cpp_seq.json`](../../benchmarks/results/b1_rad_cpp_seq.json) (`0` NaN, `0` Inf, `exceed_count = 0` en los 14 grupos de comprobación para ambos cielos):

| Tensor / Grupo de Comprobación | Forma | Tipo | `atol` / `rtol` | `iso` `max_abs_err` (`max_rel`) | `aniso` `max_abs_err` (`max_rel`) | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `beam_irradiance` | `(1416, 8760)` | `float32` | `1e-4` / `1e-6` | `0,0` (`0,0`) | `0,0` (`0,0`) | **OK** |
| `diffuse_irradiance` | `(1416, 8760)` | `float32` | `1e-4` / `1e-6` | `3,052e-5` (`2,242e-7`) | `1,373e-4` (`4,012e-6`) | **OK** |
| `reflected_irradiance` | `(1416, 8760)` | `float32` | `1e-4` / `1e-6` | `4,578e-5` (`6,639e-7`) | `5,341e-5` (`9,323e-7`) | **OK** |
| `global_irradiance` | `(1416, 8760)` | `float32` | `1e-4` / `1e-6` | `1,221e-4` (`3,385e-7`) | `1,831e-4` (`1,229e-6`) | **OK** |
| `unoccluded_beam_irradiance` | `(1416, 8760)` | `float32` | `1e-4` / `1e-6` | `0,0` (`0,0`) | `0,0` (`0,0`) | **OK** |
| `unoccluded_diffuse_irradiance` | `(1416, 8760)` | `float32` | `1e-4` / `1e-6` | `1,526e-5` (`1,188e-7`) | `9,155e-5` (`1,292e-6`) | **OK** |
| `unoccluded_reflected_irradiance` | `(1416, 8760)` | `float32` | `1e-4` / `1e-6` | `3,052e-5` (`1,191e-7`) | `3,052e-5` (`1,188e-7`) | **OK** |
| `monthly_irradiance_metrics` | `(1416, 4, 12)` | `float32` | `0,1` / `2e-6` | `3,125e-2` (`2,343e-7`) | `1,562e-2` (`2,382e-7`) | **OK** |
| `monthly_ratio_metrics` | `(1416, 5, 12)` | `float32` | `1e-5` / `2e-6` | `3,576e-7` (`3,467e-7`) | `4,768e-7` (`3,181e-7`) | **OK** |
| `monthly_beam_sun_hours` | `(1416, 12)` | `float32` | `0` / `0` (exact) | `0,0` (`0,0`) | `0,0` (`0,0`) | **OK** |
| `annual_irradiance_metrics` | `(1416, 4)` | `float64` | `0,1` / `2e-6` | `2,200e-1` (`1,983e-7`) | `2,262e-1` (`1,693e-7`) | **OK** |
| `annual_ratio_metrics` | `(1416, 5)` | `float64` | `1e-5` / `2e-6` | `1,817e-7` (`2,241e-7`) | `1,959e-7` (`1,814e-7`) | **OK** |
| `annual_beam_sun_hours` | `(1416,)` | `float64` | `0` / `0` (exact) | `0,0` (`0,0`) | `0,0` (`0,0`) | **OK** |
| `energy_balance_mwh` | `(6,)` | `float64` | `0,05` / `1e-6` | `3,981e-3` (`5,774e-6`) | `4,850e-3` (`6,169e-6`) | **OK** |

- **Validación Macro Oficial (`python -m practice.run_practice`):** **`19/19 [OK]` (`RESULTADO GLOBAL: CORRECTO`, `0` NaN/Inf en `practice/outputs/report.json`)** superada en las 5 ejecuciones verificadas en PC-Lab sin recompilar `libhipatia_cpp.so`:

| Escala y Modelo (`--problem-size` / `--sky-model`) | `rad.global_irradiance` | `rad.components` | `rad.metrics` | `rad.global_sum` | `rad.energy_balance` (MWh) | `rad.energy_consistency` (MWh) | Checks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` ($1.416 \times 2.282$) / `isotropic` | `1,221e-4` | `1,221e-4` | `2,200e-1` | `6,104e-5` | `4,960e-3` | `4,114e-4` | **19/19 OK** |
| `base` ($1.416 \times 2.282$) / `anisotropic` | `1,831e-4` | `1,831e-4` | `2,262e-1` | `6,104e-5` | `4,850e-3` | `4,125e-4` | **19/19 OK** |
| `medium` ($2.832 \times 4.652$) / `isotropic` | `1,831e-4` | `6,104e-5` | `1,999e-1` | `6,104e-5` | `8,161e-4` | `4,100e-4` | **19/19 OK** |
| `medium` ($2.832 \times 4.652$) / `anisotropic` | `1,831e-4` | `1,068e-4` | `2,107e-1` | `6,104e-5` | `1,590e-3` | `4,110e-4` | **19/19 OK** |
| `large` ($5.664 \times 9.362$) / `anisotropic` | `1,526e-4` | `1,068e-4` | `1,949e-1` | `8,011e-5` | `2,757e-3` | `4,120e-4` | **19/19 OK** |

### 3.3b Comparativa Detallada por Subetapa: Python vs C++17 Secuencial (`PC-Lab`, `i5-14400F`)

Cruce directo de las medianas medidas en [`b1_rad_profile_python.json`](../../benchmarks/results/b1_rad_profile_python.json) (1 *warm-up* + 3 reps `base` / 2 reps `medium`) frente a [`b1_rad_cpp_seq.json`](../../benchmarks/results/b1_rad_cpp_seq.json) (1 *warm-up* + 5 reps `base` / 3 reps `medium`, `OPENBLAS_NUM_THREADS=1`, `verbose=False`):

| Configuración (`size` / `sky`) | Subetapa de `Hipatia Rad` | `T_Python` (s) | `T_C++` (s) | Desglose Interno C++17 | Aceleración |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `base` / `isotropic` | `beam_irradiance` | `0,289250` | `0,144427` | `c` externo $\times$ horas activas $K_{\text{beam}}$ | `2,00×` |
| `base` / `isotropic` | `diffuse_irradiance` | `0,037655` | `0,014804` | Factor cielo $\times$ producto exterior | `2,54×` |
| `base` / `isotropic` | `reflected_irradiance` | `0,988148` | `0,658720` | `LU = 0,036385 s` ($O(N^3)$) + `Solve+GEMM = 0,622335 s` (FP64) | `1,50×` |
| `base` / `isotropic` | `Epílogo` (`global+metrics+balance`) | `0,251405` | `0,044133` | Fusión 1 pasada L1/L2 (`0,015893 + 0,214006 + 0,021506` en Py) | **`5,70×`** |
| `base` / `anisotropic` | `beam_irradiance` | `0,301761` | `0,152522` | `c` externo $\times$ horas activas $K_{\text{beam}}$ | `1,98×` |
| `base` / `anisotropic` | `diffuse_irradiance` (Perez) | `2,533386` | `0,523125` | Compactación $P_{\text{sky}} \times T_{\text{act}}$ + DGEMM `512` | **`4,84×`** |
| `base` / `anisotropic` | `reflected_irradiance` | `1,016390` | `0,659245` | `LU = 0,040495 s` ($O(N^3)$) + `Solve+GEMM = 0,618750 s` (FP64) | `1,54×` |
| `base` / `anisotropic` | `Epílogo` (`global+metrics+balance`) | `0,253112` | `0,054603` | Fusión 1 pasada L1/L2 (`0,016952 + 0,214443 + 0,021717` en Py) | **`4,64×`** |
| `medium` / `isotropic` | `beam_irradiance` | `0,851410` | `0,290797` | `c` externo $\times$ horas activas $K_{\text{beam}}$ | `2,93×` |
| `medium` / `isotropic` | `diffuse_irradiance` | `0,118614` | `0,037847` | Factor cielo $\times$ producto exterior | `3,13×` |
| `medium` / `isotropic` | `reflected_irradiance` | `3,941185` | `2,524728` | `LU = 0,287334 s` ($O(N^3)$) + `Solve+GEMM = 2,237394 s` (FP64) | `1,56×` |
| `medium` / `isotropic` | `Epílogo` (`global+metrics+balance`) | `0,512950` | `0,110540` | Fusión 1 pasada L1/L2 (`0,034442 + 0,433468 + 0,045040` en Py) | **`4,64×`** |
| `medium` / `anisotropic` | `beam_irradiance` | `0,862744` | `0,300648` | `c` externo $\times$ horas activas $K_{\text{beam}}$ | `2,87×` |
| `medium` / `anisotropic` | `diffuse_irradiance` (Perez) | `8,695982` | `1,875515` | Compactación $P_{\text{sky}} \times T_{\text{act}}$ + DGEMM `512` | **`4,64×`** |
| `medium` / `anisotropic` | `reflected_irradiance` | `4,004265` | `2,558953` | `LU = 0,285897 s` ($O(N^3)$) + `Solve+GEMM = 2,273056 s` (FP64) | `1,56×` |
| `medium` / `anisotropic` | `Epílogo` (`global+metrics+balance`) | `0,541872` | `0,111706` | Fusión 1 pasada L1/L2 (`0,031258 + 0,447443 + 0,063171` en Py) | **`4,85×`** |

### 3.4 Conexión con las Cuestiones Clave de Defensa (B1 / B2 / B3 / B4)

1. **Desglose LU única $O(N^3)$ vs resolución horaria $O(N^2 \cdot K_{\text{rad}})$ en `reflected_irradiance`:** En Python, `np.linalg.solve(A, B)` ya ejecutaba internamente LAPACK/BLAS en `float32`, por lo que portar a C++17 monohilo **subiendo además a precisión FP64 (`double`)** permite aislar con exactitud el coste: la factorización LU única `LAPACKE_dgetrf` solo tarda **`0,0364 s`** en `base` (`4,2 %` de `T_PROC`) y **`0,2873 s`** en `medium` (`9,5 %` de `T_PROC`), mientras que la resolución `LAPACKE_dgetrs` + multiplicación `cblas_dgemm` sobre $K_{\text{rad}} = 4.129$ horas activas concentra **`0,6223 s`** (`base`) y **`2,2374 s`** (`medium`). Al quedar ya separado de Python y formulado sobre BLAS Nivel-3, en **Bloque 2 y Bloque 3** habilitar paralelismo OpenMP + OpenBLAS multihilo acelerará directamente ese `71–74 %` del cómputo (`isotropic`) sin sobresuscripción.
2. **Viabilidad FP32 en GPU RTX 3050 (Cuestión B4 — recorte 1:64 en FP64):** Durante el portado se detectaron las fronteras exactas de sensibilidad numérica: `cell_normals` cuantizadas vía `float` preservan el signo exacto en ángulos rasantes (`beam_sun_hours` `exact=True`), `ANGULAR` requiere evaluar `acos(cos_theta)` sin expansión 3D para evitar `3 / 4.025` inversiones de empate simétrico, y `RADIATION_ATOL = 1e-4 W/m²` admite tanto FP32 como FP64 en las series horarias. Por tanto, en **Bloque 4** los grandes productos matriciales y evaluaciones de Perez (`P_sky × T_act` y `W × L`) y `VF @ J` son idóneos para ejecutarse en **FP32** sobre la RTX 3050 evitando su penalización hardware **1:64 en FP64**.
3. **Eliminación de `T_pack` mediante `district._hipatia_flat_view` y prevención de sobresuscripción en B2/B3:** Reutilizar los tensores planos cacheados en `View` y compartir `surf_unoccluded_reflected` por superficie reduce `T_pack` (`pack_in + unpack_out`) a apenas **`5,6–11,6 ms`** (**`0,24–0,64 %`** de `T_C++(1)`), en contraste con `View` donde el contrato `dtype=object` exigido por `validation.py` elevaba `T_pack` al `22–27 %`. Además, fijar explícitamente `OPENBLAS_NUM_THREADS=1` + `openblas_set_num_threads(1)` garantiza que la línea base `T_C++(1)` sea estrictamente secuencial y prepara el control explícito de hilos cuando `OpenMP` y `MPI` se activen en Bloques 2 y 3.

### 3.5 Trazabilidad Multiagente del Hito 1.2 (Exclusivo Gemini de Última Generación)

| Rol / Agente | Identificador | Modelo LLM utilizado | Skills aplicadas | Entregable verificado |
| :--- | :--- | :--- | :--- | :--- |
| **0. Orquestador + 1. Analista + 2. Perfilado + 3. Dev C++17 + 4. Verificador + 6. Documentador + 7. Git Gatekeeper** | Sesión unificada PC-Lab (`i5-14400F`) | **`Orchestrator (Carbon)`** *(solo Gemini última generación; sin Claude ni alias heredados)* | `git-sync-gatekeeper`, `python-profiler-oracle`, `hipatia-contract-guard`, `cpp-flat-porting`, `numeric-validator-19`, `step-by-step-documenter` | Auditoría Hito 1.1, `b1_rad_profile_python.json`, `.oracle_snapshots/rad/*.{npz,bin}`, `hipatia_flat_types.h`, `hipatia_rad.h`, `hipatia_rad.cpp`, `test_rad_sanitize.cpp` (ASAN/UBSAN/LSAN 0 errores), `radiation_model.py`, `measure_rad_b1.py` (`b1_rad_cpp_seq.json`), `19/19 OK` (`base`, `medium`, `large`), `B1_portabilidad_cpp.md`, `ai_engineering_log.md` y push `origin/main`. |

---

## 4. Hito 1.3 — `Hipatia Thermal` (Secuencial C++17 FP64)

- **Funciones portadas en [`cpp/src/thermal/hipatia_thermal.cpp`](../../cpp/src/thermal/hipatia_thermal.cpp):** validación de contrato y finitud (`validate_thermal_contract`), descomposición en componentes conexas por BFS y pre-inversión/LU dispersa CSR de onda larga (`build_long_wave_solver`), pre-cálculo de invariantes $2 \times 2$ de conducción/convección, y bucle temporal estrictamente secuencial `0..T_th-1` en `hipatia_thermal_run` (convolución histórica CTF en 1 pasada, predictor lineal de 2 pasos, iteración acoplada de punto fijo `LongWaveRadiation` + `SurfaceBalance` y criterio simultáneo de convergencia relativa `< 0,05 %`).
- **Puente Python `ctypes`:** [`practice/student/thermal_model.py`](../../practice/student/thermal_model.py) enlaza *zero-copy* los tensores `float64` de `ThermalInput.arrays` (`T_pack_in_s ≈ 0,19–1,96 ms`), pre-aloja los 10 buffers de salida NumPy (`float64`, `int32` y `bool` compatible *zero-copy* con `uint8_t*`), invoca `hipatia_thermal_run` con `OPENBLAS_NUM_THREADS=1` (`T_proc_cpp_s`) y empaqueta el diccionario de contrato (`T_unpack_out_s ≈ 4–22 µs`).

### 4.1 Perfilado Python (`base..xlarge`) y Subetapas (`base` y `medium`) en PC-Casa (`AMD Ryzen 5 3600`)

Mediciones ejecutadas mediante [`benchmarks/profile_and_snapshot_thermal_b1.py`](../../benchmarks/profile_and_snapshot_thermal_b1.py) sin alterar `modules/`, con `OPENBLAS_NUM_THREADS=1`, y registradas en [`benchmarks/results/b1_thermal_profile_python.json`](../../benchmarks/results/b1_thermal_profile_python.json) (1 *warm-up* descartado + `5` repeticiones limpias en `base`, `3` en `medium`, `3` en `large` y `2` en `xlarge`; más 1 pasada instrumentada por subetapas en `base` y `medium`).

| Escala (`--problem-size`) | $N_{\text{th}}$ | $T_{\text{th}}$ | `ff_nnz` | `iso` Mediana `T_Python` (s) | `aniso` Mediana `T_Python` (s) | Iteraciones Punto Fijo Anuales (`iso` / `aniso`) | Media / Rango Iters por Paso |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` ($1\times$) | `61` | `8.761` | `294` | **`2,362674`** | **`2,363072`** | `29.190` / `29.189` | `3,3318` (`[1, 5]`) |
| `medium` ($5\times$) | `305` | `8.761` | `1.470` | **`3,299726`** | **`3,336648`** | `29.190` / `29.189` | `3,3318` (`[1, 5]`) |
| `large` ($20\times$) | `1.220` | `8.761` | `5.880` | **`6,519960`** | **`6,547007`** | `29.190` / `29.189` | `3,3318` (`[1, 5]`) |
| `xlarge` ($50\times$) | `3.050` | `8.761` | `14.700` | **`12,839363`** | **`13,586047`** | `29.190` / `29.189` | `3,3318` (`[1, 5]`) |

**Desglose por subetapa en Python (`base` y `medium`):**

| Subetapa de `Hipatia Thermal` | `base iso` (s) | `%` | `base aniso` (s) | `%` | `medium iso` (s) | `%` | `medium aniso` (s) | `%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `precompute_lu` (`csc_matrix` + `spla.splu`) | `0,000574` | `0,02 %` | `0,000557` | `0,02 %` | `0,001178` | `0,04 %` | `0,001203` | `0,04 %` |
| `convolution` (6 llamadas `np.einsum` / hora) | `0,240894` | `9,92 %` | `0,238737` | `9,94 %` | `0,318159` | `9,53 %` | `0,329974` | `9,85 %` |
| `longwave_rad_heat_flux` (`splu.solve` + `FF.dot`) | `0,726936` | `29,95 %` | `0,722123` | `30,07 %` | `1,301433` | **`38,98 %`** | `1,301420` | **`38,83 %`** |
| `surface_temperatures` ($N_{\text{th}}$ sistemas $2 \times 2$) | `0,677459` | `27,91 %` | `0,675331` | `28,12 %` | `0,794157` | `23,79 %` | `0,798170` | `23,82 %` |
| `loop_and_convergence_overhead` | `0,781660` | **`32,20 %`** | `0,765060` | **`31,85 %`** | `0,923949` | `27,67 %` | `0,920588` | `27,47 %` |
| **Total instrumentado (s)** | **`2,427524`** | **`100 %`** | **`2,401809`** | **`100 %`** | **`3,338877`** | **`100 %`** | **`3,351356`** | **`100 %`** |

**Diagnóstico de escalado en Python:** Aunque el número de celdas térmicas se multiplica por **$50\times$** entre `base` ($N_{\text{th}}=61$) y `xlarge` ($N_{\text{th}}=3.050$), `T_Python` solo crece **`5,43–5,75×`** (`2,36 s` $\rightarrow$ `12,84–13,59 s`). Esto ocurre porque en `base` el coste está completamente dominado por la **sobrecarga fija del intérprete Python y despachos C-API de NumPy/SciPy** a lo largo de `8.761` pasos horarios y `~29.190` iteraciones de punto fijo (`loop_and_convergence_overhead` consume el `32,2 %`, más `52.566` llamadas a `np.einsum` y decenas de reservas temporales de vectores de 61 elementos por iteración), mientras que `spla.splu` ya aprovecha la dispersión por bloques de `FF` (`ff_nnz` crece linealmente de `294` a `14.700`). Eliminar esta barrera de despacho en C++17 produce una ganancia masiva en `base` (`>22×`) y deja un escalado lineal limpio $O(N_{\text{th}})$ hacia `xlarge`.

### 4.2 Compilación (`Release` y `Sanitize`), Auditoría de Contrato y ASAN/UBSAN/LSAN

- **Configuración CMake ([`cpp/CMakeLists.txt`](../../cpp/CMakeLists.txt)):** Incorpora [`cpp/src/thermal/hipatia_thermal.cpp`](../../cpp/src/thermal/hipatia_thermal.cpp) en la librería unificada `hipatia_cpp` y define el ejecutable de verificación [`cpp/tests/test_thermal_sanitize.cpp`](../../cpp/tests/test_thermal_sanitize.cpp) (`test_thermal_sanitize`).
  - **Perfil `Release` (`cpp/build/libhipatia_cpp.so`):** `-O3 -Wall -Wextra -Werror` $\rightarrow$ **0 errores, 0 warnings**.
  - **Perfil `Sanitize` (`cpp/build-sanitize/test_thermal_sanitize`):** `-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer` $\rightarrow$ **0 errores, 0 warnings**.
- **Auditoría Independiente de Contrato (Agente 4 — `Gemini 4 Neon`):**
  - `0` modificaciones en rutas prohibidas (`modules/`, `data/`, `practice/infrastructure/`, `practice/run_practice.py`).
  - `0` constantes literales prohibidas (`1416`, `2282`, `61`, `305`, `1220`, `3050`, `8760`, `8761`, etc.) en `cpp/` y `practice/student/`.
  - `0` lecturas o referencias a `data/references/` o `expected/` desde el código del alumno.
- **Ejecución limpia con sanitizers (`ASAN / UBSAN / LSAN`):** **0 errores de memoria, 0 comportamientos indefinidos y 0 fugas** en los 3 binarios del Bloque 1 (`test_view_sanitize`, `test_rad_sanitize` micro-test sintético y `test_thermal_sanitize`):
  1. **Guardas ABI (`-1..-10`):** Verificación exhaustiva de rechazo limpio ante punteros nulos (`-1`, `-4`, `-5`), dimensiones nulas (`-2`), cotas CTF inválidas (`-3`), `hc_outdoor == 0` (`-6`), entrada `NaN` (`-7`), sistema $2 \times 2$ singular (`-8`) y matriz de onda larga singular (`-10`).
  2. **Micro-test sintético (`4` celdas / `25` pasos):** Escena acoplada (`{0, 1}` con visión mutua + `{2}`, `{3}` aisladas) verificando residuos de flujo/convección `< 1e-11` y re-ejecución con tolerancia de punto fijo estricta (`rel_tol_pct = 1e-13`, donde $T_{s,o}^{(k)} = T_{s,o}^{(k-1)}$) certificando inversión exacta $F \cdot J = E_{bs,o}(T_{s,o})$ con residuo **`lw_res = 3,411e-13`** (`< 1e-11`).
  3. **Snapshots binarios planos (`HTHM` v1, cabecera de `88` bytes, `43.175.382` bytes totales c/u en `.oracle_snapshots/thermal/base_thermal_{isotropic,anisotropic}_flat.bin`):** Error absoluto máximo sobre los 7 tensores FP64 de **`4,889e-12`** (`iso`) y **`5,855e-12`** (`aniso`) frente a `atol = 1e-8`, con **`iter_diff = 0`** y **`conv_mismatches = 0`**.

### 4.3 Validación Micro (`.oracle_snapshots/thermal/`), Oficial `10/10` (`base..xlarge`) y Macro (`19/19 OK`)

Verificación ejecutada por [`benchmarks/measure_thermal_b1.py`](../../benchmarks/measure_thermal_b1.py) y almacenada en [`benchmarks/results/b1_thermal_cpp_seq.json`](../../benchmarks/results/b1_thermal_cpp_seq.json) (`0` NaN, `0` Inf, `exceed_count = 0` en las 10 salidas para ambos modelos de cielo):

| Tensor de Salida (`Thermal`) | Forma (`base`) | Tipo | `atol` / `rtol` | `iso` `max_abs_err` (`max_rel`)* | `aniso` `max_abs_err` (`max_rel`)* | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `surface_temperature_indoor` | `(8761, 61)` | `float64` | `1e-8` / `1e-9` | `8,633e-13` (`4,605e-14`) | `9,130e-13` (`4,783e-14`) | **OK** |
| `surface_temperature_outdoor` | `(8761, 61)` | `float64` | `1e-8` / `1e-9` | `2,487e-13` (`1,689e-14`) | `2,949e-13` (`1,711e-14`) | **OK** |
| `surface_heat_flux_indoor` | `(8761, 61)` | `float64` | `1e-8` / `1e-9` | `1,705e-12` (`1,697e-8`) | `1,847e-12` (`8,895e-9`) | **OK** |
| `surface_heat_flux_outdoor` | `(8761, 61)` | `float64` | `1e-8` / `1e-9` | `4,889e-12` (`8,564e-9`) | `5,855e-12` (`8,893e-10`) | **OK** |
| `surface_radiant_heat_flux` | `(8761, 61)` | `float64` | `1e-8` / `1e-9` | `9,663e-13` (`1,700e-8`) | `7,958e-13` (`2,064e-8`) | **OK** |
| `surface_long_radiant_heat_flux` | `(8761, 61)` | `float64` | `1e-8` / `1e-9` | `9,663e-13` (`1,700e-8`) | `7,958e-13` (`2,064e-8`) | **OK** |
| `surface_radiosity` | `(8761, 61)` | `float64` | `1e-8` / `1e-9` | `1,705e-12` (`3,431e-15`) | `1,990e-12` (`4,439e-15`) | **OK** |
| `number_iterations` | `(8761,)` | `int32` | `1` / `0` | **`0,0`** (`0,0`) | **`0,0`** (`0,0`) | **OK** |
| `convergence_indoor` | `(8761,)` | `bool` | `0` / `0` (exact) | **`0,0`** (`0,0`) | **`0,0`** (`0,0`) | **OK** |
| `convergence_outdoor` | `(8761,)` | `bool` | `0` / `0` (exact) | **`0,0`** (`0,0`) | **`0,0`** (`0,0`) | **OK** |

*\*Nota sobre `max_rel` en flujos térmicos:* En instantes donde un flujo de calor cruza por valores cercanos a `0 W/m²` (p. ej. `~5e-5 W/m²`), una diferencia absoluta de `~1e-12 W/m²` produce un cociente relativo `~2e-8`, quedando igualmente **3 a 4 órdenes de magnitud por debajo** de la cota combinada `atol + rtol * |ref|` (`1e-8 W/m²`, `exceed_count = 0`).

- **Validación Oficial `_validate_thermal` (`10/10 [OK]` en todas las escalas `base..xlarge`):** Certificada directamente contra `data/references` oficiales dentro de `measure_thermal_b1.py` para las **8 combinaciones** (`base`, `medium`, `large` y `xlarge` con $N_{\text{th}} = 3.050$, tanto en `isotropic` como en `anisotropic`), obteniendo `10/10 [OK]` con `max_abs_error <= 4,775e-12` (`iso`) y `<= 5,514e-12` (`aniso`), `0` diferencias en `number_iterations` y `0` fallos de convergencia.
- **Validación Macro Oficial Completa (`python -m practice.run_practice` con `View + Rad + Thermal` en C++17):** Superada con **`19/19 [OK]` (`RESULTADO GLOBAL: CORRECTO`, `0` NaN/Inf)** sin recompilar `libhipatia_cpp.so` en las **6 configuraciones** `base` (`iso`/`aniso`), `medium` (`iso`/`aniso`) y `large` (`iso`/`aniso`). *(Nota de entorno en PC-Casa: la máquina WSL2 dispone de `7,7 GiB` de RAM física asignada, insuficiente para alojar simultáneamente las matrices completas de `View+Rad` en `xlarge` ($11.328 \times 21.242$); por ello, `Thermal xlarge` ($N_{\text{th}} = 3.050$) se valida íntegramente `10/10 [OK]` mediante `_validate_thermal` en PC-Casa y la ejecución conjunta `19/19` de `xlarge` queda reservada para PC-Lab / clúster).*

### 4.3b Comparativa por Subetapa y Escalado: Python vs C++17 Secuencial (`PC-Casa`, `Ryzen 5 3600`)

Desglose interno instrumentado en C++17 (`collect_stage_timings = 1` en [`b1_thermal_cpp_seq.json`](../../benchmarks/results/b1_thermal_cpp_seq.json)) a través de las cuatro escalas de problema, junto con la aceleración directa por subetapa frente a [`b1_thermal_profile_python.json`](../../benchmarks/results/b1_thermal_profile_python.json) en `base` y `medium`:

| Escala / Cielo | `T_precompute` C++ (s) | `T_convolution` C++ (s) | `T_longwave` C++ (s) | `T_surface_balance` C++ (s) | `T_convergence` C++ (s) | `T_PROC` Instr. C++ (s) | Aceleraciones Subetapa vs Python (`pre` / `conv` / `lw` / `sb` / `loop`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` / `iso` ($N_{\text{th}}=61$) | `0,000161` | `0,031718` | `0,048165` | `0,010823` | `0,010223` | `0,109795` | `3,57×` / `7,59×` / `15,09×` / **`62,59×`** / **`76,46×`** |
| `base` / `aniso` ($N_{\text{th}}=61$) | `0,000136` | `0,031172` | `0,048391` | `0,009735` | `0,010078` | `0,107872` | `4,10×` / `7,66×` / `14,92×` / **`69,37×`** / **`75,91×`** |
| `medium` / `iso` ($N_{\text{th}}=305$) | `0,000639` | `0,155379` | `0,226722` | `0,043388` | `0,048324` | `0,496395` | `1,84×` / `2,05×` / `5,74×` / **`18,30×`** / **`19,12×`** |
| `medium` / `aniso` ($N_{\text{th}}=305$) | `0,000578` | `0,156102` | `0,226729` | `0,043482` | `0,048122` | `0,496364` | `2,08×` / `2,11×` / `5,74×` / **`18,36×`** / **`19,13×`** |
| `large` / `iso` ($N_{\text{th}}=1.220$) | `0,003605` | `0,634102` | `0,913458` | `0,168327` | `0,193453` | `1,986571` | *(Escalado lineal C++: $4{,}00\times$ vs `medium`)* |
| `large` / `aniso` ($N_{\text{th}}=1.220$) | `0,003723` | `0,626802` | `0,966106` | `0,206706` | `0,191604` | `2,106488` | *(Escalado lineal C++: $4{,}24\times$ vs `medium`)* |
| `xlarge` / `iso` ($N_{\text{th}}=3.050$) | `0,021062` | `1,583703` | `2,490202` | `0,543732` | `0,479075` | `5,451213` | *(Escalado lineal C++: $2{,}74\times$ vs `large` para $2{,}5\times$ celdas)* |
| `xlarge` / `aniso` ($N_{\text{th}}=3.050$) | `0,018624` | `1,625181` | `2,540982` | `0,572488` | `0,482010` | `5,565407` | *(Escalado lineal C++: $2{,}64\times$ vs `large` para $2{,}5\times$ celdas)* |

En C++17, una vez eliminado el overhead del intérprete, `longwave` (`~44–46 %` de `T_PROC`) y `convolution` (`~29–32 %` de `T_PROC`) dominan limpiamente el tiempo de cómputo y **escalan de forma estrictamente lineal $O(N_{\text{th}})$** de `61` a `3.050` celdas gracias a la representación CSR por componentes conexas.

### 4.4 Conexión con las Cuestiones Clave de Defensa (B2 / B3 / B4)

1. **Dependencia histórica *loop-carried* e imposibilidad de paralelizar el eje temporal (`step = 0..8760`):** En cada paso horario `step`, la convolución conductiva CTF lee `h = min(step, n_roots)` estados horarios previos (`step - h .. step - 1`, con `n_roots = 19` raíces activas sobre la ventana histórica de `n_coeff = 100` horas) de las 4 matrices de salida (`surface_temperature_indoor/outdoor` y `surface_heat_flux_indoor/outdoor`), mientras que el predictor lineal inicializa el punto fijo como $2 T_{\text{step}-1} - T_{\text{step}-2}$. Esta dependencia *loop-carried* estricta impide evaluar dos horas cualesquiera en paralelo: el paralelismo dentro de `Thermal` solo es legal en el **eje espacial `N_th`**.
2. **Penalización de ~15.000+ barreras anuales en `base` (`~0,10 s`) vs punto de cruce espacial en `medium..xlarge` (`0,50–6,11 s`, Bloque 2 y Bloque 3):** A lo largo de los `8.761` pasos horarios se ejecutan `29.189–29.190` iteraciones de punto fijo (`~3,33` iteraciones/hora), y el criterio de convergencia `all_out_ok && all_in_ok` exige una reducción global sobre las `N_th` celdas antes de decidir si avanzar de iteración o de hora. Paralelizar el eje espacial con OpenMP introduce por tanto **decenas de miles de barreras/sincronizaciones por año** (al menos `8.761` en convolución + `~29.190` en el punto fijo; >`15.000` barreras anuales incluso fusionando fases). En escala `base` ($N_{\text{th}} = 61$), todo el año secuencial en C++17 tarda únicamente **`0,0969–0,1074 s`** (~`11–12 µs` por hora y ~`3,3 µs` por iteración), por lo que el coste de sincronización de barrera entre hilos superaría el trabajo útil por hilo. En cambio, en `medium` ($N_{\text{th}} = 305$, **`0,5000–0,5441 s`**), `large` ($N_{\text{th}} = 1.220$, **`2,1061–2,1917 s`**) y `xlarge` ($N_{\text{th}} = 3.050$, **`5,7081–6,1110 s`**), la carga aritmética espacial crece $5\times$ a $50\times$ manteniendo constante el número de barreras (`29.190` iters), lo que justifica incorporar en el **Bloque 2** una cláusula condicional `if (n_cells >= threshold)` y, en el **Bloque 3**, solapar toda la Rama 2 (`Thermal`) en paralelo con la Rama 1 (`View -> Rad`) mediante MPI.
3. **Obligatoriedad de `double` (FP64) estricto frente al recorte 1:64 FP64 de la GPU NVIDIA RTX 3050 (Bloque 4):** El validador oficial impone sobre `Thermal` tolerancias `atol = 1e-8`, `rtol = 1e-9`, coincidencia booleana exacta de convergencia al `0,05 %` y diferencia máxima de $\pm 1$ iteración. En precisión simple `float` (`FP32`, $\epsilon_{\text{mach}} \approx 1{,}19 \times 10^{-7}$), solo convertir y elevar $T_K^4 = (T_{s,o} + 273{,}15)^4$ sobre `~300 K` introduce errores de redondeo de $\sim 3{,}6 \times 10^{-5}\text{ K}$ y $> 10^{-4}\text{ W/m}^2$ (violando `atol = 1e-8` por **más de tres órdenes de magnitud** y desincronizando el contador `number_iterations`). Dado que la GPU del laboratorio (**NVIDIA RTX 3050**) tiene sus unidades `FP64` recortadas en proporción **1:64** respecto a `FP32` y además sufriría la latencia secuencial de ~`29.190` pasos acoplados, `Thermal` debe ejecutarse en **CPU FP64**, reservando la GPU en el Bloque 4 para los kernels masivamente paralelos en FP32 de `View` y `Rad`.

### 4.5 Trazabilidad Multiagente del Hito 1.3 (Exclusivo Gemini de Última Generación)

| Rol / Agente | Identificador | Modelo LLM utilizado | Skills aplicadas | Entregable verificado |
| :--- | :--- | :--- | :--- | :--- |
| **0. Agente Orquestador + 1. Analista y Arquitecto de Memoria Plana** | `00_orquestador` / `01_analista_arquitecto` | **`Orchestrator (Carbon)`** (`gemini-pro-orchestrator`) | `git-sync-gatekeeper`, `hipatia-contract-guard`, `cpp-flat-porting` | Sync-In PC-Casa, análisis estático de `modules/hipatia_thermal/`, diseño del contrato plano FP64 `hipatia_thermal.h` (`-1..-11`) y estrategia CSR por componentes conexas BFS + preservación IEEE-754 en convolución CTF. |
| **2. Agente de Línea Base y Perfilado** | `02_linea_base_perfilado` | **`Gemini 4 Neon`** (`gemini-4-neon`) | `python-profiler-oracle`, `hipatia-contract-guard` | `benchmarks/profile_and_snapshot_thermal_b1.py`, perfilado `base..xlarge` + subetapas `base`/`medium` (`b1_thermal_profile_python.json`) y snapshots `.oracle_snapshots/thermal/base_thermal_{isotropic,anisotropic}_{snapshot.npz,flat.bin}` (`HTHM` v1). |
| **3. Desarrollador C++ / HPC** | `03_desarrollador_cpp_hpc` | **`Gemini 4 Carbon`** (`gemini-4-carbon`) | `cpp-flat-porting`, `hipatia-contract-guard` | `hipatia_thermal.h`, `hipatia_thermal.cpp` (BFS + inversión CSR `uint32_t`, CTF 1 pasada con `__restrict__`, invariantes $2 \times 2$), `test_thermal_sanitize.cpp`, `practice/student/thermal_model.py` y compilación `Release`/`Sanitize` con 0 warnings. |
| **4. Verificador Numérico y Auditor** | `04_verificador_auditor` | **`Gemini 4 Neon`** (`gemini-4-neon`) | `numeric-validator-19`, `hipatia-contract-guard` | Auditoría independiente de 4 etapas (`PASS` global): contrato limpio, `ASAN/UBSAN/LSAN` 0 errores/fugas, `benchmarks/measure_thermal_b1.py` (`b1_thermal_cpp_seq.json`), `10/10 [OK]` `_validate_thermal` (`base..xlarge`) y macro `19/19 [OK]` (`base..large`, `iso`/`aniso`). |
| **6. Documentador Paso a Paso** | `06_documentador_paso_a_paso` | **`Gemini 4 Carbon`** (`gemini-4-carbon`) | `step-by-step-documenter` | Cierre del Bloque 1 en `docs/memoria/B1_portabilidad_cpp.md`, actualización de defensa en `docs/memoria/B5_metodologia_experimentacion_e_ia.md`, creación de `docs/memoria/B1_resumen_divulgativo.md` y relevo a Bloque 2 en `.agents/logs/ai_engineering_log.md`. |

---

## 5. Justificación de Rediseños Algorítmicos Drásticos respecto a Python

> [!IMPORTANT]
> Todo rediseño algorítmico que se aparte significativamente de la estructura Python de `modules/` debe quedar justificado aquí antes de validar el hito.

### 5.1 Rediseños Estructurales y de Memoria en `Hipatia View` (Hito 1.1)

1. **CSR plano para vértices y triángulos sin padding (`TriBaryCSR`, `ObsTriCache`) + cortocircuito `foot_inside` en distancia punto-triángulo:**
   - **Qué hacía la referencia Python:** [`ray_tracing.py`](../../modules/hipatia_view/ray_tracing.py) alojaba tensores densos `(N, n_tri_max, 3)` rellenando con ceros y `tri_valid=False` las celdas con menos triángulos que el máximo global. Por su parte, [`_point_to_triangle_distances`](../../helpers/geometry_helper.py#L1467-L1521) evaluaba vectorizadamente los 3 bordes de cada triángulo antes de seleccionar `np.where(foot_inside, plane_distance, edge_distance)`.
   - **Qué se rediseñó en C++17:** Se emplean offsets CSR estrictos (`cell_vert_offsets`/`cell_verts`, `cell_tri_offsets`/`cell_tris`) sin *padding*, precomputando `TriBaryCSR` de tamaño exacto $T_{\text{tri}}$ y una caché local `ObsTriCache` por celda obstáculo; dentro de `point_to_tri_dist_3d`, si las coordenadas baricéntricas del pie perpendicular cumplen `wa, wb, wc >= -1e-12`, retorna inmediatamente `plane_dist` evitando calcular distancias a las 3 aristas.
   - **Equivalencia matemática y validación (19/19):** Mismas ecuaciones proyectivas y tolerancias (`kTriDistEps = 1e-12`, `kTriEdgeTol = 1e-7`); validado con `0 / 3.231.312` discrepancias en `viewed_surfaces` y `0,0` error en `view_factors`.
   - **Ganancia de complejidad y tiempo:** Reduce consumo de memoria y mejora localidad L1/L2 en celdas arbitrariamente poligonales (clave en `medium..xlarge`) y ahorra 3 proyecciones de segmento + raíces cuadradas en todos los puntos interiores.

2. **Bucketing monotónico $O(N + N_{cc})$ por `orig_idx` (*counting sort* de 2 pasadas) + prefiltro CSR de superficies (`comp_orig_surfs`):**
   - **Qué hacía la referencia Python:** [`obstacles_precalculation.py`](../../modules/hipatia_view/obstacles_precalculation.py) escaneaba `np.flatnonzero(compare_surfaces[cell_parent_indices, obs_surf_idx] & cell_is_valid)` sobre todas las $N$ celdas para cada superficie obstáculo y, al terminar el doble bucle, ordenaba globalmente los $N_{cc}$ pares con `np.argsort(cc_origin.astype(np.int64) * n_cells + cc_obstacle, kind='stable')` en $O(N_{cc} \log N_{cc})$.
   - **Qué se rediseñó en C++17:** Se construyen índices CSR `surf_valid_cell_offsets`/`surf_valid_cells` y `comp_orig_surf_offsets`/`comp_orig_surfs` para recorrer únicamente las celdas válidas de superficies potencialmente visibles. Al iterar `obs_idx` en orden estrictamente creciente `0..N-1`, los pares en `cc_pairs` quedan ordenados por `obs_idx`; después, un *counting sort* estable en dos pasadas (`cc_offsets` $\rightarrow$ `bucketed_cc`) agrupa por `orig_idx` manteniendo `obs_idx` ascendente en cada cubo.
   - **Equivalencia matemática y validación (19/19):** Produce exactamente el mismo orden `(orig_idx, obs_idx)` exigido por los grupos de `F2.6` y por los desempates de `ray_tracing`.
   - **Ganancia de complejidad y tiempo:** Rebaja el prefiltrado de superficies de $O(S \cdot N)$ a solo pares comparables y la ordenación de pares de $O(N_{cc} \log N_{cc})$ a tiempo lineal **$O(N + N_{cc})$**.

3. **Preservación exacta de `py_fmod`, decisión `az_wrap` en FP64, orden de pasadas `run1`/`run2` y `std::stable_sort` `(patch, surface)` + selección mínima `<` en `ray_tracing`:**
   - **Qué hacía la referencia Python:** [`prepare_cells.py`](../../modules/hipatia_view/prepare_cells.py) aplicaba residuo módulo divisor `(np.pi - x) % (2 * np.pi)` (distinto de `std::fmod` para argumentos negativos) debido a que $\tan(\theta_n)$ amplifica errores ULP en muros casi verticales; `obstacles_precalculation.py` evaluaba `az_wrap` en `float64` antes de convertir los límites de ventana a `float32`; y `ray_tracing.py` expandía `run1`/`run2`, filtraba colisiones en aristas compartidas con `np.unique(pair_patch * n_surfaces + surface, return_index=True)` y elegía el impacto más cercano mediante `np.lexsort((t, pair_patch))`.
   - **Qué se rediseñó en C++17:** Se implementó `py_fmod` con semántica exacta de Python para `prepare_cells` y acimutes, se evalúa `az_wrap` en `double` antes de truncar a `float`, se ejecutan explícitamente Pasada 1 (`run1` sobre todos los candidatos) antes de Pasada 2 (`run2` sobre candidatos `az_wrap`), se agrupan impactos mediante `std::stable_sort` por clave `patch * n_surfaces + surface` (preservando la prioridad `run1` antes de `run2` en aristas) y se toma el menor `t` con `<` estricto.
   - **Equivalencia matemática y validación (19/19):** Evita discrepancias por sensibilidad numérica en muros verticales y garantiza `0 / 3.231.312` diferencias exactas en `viewed_surfaces` y `0,0` error en `transmissivity_patches`.
   - **Ganancia de complejidad y tiempo:** Sustituye expansiones temporales masivas de arrays (`np.repeat`, `np.unique`, `np.lexsort`) por dos pasadas ligeras con un vector compacto `hits` reutilizado por celda origen.

4. **Fusión directa de `calculate_weights_sky_patches` + `calculate_view_factors` leyendo `viewed_labels` secuencialmente:**
   - **Qué hacía la referencia Python:** [`calculate_weights_sky_patches.py`](../../modules/hipatia_view/calculate_weights_sky_patches.py) materializaba en memoria una matriz booleana `(N, P)` por comprensión de listas Python (`[[v == 'sky' ...]]`) y un producto completo `cell_normals @ patch_dirs.T` de tamaño `(N, P)` incluyendo parches `sink`, mientras [`calculate_view_factors.py`](../../modules/hipatia_view/calculate_view_factors.py) volvía a recorrer `viewed_surfaces` generando 5 máscaras booleanas `(P,)` por celda y usando `np.add.at`.
   - **Qué se rediseñó en C++17:** Ambas etapas se fusionan al final de `hipatia_view_run` leyendo `viewed_labels` directamente en memoria contigua sin asignar ninguna matriz booleana ni `cos_theta` intermedia: primero se acumulan `view_factors` fila a fila en `double` (`sink_acc`, `sky_acc`, contribuciones de celda) omitiendo `SELF`/`NONE`, y luego se recorren únicamente los $P/2$ parches de cielo (`sky_indices`) evaluando el producto escalar en ejes `[E, U, -N]` solo cuando `viewed_labels[c * P + p] == HIPATIA_LABEL_SKY`.
   - **Equivalencia matemática y validación (19/19):** Idéntica aritmética en `double` (`max_abs_err = 8,674e-19` en `weights_sky_patches` y `0,0` en `view_factors`).
   - **Ganancia de complejidad y tiempo:** Elimina asignaciones $O(N \cdot P)$ temporales y reduce a la mitad el cálculo de productos escalares de cielo, contribuyendo decisivamente a la reducción total en `base` (`2,0906 s` $\rightarrow$ `0,1418 s` de cómputo neto) y `medium` (`6,7375 s` $\rightarrow$ `0,5327 s`).

5. **Desempaquetado `ctypes` *zero-copy* en salida + LUT *chunked* de 256 filas (`geometry_model.py`):**
   - **Qué hacía la referencia Python:** Los submodelos Python consumen los atributos `district.patches_data`, `cell.viewed_surfaces` (`dtype=object`), `cell.transmissivity_patches`, `cell.weights_sky_patches` y `district.urban_surfaces_view_factors`. Construir elemento a elemento millones de etiquetas de objeto en Python sería un cuello de botella prohibitivo.
   - **Qué se rediseñó en el puente Python:** Los 8 buffers NumPy se pre-alojan en [`practice/student/geometry_model.py`](../../practice/student/geometry_model.py) para que C++ escriba sin copias (*zero-copy*); `transmissivity_patches`, `weights_sky_patches[:, cell_idx]` y `view_factors` se enlazan como vistas directas sin copia. Para poblar `cell.viewed_surfaces` tal como exige el validador oficial ([`practice/infrastructure/validation.py`](../../practice/infrastructure/validation.py)), se utiliza una tabla de búsqueda `lut` (`[None, 'sink', 'sky', 'self', 0..N-1]`) aplicada por bloques de 256 filas (`lut[viewed_labels[s:e] + 4]`); adicionalmente se cachean los buffers nativos en `district._hipatia_flat_view` para que `Rad` en Hito 1.2 lea directamente los arrays planos sin re-empaquetar objetos `dtype=object`.
   - **Equivalencia matemática y validación (19/19):** Conserva exactamente los tipos de objeto exigidos por el validador y `modules/hipatia_rad/` (`0 / 3.231.312` discrepancias).
   - **Ganancia de complejidad y tiempo:** Acota la reconstrucción completa de `3,23 M` etiquetas en `base` a `0,0305 s` y de `13,17 M` en `medium` a `0,1303 s`, manteniendo el cumplimiento estricto de `validation.py` y evitando cualquier coste de re-empaquetado `View -> Rad` en Hito 1.2.

### 5.2 Rediseños Estructurales y Algebraicos en `Hipatia Rad` (Hito 1.2)

1. **Factorización LU única `LAPACKE_dgetrf` en `LAPACK_COL_MAJOR` + compactación de columnas activas $K_{\text{rad}}$ (`LAPACKE_dgetrs` + `cblas_dgemm`) en `reflected_irradiance`:**
   - **Qué hacía la referencia Python:** [`reflected_irradiance.py`](../../modules/hipatia_rad/reflected_irradiance.py) ensamblaba la matriz $A = I - \text{diag}(\rho)\cdot\text{VF}$ en `float32` y llamaba a `np.linalg.solve(A, B)` sobre las $T = 8.760$ columnas completas del año (incluidas $\sim 4.631$ horas nocturnas/nulas con lado derecho idénticamente cero). Asimismo, al pasar matrices *row-major* desde C a `LAPACK_ROW_MAJOR`, `liblapacke` reserva buffers temporales y transpone internamente $A$ ($N \times N$) y $B$ ($N \times K$).
   - **Qué se rediseñó en C++17:** Se construye $A$ directamente en `double` (FP64) con disposición nativa **`LAPACK_COL_MAJOR`** (`A_col[col * N + row]`), se factoriza **una sola vez** con `LAPACKE_dgetrf` ($O(N^3)$) y se filtra dinámicamente el subconjunto de columnas horarias activas $K_{\text{rad}} = 4.129$ ($47{,}1\ \%$ de $T$) donde existe al menos una celda con $\rho_c (E_{\text{beam},c,t} + E_{\text{diff},c,t}) \neq 0$. A continuación se resuelve `LAPACKE_dgetrs` en `LAPACK_COL_MAJOR` sin transposiciones ocultas, se libera inmediatamente `A_col`/`ipiv` antes de construir `vf_f64` para contener el pico de RAM en `large`/`xlarge`, y se calcula $R_{\text{act}} = \text{VF} \cdot J_{\text{act}}$ con un único `cblas_dgemm` (y `0,0f` en columnas inactivas).
   - **Equivalencia matemática y validación (19/19):** Puesto que $A$ es invertible y $A^{-1}\mathbf{0} = \mathbf{0}$ exactamente, compactar las columnas nulas es algebraicamente idéntico al sistema completo; resolver en FP64 mejora el condicionamiento en escalas altas y cumple `RADIATION_ATOL = 1e-4 W/m²` con `max_abs_err = 4,578e-5` (`iso`) y `5,341e-5 W/m²` (`aniso`) frente al oráculo `float32`.
   - **Ganancia de complejidad y tiempo:** Reduce a menos de la mitad ($47{,}1\ \%$) los FLOPs de `dgetrs` + `dgemm` ($O(N^2 \cdot K_{\text{rad}})$ frente a $O(N^2 \cdot T)$), elimina copias/transposiciones ocultas en LAPACKE y rebaja el coste total de `reflected` de `0,988 s` $\rightarrow$ `0,659 s` (`base`) y `3,941 s` $\rightarrow$ `2,525 s` (`medium`) incluso subiendo la precisión de FP32 a FP64.

2. **Compactación espacio-temporal ($P_{\text{sky}} \times T_{\text{act}}$) y `cblas_dgemm` por bloques de celdas (`cell_block = 512`) en `diffuse_irradiance_anisotropic_perez`:**
   - **Qué hacía la referencia Python:** [`diffuse_irradiance.py`](../../modules/hipatia_rad/diffuse_irradiance.py) evaluaba la distribución luminosa de Perez (`arccos`, dos `exp`) sobre la matriz completa $(P \times T)$ —incluyendo todos los parches del suelo (`elev <= 0`) y las horas nocturnas o sin DHI— y luego materializaba productos densos sobre los $P$ parches completos.
   - **Qué se rediseñó en C++17:** Se compactan las horas activas $T_{\text{act}}$ donde `(float(solar_elev) >= float(min_solar_elevation)) && (float(diffuse_horiz) > 0)` y se evalúa la luminancia escalada $L_{\text{scaled}} = l_{vi} \cdot K$ únicamente sobre los $P_{\text{sky}} = P/2$ parches del hemisferio superior (verificando dinámicamente si algún parche inferior tuviera $\tau > 0$ en escenas sintéticas para mantener generalidad total). Después, los pesos $W_{\text{occ}}$ y $W_{\text{unocc}}$ se construyen y multiplican mediante `cblas_dgemm` por bloques de hasta `512` celdas manteniendo alta eficiencia de caché L3 y acotando la memoria temporal en `large`/`xlarge`. Se conserva explícitamente la cuantización 1D `float` de entrada de Python en los vectores solares para mantener fidelidad numérica en las transiciones de *bins* de claridad $\varepsilon$.
   - **Equivalencia matemática y validación (19/19):** Como los parches de suelo tienen $\tau = 0$ y las horas inactivas devuelven irradiancia nula por contrato, la compactación es matemáticamente exacta (`max_abs_err = 1,373e-4` en `diffuse_irradiance`, `9,155e-5` en `unoccluded_diffuse_irradiance`, `exceed_count = 0` frente a `19/19`).
   - **Ganancia de complejidad y tiempo:** Reduce en un factor $\sim 4{,}24\times$ el número de evaluaciones trigonométricas/exponenciales y operaciones de GEMM ($P/2 \times 0{,}47 T$), acelerando `diffuse (aniso)` de `2,533 s` $\rightarrow$ `0,523 s` (`4,84×` en `base`) y de `8,696 s` $\rightarrow$ `1,876 s` (`4,64×` en `medium`) en un solo hilo.

3. **Reutilización *zero-copy* de `district._hipatia_flat_view`, compartición por superficie de `unoccluded_reflected_irradiance` y epílogo fusionado (`global` + `metrics` + `energy_balance`):**
   - **Qué hacía la referencia Python:** Reconstruía matrices de transmisividad y normales celda a celda en cada submodelo, replicaba `unoccluded_reflected_irradiance` en `N` copias, ejecutaba 3 recorridos separados para `global_irradiance`, `annual_cell_shading_metrics` (con bucles Python por celda $\times$ 12 meses) y `energy_balance`, e indexaba cientos de miles de arrays pequeños.
   - **Qué se rediseñó en C++17 y el puente Python:** `geometry_model.py` expone directamente los buffers planos ya alojados en `district._hipatia_flat_view` (`T_pack_in_s ≈ 0,0008 s`); C++ calcula `surf_unoccluded_reflected` de tamaño $(S \times T)$ en lugar de $(N \times T)$ (compartido por vista *zero-copy* entre celdas hermanas) y fusiona el cómputo de `global_irradiance`, la acumulación en `double` de las 10 métricas mensuales/anuales y la reducción horaria del balance energético en un único barrido secuencial por celda en caché L1/L2.
   - **Equivalencia matemática y validación (19/19):** Mismas ecuaciones de balance y métricas; `0` discrepancias exactas en `beam_sun_hours`, `6,104e-5 W/m²` máximo en `global_sum` y `< 0,005 MWh` en `energy_balance`.
   - **Ganancia de complejidad y tiempo:** Reduce el epílogo de `0,251 s` (`base`) / `0,513 s` (`medium`) en Python a **`0,044–0,055 s`** (`base`) y **`0,111–0,112 s`** (`medium`), reduciendo al mismo tiempo `T_pack` al `0,24–0,64 %` del tiempo total de `Rad`.

### 5.3 Rediseños Estructurales y Algebraicos en `Hipatia Thermal` (Hito 1.3)

1. **Descomposición en componentes conexas del grafo de `FF` (BFS) + pre-inversión CSR por componente (`m = 1` escalar, `2 <= m <= 1024` vía `LAPACKE_dgetrf` + `LAPACKE_dgetri`, *fallback* `LAPACKE_dgetrs` si `m > 1024`) + producto `FF · J` en CSR con índices `uint32_t`:**
   - **Qué hacía la referencia Python:** [`long_wave_radiation.py`](../../modules/hipatia_thermal/long_wave_radiation.py) convertía `view_factor_matrix` a `scipy.sparse.csc_matrix`, construía $F = I + \text{diag}(\varepsilon - 1)\cdot\text{FF}$ y pre-factorizaba una LU dispersa global con `scipy.sparse.linalg.splu` (o invertía una matriz densa completa $N_{\text{th}} \times N_{\text{th}}$ si SciPy no estaba disponible). Después, en cada una de las `~29.190` iteraciones anuales cruzaba la frontera Python/SciPy para ejecutar `_lu_solver.solve(Ebs_o)` y `_FF.dot(J)`.
   - **Qué se rediseñó en C++17:** En `build_long_wave_solver` ([`cpp/src/thermal/hipatia_thermal.cpp`](../../cpp/src/thermal/hipatia_thermal.cpp)), sin depender de librerías dispersas externas, se comprime `FF` a formato CSR con índices de columna compactos `uint32_t` (`ff_row_offsets`, `ff_cols`, `ff_vals`), se pre-calculan las sumas por fila `ff_row_sums` y se extraen mediante búsqueda en anchura (**BFS**) las componentes conexas del grafo no dirigido de visión mutua (`FF[i,j] != 0 || FF[j,i] != 0`) en tiempo $O(N_{\text{th}} + \text{nnz}(\text{FF}))$. Aprovechando que $F$ es diagonal por bloques sobre dichas componentes (recintos/patios independientes y superficies sin acoplamiento mutuo): (a) si $m = 1$, la inversa es el escalar exacto $1 / (1 + (\varepsilon_u - 1)\text{FF}_{u,u})$; (b) si $2 \le m \le 1024$ (`kMaxExplicitInvCompSize`), el sub-bloque $m \times m$ se ensambla en `LAPACK_COL_MAJOR`, se factoriza con `LAPACKE_dgetrf` y se invierte explícitamente **una sola vez al año** con `LAPACKE_dgetri`, empaquetando sus entradas no nulas en una matriz inversa global CSR (`inv_row_offsets`, `inv_cols` en `uint32_t`, `inv_vals`); y (c) si en una escena arbitraria apareciera una componente acoplada gigante $m > 1024$, se almacena automáticamente como `LuComponent` y se resuelve con `LAPACKE_dgetrs` evitando reservar $O(m^2)$ denso. Dentro del bucle de punto fijo, tanto $J = F^{-1} E_{bs,o}$ como $\text{FF}\cdot J$ se evalúan como productos matriz-vector CSR contiguos en caché L1/L2.
   - **Equivalencia matemática y validación (19/19):** La inversa de una matriz diagonal por bloques es exactamente la suma directa de las inversas de sus bloques, $(\bigoplus_c F_c)^{-1} = \bigoplus_c F_c^{-1}$. Verificado con residuo `lw_res = 3,411e-13` a precisión máquina en `test_thermal_sanitize`, error máximo `1,705e-12` (`iso`) / `1,990e-12 W/m²` (`aniso`) en `surface_radiosity` frente a `atol = 1e-8`, `10/10 [OK]` en `base..xlarge` y `19/19 [OK]` en `base..large`.
   - **Ganancia de complejidad y tiempo:** Evita productos densos $O(N_{\text{th}}^2)$ por iteración manteniendo complejidad lineal $O(\text{nnz}(F^{-1}) + \text{nnz}(\text{FF}))$ al escalar de `61` a `3.050` celdas, reduce un `50 %` el ancho de banda de índices de columna con `uint32_t` frente a `size_t`, completa todo el pre-cálculo en `0,14–0,16 ms` (`base`) / `18,6–21,1 ms` (`xlarge`), y acelera `longwave_rad_heat_flux` de `0,727 s` $\rightarrow$ **`0,048 s` (`15,09×`)** en `base` y de `1,301 s` $\rightarrow$ **`0,227 s` (`5,74×`)** en `medium`.

2. **Convolución CTF fusionada en 1 pasada `row-major` (`k` externo $\times$ `j` contiguo con `__restrict__`) preservando la parentización IEEE-754 exacta `(ea - eb_o) - ed_i` y `(eb_i + ec) - ed_o`:**
   - **Qué hacía la referencia Python:** [`surface_balance.py`](../../modules/hipatia_thermal/surface_balance.py) invocaba en cada paso horario **6 llamadas independientes** a `np.einsum('ij,ij->j', ...)` (`52.566` llamadas anuales), releyendo de memoria las mismas ventanas históricas `Ts_i[p-h:p]`, `Ts_o[p-h:p]` y coeficientes `Coeff_b`/`Coeff_d`, para después restar/sumar los vectores resultantes como `(ea - eb_o) - ed_i` y `(eb_i + ec) - ed_o`.
   - **Qué se rediseñó en C++17:** Se fusionan las 6 contracciones en un único recorrido `row-major` con bucle externo sobre los `h = min(step, n_roots)` retardos activos (`k = 0..h-1`) y bucle interno vectorizable sobre celdas contiguas (`j = 0..n_cells-1`) usando punteros calificados con `__restrict__`, leyendo cada fila histórica y de coeficientes una única vez desde caché. Para evitar desviaciones de redondeo IEEE-754 que pudieran alterar el umbral de parada `0,05 %` tras miles de pasos acoplados, se mantienen los 6 acumuladores por columna (`ea`, `eb_o`, `ed_i`, `eb_i`, `ec`, `ed_o`) y se aplica al cierre del paso exactamente la misma parentización `(ea[j] - eb_o[j]) - ed_i[j]` y `(eb_i[j] + ec[j]) - ed_o[j]`.
   - **Equivalencia matemática y validación (19/19):** Reproducibilidad numérica exacta del orden de reducción por columna de NumPy, logrando **`0` diferencias en `number_iterations` en los `8.761` pasos** y errores máximos de flujo `< 5,9e-12 W/m²` (`atol = 1e-8`).
   - **Ganancia de complejidad y tiempo:** Elimina lecturas repetidas de memoria e invocaciones a `einsum`, acelerando `convolution` de `0,241 s` $\rightarrow$ **`0,0317 s` (`7,59×`)** en `base` y de `0,318 s` $\rightarrow$ **`0,155 s` (`2,05×`)** en `medium`.

3. **Pre-cálculo fuera del bucle anual de invariantes $2 \times 2$ (`A, B, C, D, 1/det`) de `SurfaceBalance` y evaluación directa `(tk * tk) * (tk * tk)`:**
   - **Qué hacía la referencia Python:** `SurfaceBalance.surface_temperatures` recomputaba en cada una de las `~29.190` iteraciones anuales el determinante `detCoeff = (Coeff_a0 + hc_i)*(Coeff_c0 - hc_o) + Coeff_b0**2`, los vectores `A, B, C, D` y el recíproco `1 / detCoeff`, además de evaluar `Ts_o_Kelvin**4` mediante exponenciación genérica de arrays en `rad_heat_flux`.
   - **Qué se rediseñó en C++17:** Como `coeff_a0`, `coeff_b0`, `coeff_c0`, `hc_indoor` y `hc_outdoor` son invariantes en el tiempo, `sb_A`, `sb_B`, `sb_C`, `sb_D` y `sb_inv_det = 1.0 / det` se calculan **una sola vez** al inicio de `hipatia_thermal_run` (comprobando `det != 0.0`, código `-8`). En cada iteración de punto fijo, el sistema $2 \times 2$ y los flujos `qs_i`/`qs_o` se resuelven en una única pasada lineal en registros, y $T_K^4$ se evalúa en dos multiplicaciones exactas `tk2 = tk * tk; tk2 * tk2`.
   - **Equivalencia matemática y validación (19/19):** `sb_inv_det` preserva exactamente el escalado `1 / detCoeff` de la referencia y `(tk * tk) * (tk * tk)` evita errores trascendentales de `std::pow`, obteniendo `max_abs_err < 9,2e-13 °C` en temperaturas superficiales.
   - **Ganancia de complejidad y tiempo:** Suprime `29.190` divisiones vectoriales FP64 y reservas intermedias por año, reduciendo `surface_temperatures` de `0,677 s` $\rightarrow$ **`0,0108 s` (`62,59×`)** en `base` y de `0,794 s` $\rightarrow$ **`0,0434 s` (`18,30×`)** en `medium`.

4. **Puente `ctypes` *zero-copy* directo sobre `float64`/`int32`/`bool` NumPy (`T_pack ≈ 0,19–2,67 ms`), reutilización de *scratch* sin `malloc` en el bucle anual y guardas ABI `-1..-11`:**
   - **Qué hacía la referencia Python:** Creaba decenas de arrays temporales por iteración dentro de `surface_temperatures`, `rad_heat_flux` y el criterio de parada `np.all(relative_error < 0.05)`, acumulando `0,782 s` (`32,2 %` del total en `base`) solo en gestión del bucle y test de convergencia.
   - **Qué se rediseñó en C++17 y [`practice/student/thermal_model.py`](../../practice/student/thermal_model.py):** El adaptador Python verifica contigüidad C de las matrices `float64` sin copiar, pre-aloja las 10 salidas NumPy en sus tipos definitivos (`np.float64`, `np.int32` y `dtype=bool` de 1 byte escrito directamente como `0`/`1` vía `uint8_t*`) y transfiere únicamente punteros a C++. Dentro de `hipatia_thermal_run`, todos los vectores auxiliares (`h_i..ebs_o`) se reservan una única vez antes del bucle anual (**`0` llamadas a `malloc`/`new` en las `8.761` horas**) bajo la protección de las guardas ABI `-1..-11`.
   - **Equivalencia matemática y validación (19/19):** Auditado con `ASAN/UBSAN/LSAN` (`0` fugas, `0` errores) y `0` discrepancias en convergencia e iteraciones.
   - **Ganancia de complejidad y tiempo:** Rebaja la sobrecarga de bucle/convergencia de `0,782 s` $\rightarrow$ **`0,0102 s` (`76,46×`)** en `base` y mantiene `T_pack` entre **`0,19 ms` y `2,67 ms`** (**`0,01–0,20 %`** del tiempo total de `Thermal` desde `base` hasta `xlarge`).

---

## 6. Desglose de Tiempos Secuenciales (`T_pack` vs `T_PROC`) y Ganancia de Lenguaje

Mediciones reproducibles en [`benchmarks/results/b1_view_cpp_seq.json`](../../benchmarks/results/b1_view_cpp_seq.json) (Hito 1.1, **PC-Casa** AMD Ryzen 5 3600), [`benchmarks/results/b1_rad_cpp_seq.json`](../../benchmarks/results/b1_rad_cpp_seq.json) (Hito 1.2, **PC-Lab** Intel Core i5-14400F con `OPENBLAS_NUM_THREADS=1`) y [`benchmarks/results/b1_thermal_cpp_seq.json`](../../benchmarks/results/b1_thermal_cpp_seq.json) (Hito 1.3, **PC-Casa** AMD Ryzen 5 3600 con `OPENBLAS_NUM_THREADS=1`), todas con 1 *warm-up* descartado, `5` repeticiones en `base` y `3` repeticiones en `medium`/`large`/`xlarge`, `verbose=False`. Cada columna reporta la mediana estadística independiente de sus repeticiones (`T_pack = T_pack_in + T_unpack_out`). Para rigor experimental (Tema 4), cada $G_{\text{lang}}$ compara `T_Python` y `T_C++(1)` medidos sobre la **misma máquina**.

| Submodelo (Entorno de medida) | `T_Python` (s) | `T_pack` Python$\leftrightarrow$C++ (s) | `T_PROC` C++17 (s) | `T_C++(1)` Total (s) | Ganancia de Lenguaje $G_{\text{lang}} = T_{\text{Py}} / T_{\text{C++}(1)}$ | Checks Oficiales |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `View` (`base`, $1.416 \times 2.282$, PC-Casa) | `2,0906` | `0,0507` (`0,0187` in + `0,0305` out) | `0,1418` | `0,1895` | **`11,04×`** total / **`14,74×`** cómputo | **19/19 OK** (`iso` & `aniso`) |
| `View` (`medium`, $2.832 \times 4.652$, PC-Casa) | `6,7375` | `0,1565` (`0,0263` in + `0,1303` out) | `0,5327` | `0,6976` | **`9,66×`** total / **`12,65×`** cómputo | **19/19 OK** (`iso` & `aniso`) |
| `Rad (iso)` (`base`, $1.416 \times 8.760$, PC-Lab) | `1,5837` | `0,0056` (`0,0008` in + `0,0048` out) | `0,8725` | `0,8793` | **`1,80×`** total / **`1,82×`** cómputo | **19/19 OK** |
| `Rad (aniso)` (`base`, $1.416 \times 8.760$, PC-Lab) | `4,1011` | `0,0059` (`0,0008` in + `0,0050` out) | `1,4013` | `1,4076` | **`2,91×`** total / **`2,93×`** cómputo | **19/19 OK** |
| `Rad (iso)` (`medium`, $2.832 \times 8.760$, PC-Lab) | `5,4242` | `0,0106` (`0,0014` in + `0,0092` out) | `3,0133` | `3,0260` | **`1,79×`** total / **`1,80×`** cómputo | **19/19 OK** |
| `Rad (aniso)` (`medium`, $2.832 \times 8.760$, PC-Lab) | `14,1049` | `0,0116` (`0,0014` in + `0,0102` out) | `4,8327` | `4,8463` | **`2,91×`** total / **`2,92×`** cómputo | **19/19 OK** |
| `Thermal (iso)` (`base`, $61 \times 8.761$, PC-Casa) | `2,3627` | `0,0002` (`0,000204` in + `0,000004` out) | `0,1055` | `0,1074` | **`22,00×`** total / **`22,39×`** cómputo | **19/19 OK** (`10/10` Thermal) |
| `Thermal (aniso)` (`base`, $61 \times 8.761$, PC-Casa) | `2,3631` | `0,0002` (`0,000187` in + `0,000004` out) | `0,0956` | `0,0969` | **`24,39×`** total / **`24,71×`** cómputo | **19/19 OK** (`10/10` Thermal) |
| `Thermal (iso)` (`medium`, $305 \times 8.761$, PC-Casa) | `3,2997` | `0,0002` (`0,000244` in + `0,000004` out) | `0,5390` | `0,5441` | **`6,06×`** total / **`6,12×`** cómputo | **19/19 OK** (`10/10` Thermal) |
| `Thermal (aniso)` (`medium`, $305 \times 8.761$, PC-Casa) | `3,3366` | `0,0002` (`0,000198` in + `0,000004` out) | `0,4939` | `0,5000` | **`6,67×`** total / **`6,76×`** cómputo | **19/19 OK** (`10/10` Thermal) |
| `Thermal (iso)` (`large`, $1.220 \times 8.761$, PC-Casa) | `6,5200` | `0,0006` (`0,000555` in + `0,000022` out) | `2,1723` | `2,1917` | **`2,97×`** total / **`3,00×`** cómputo | **19/19 OK** (`10/10` Thermal) |
| `Thermal (aniso)` (`large`, $1.220 \times 8.761$, PC-Casa) | `6,5470` | `0,0003` (`0,000284` in + `0,000004` out) | `2,0865` | `2,1061` | **`3,11×`** total / **`3,14×`** cómputo | **19/19 OK** (`10/10` Thermal) |
| `Thermal (iso)` (`xlarge`, $3.050 \times 8.761$, PC-Casa) | `12,8394` | `0,0027` (`0,001277` in + `0,000005` out) | `5,6426` | `5,7081` | **`2,25×`** total / **`2,28×`** cómputo | **10/10 OK** (`_validate_thermal`)* |
| `Thermal (aniso)` (`xlarge`, $3.050 \times 8.761$, PC-Casa) | `13,5860` | `0,0020` (`0,001957` in + `0,000005` out) | `5,7094` | `6,1110` | **`2,22×`** total / **`2,38×`** cómputo | **10/10 OK** (`_validate_thermal`)* |

*\*En `xlarge`, `Thermal` ($N_{\text{th}} = 3.050$) supera los `10/10` checks oficiales en PC-Casa (WSL2 con `7,7 GiB` RAM, donde no se lanza `View+Rad` completo en `xlarge` para evitar agotamiento de memoria).*

### 6.1 Cierre Global del Bloque 1 (`View + Rad + Thermal` Secuencial C++17)

Con la finalización del Hito 1.3 queda **100 % completado el Bloque 1** del reto:
- **Portabilidad nativa integral y memoria plana 1D/CSR:** Los tres modelos físicos del simulador (`Hipatia View`, `Hipatia Rad` y `Hipatia Thermal`) se ejecutan íntegramente en `C++17` dentro de `libhipatia_cpp.so`, expuestos mediante contratos C puros (`extern "C"`) sin ninguna dimensión literal fijada en código y con compilación limpia (`0` warnings bajo `-Wall -Wextra -Werror`) tanto en `Release` (`-O3`) como en `Sanitize`.
- **Seguridad de memoria y fidelidad numérica certificadas:** Los tres ejecutables de auditoría (`test_view_sanitize`, `test_rad_sanitize` y `test_thermal_sanitize`) superan `ASAN`, `UBSAN` y `LSAN` con **`0` errores y `0` fugas**. La ejecución conjunta `python -m practice.run_practice` con los tres puentes `ctypes` activos alcanza **`19/19 [OK]` (`RESULTADO GLOBAL: CORRECTO`, `0` NaN/Inf)** en `base`, `medium` y `large` (`isotropic` y `anisotropic`), más **`10/10 [OK]`** oficial en `Thermal xlarge` ($N_{\text{th}} = 3.050$).
- **Línea base secuencial `T_C++(1)` rigurosa para los Bloques 2, 3 y 4:** Al haber fijado `OPENBLAS_NUM_THREADS=1` y medido por separado `T_pack` frente a `T_PROC`, las ganancias de lenguaje $G_{\text{lang}}$ (`11,04×` en `View base`, `1,80×`/`2,91×` en `Rad base` y `22,00×`/`24,39×` en `Thermal base`) quedan estrictamente desacopladas del **Speedup paralelo real** $S_N = T_{\text{C++}(1)} / T_{\text{C++}(N)}$ que se abordará a partir del **Bloque 2 (OpenMP en CPU)**.
