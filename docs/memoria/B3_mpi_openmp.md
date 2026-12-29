# B3 — Orquestación Híbrida MPI + OpenMP (Solapamiento DAG y Multinodo)

> [!NOTE]
> Documento vivo del **Bloque 3 (2,00 pts, mín. 1,00)**. Implementa y certifica funcionalmente la orquestación híbrida **MPI + OpenMP** de **Rama 1 (`View -> Rad`) || Rama 2 (`Thermal`)** en la rama `b3-mpi-openmp`. Las mediciones funcionales de paridad se verificaron en **PC-Casa** (`AMD Ryzen 5 3600`, `6C/12T`, `7,72 GiB` RAM, Open MPI `5.0.7`); las tablas de escalado multinodo oficial quedan **pendientes de ejecución en los 4 nodos WSL2 del laboratorio (`4 × Intel Core i5-14400F`, `40C/64T` totales + `4× RTX 3050`)**.

---

## 1. Arquitectura de Orquestación MPI + OpenMP

La implementación vive íntegramente en C++17 + MPI (`cpp/include/hipatia_mpi.h`, `cpp/src/mpi/hipatia_mpi.{h,cpp}`, `hipatia_view.cpp`, `hipatia_rad.cpp`, `omp_utils.h`) sin depender de `mpi4py`, expuesta vía `ctypes` (`RTLD_GLOBAL`) desde `practice/student/{geometry_model,radiation_model,thermal_model,execution}.py`. Cuando `world_size == 1` (sin `mpirun`), la ruta secuencial/OpenMP de B1–B2 se preserva con **sobrecarga MPI cero** (inicialización perezosa de `MPI_Init_thread(..., MPI_THREAD_FUNNELED, ...)` solo si existen variables de entorno MPI).

### 1.1 Dos estrategias de solapamiento DAG (`HIPATIA_MPI_STRATEGY`)
- **`pipelined` *(defecto)*:** Todos los rangos `0..P-1` cooperan en `View -> Rad` repartiendo filas de celdas y columnas activas de radiosidad. Después, **Rango `P-1`** ejecuta `Thermal` con OpenMP mientras **Rango `0`** desempaqueta las salidas Python de `View -> Rad` (`defer_unpack=True` en **todos** los rangos para mantener simetría contractual).
- **`dag_split`:** En `t = 0` se cachea una única vez el subcomunicador `g_dag_vr_comm` (`MPI_Comm_split` en `hipatia_mpi_prepare_strategy()`). Los rangos `0..P-2` resuelven `View -> Rad` mientras el **Rango `P-1`** arranca **`Thermal` inmediatamente desde `t = 0`**.

### 1.2 Control anti-sobresuscripción y fix de afinidad OpenMPI 5 + `libgomp`
- **Regla estricta:** $\text{local\_size} \times \text{OMP\_NUM\_THREADS} \le N_{\text{lógicos}}$ (`16` por nodo Lab `i5-14400F` WSL2, `12` en PC-Casa `Ryzen 5 3600`), con `OPENBLAS_NUM_THREADS=1`.
- **Detección de afinidad real (`omp_utils.h`):** `compute_os_logical_cpus()` y `detect_affinity_physical_cores()` usan `sched_getaffinity(0)` en Linux y escalan proporcionalmente bajo la topología virtualizada `8×2` de Hyper-V en WSL2 (`sysfs` `(physical_package_id, core_id)` en CPUs simétricas / Linux nativo).
- **Fix previo a `dlopen` (`_configure_mpi_process_affinity()`):** OpenMPI 5 aplica por defecto `--bind-to core` (1 núcleo físico por rango) y `libgomp` cachea `sched_getaffinity(0)` en su constructor ELF al hacer `dlopen`. `geometry_model.py` ensancha la máscara de cada rango local a un subconjunto **disjunto** de núcleos físicos **antes** de `_preload_lib()`, y protege la recompilación CMake bajo `mpirun` con `fcntl.flock` sobre `cpp/build/.hipatia_build.lock`.
- **Cierre seguro (`hipatia_mpi_abort`):** Ante cualquier excepción en un rango, `execution.py` fija `_MPI_ABORTED = True` (inhibiendo `MPI_Finalize()` en `atexit`) e invoca `MPI_Abort(MPI_COMM_WORLD, 1)` para impedir bloqueos indefinidos.

### 1.3 Instrumentación separada `T_COM` vs `T_PROC`
Cada fase (`view`, `rad`, `thermal`) registra en `LAST_MPI_TIMINGS` de forma independiente:
- `T_pack_in_s`, `T_proc_cpp_s` (`T_PROC`), `T_comm_mpi_s` (`T_COM`: colectivas/punto a punto en C++), `T_unpack_out_s`, junto a `T_execute_models_s`, `local_size`, `omp_threads_per_rank` y `phys_cores_per_rank`.
- Los buffers grandes se transfieren en fragmentos $\le 512\text{ MiB}$ (`mpi_bcast_bytes`, `mpi_send_bytes`, `mpi_recv_bytes`, `mpi_gatherv_bytes`, `mpi_allgatherv_bytes`, `mpi_alltoallv_f64`, `mpi_alltoallv_f32`) con punteros *dummy* seguros bajo UBSAN para rangos de longitud `0`.

---

## 2. Justificación Formal de 4 Rediseños Algorítmicos respecto a Python / B2

1. **Caché interna C++ *zero-copy* `MpiViewRadCache` entre `View` y `Rad`:**
   - **Qué cambia:** Tras ejecutar `hipatia_view_run_mpi`, cada rango retiene en C++ sus trozos locales (`patch_data`, `a_all`, `transmissivity_local`, `view_factors`) sin pasar por Python ni replicar $N \times P$ entre procesos.
   - **Equivalencia e impacto `19/19`:** Los rangos de `Rad` leen exactamente los mismos valores generados por `View` (salvo `f_sink_local` / `f_sky_local`, copiados antes de liberar `cache.view_factors` para evitar *use-after-free*). Paridad `1P vs 3MPI = 0,0`.
   - **Ganancia:** Elimina serialización Python y reduce tráfico de red en `N × P` entre modelos.
2. **Reparto por filas en `View` + `MPI_Allgatherv` de `fully_covered_cells` y transposición OpenMP local:**
   - **Qué cambia:** Cada rango procesa `[c_start, c_end)` (`obstacles`, `ray_tracing`, `view_factors`, `weights_sky_patches`) con transposición OpenMP local en `weights_sky_patches`, compartiendo únicamente el vector compacto `fully_covered_cells` (`N` bytes) para preservar `F2.5` exacto.
   - **Equivalencia e impacto `19/19`:** `sw_diff=0`, `lbl_diff=0`, `tau_max=0,0`, `vf_max=0,0`, `w_max=0,0`.
   - **Ganancia:** Escalabilidad espacial de las fases más costosas (`ray_tracing`, `view_factors`) con coste de sincronización acotado.
3. **Redistribución de columnas activas de radiosidad en `Rad` mediante doble `MPI_Alltoallv`:**
   - **Qué cambia:** En lugar de replicar las `8.760` horas completas en red, los rangos intercambian únicamente las columnas horarias activas $K_{\text{rad}}$ (`beam_active` / diurnas) con dos llamadas `MPI_Alltoallv` alrededor de `LAPACKE_dgetrs` + `cblas_dgemm`, sincronizando además `patch_need_occ` (`MPI_Allreduce`) en Perez y reduciendo el balance energético en orden determinista `0..vr_size-1`.
   - **Equivalencia e impacto `19/19`:** `beam_max=0,0`, `diff_max=0,0`, `refl_max=0,0`, `glob_max=0,0`, `eb_diff_J=0,0`.
   - **Ganancia:** Paraleliza la etapa dominante de `Rad` evitando tráfico en horas nocturnas vacías.
4. **No fragmentar `Thermal` por red; solapamiento completo con `pipelined` / `dag_split`:**
   - **Qué cambia:** `Thermal` no se distribuye vía MPI entre nodos; se ejecuta íntegro con OpenMP en el último rango (`P-1`) y sincroniza los 10 arrays + 6 tiempos hacia el rango `0` (o todos si `gather_to_all=1`) en una sola transferencia (`tags 400..410`).
   - **Equivalencia e impacto `19/19`:** `f64_max=0,0`, `iter_diff=0`, `conv_diff=0`.
   - **Ganancia:** Evita `~29.190` mensajes de red anuales que destruirían el tiempo neto (`~1,15 s` en `xlarge` con `10T` físicos en Lab).

---

## 3. Certificación Funcional Actual (`PC-Casa`) y Resultados Pendientes (`PC-Lab`)

### 3.1 Certificación funcional en `PC-Casa` (`Ryzen 5 3600`, `6C/12T`, `Open MPI 5.0.7`, `base`)
- **Validación oficial `19/19 [OK]`:**
  - `mpirun -np 2` (`pipelined`, `base`, `anisotropic`): **`RESULTADO GLOBAL: CORRECTO` (`19/19`)**.
  - `HIPATIA_MPI_STRATEGY=dag_split mpirun -np 3` (`base`, `anisotropic`): **`RESULTADO GLOBAL: CORRECTO` (`19/19`)**.
  - `mpirun -np 3` (`pipelined`, `base`, `isotropic`): **`RESULTADO GLOBAL: CORRECTO` (`19/19`)**.
- **Paridad bit-a-bit `1 proceso vs 3 rangos MPI` (`base`, `anisotropic`):**
  - `View`: `sw_diff=0`, `lbl_diff=0`, `tau_max=0,0`, `vf_max=0,0`, `w_max=0,0`.
  - `Rad`: `beam_max=0,0`, `diff_max=0,0`, `refl_max=0,0`, `glob_max=0,0`, `eb_diff_J=0,0`.
  - `Thermal`: `f64_max=0,0`, `iter_diff=0`, `conv_diff=0` (`indoor` y `outdoor`).
- **Desglose funcional de ejemplo (`HIPATIA_MPI_BENCHMARK=1 mpirun -np 3`, `pipelined`, `base`, `anisotropic`, `1` nodo compartido `local_size=3`, `4` hilos OMP/rango, `2` físicos/rango, `T_execute_models_s = 1,6528 s`):**
  - `View`: `T_pack_in = 0,0275 s`, `T_PROC = 0,0919 s`, `T_COM = 0,0273 s`, `T_unpack_out = 0,0345 s`.
  - `Rad`: `T_pack_in = 0,0024 s`, `T_PROC = 0,9192 s`, `T_COM = 0,4260 s`, `T_unpack_out = 0,0114 s`.
  - `Thermal`: `T_pack_in = 0,0000 s`, `T_PROC = 0,1302 s`, `T_COM = 0,0996 s`, `T_unpack_out = 0,0000 s`.
- **Sanitizers y panel de control:** `test_{view,rad,thermal}_sanitize` (`ASAN/UBSAN/LSAN`) superados con **`0` fugas y `0` errores**; panel [`check_control.sh`](../../check_control.sh) ampliado a **8 controles** (añadido `[Control 6/8]`: `B3.1` binario/estático + `B3.2` dinámico MPI).

*(Nota: estas cifras de `PC-Casa` sirven **únicamente** para certificar corrección funcional y ausencia de bloqueos/fugas; en un único PC las comunicaciones MPI atraviesan memoria compartida local y no representan el rendimiento multinodo del clúster).*

### 3.2 Resultados Experimentales Multinodo Oficiales (Clúster 4 Nodos Lab `i5-14400F` WSL2)

| Escala | Nodos / Rangos MPI | Estrategia | `OMP_NUM_THREADS` | `T_COM` (s) | `T_PROC` (s) | `T_Total` (s) | Speedup $S_{\text{nodes}}$ | Eficiencia $E_{\text{nodes}}$ | Checks (`19/19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | — *(pendiente Lab 4 nodos)* | — | — | — | — | — | — | — | — |
| `medium` | — *(pendiente Lab 4 nodos)* | — | — | — | — | — | — | — | — |
| `large` | — *(pendiente Lab 4 nodos)* | — | — | — | — | — | — | — | — |
| `xlarge` | — *(pendiente Lab 4 nodos)* | — | — | — | — | — | — | — | — |

---

## 4. Instrucción de 1 Solo Comando para Medir en el Clúster del Laboratorio (4 Nodos)

Para el protocolo de llegada al aula y la configuración paso a paso de los 4 PCs Windows + WSL2 (red `mirrored`, firewall, SSH puerto `2222`, `/tmp/hostfile_lab.txt`, escalera de pruebas y resolución de fallos en OpenMPI 5), consulta la **[Guía Operativa de Laboratorio — Clúster de 4 Nodos WSL2](Guia_laboratorio_cluster_4_nodos_B3.md)**.

Con los 4 nodos sincronizados (`./check_control.sh --quick` en todos) y `/tmp/hostfile_lab.txt` listo:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python benchmarks/measure_mpi_b3.py \
  --hostfile /tmp/hostfile_lab.txt \
  --ranks 1,2,3,4 \
  --sizes base,medium,large,xlarge \
  --skies isotropic,anisotropic \
  --strategies pipelined,dag_split \
  --warmups 1 --repeats 5 --resume
```

*(Si existen varias interfaces virtuales en los nodos, añade `--if-include <eth_o_CIDR>`; si no se declara `Port 2222` en `~/.ssh/config`, añade `--ssh-port 2222`. `--resume` permite reanudar sin repetir configuraciones ya completadas en `b3_mpi_raw.csv`).*

Esto genera automáticamente en `benchmarks/results/`:
- `b3_mpi_raw.csv` y `b3_mpi_results.json` (con $G_{\text{lang}}$ reutilizado solo si `cpu_model` coincide con `Intel(R) Core(TM) i5-14400F`, $S_{\text{core}}$, $S_{\text{nodes}}$ y $E_{\text{nodes}}$).
- 3 gráficas `matplotlib` en `benchmarks/results/plots/`:
  - `b3_mpi_strong_scaling_boxplots.png`
  - `b3_mpi_tproc_vs_tcom_breakdown.png`
  - `b3_mpi_gustafson_scaled_efficiency.png`

*(En equipos de desarrollo con `< 14 GiB` RAM, `--quick-dry-run` guarda exclusivamente en `benchmarks/results/beta_pc_casa/` con sufijo `_beta_casa` sin contaminar los resultados oficiales).*
