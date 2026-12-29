# Bitácora General de Incidencias Humano–IA y Decisiones de Ingeniería (Defensa Oral — Bloques 0 a 5)

> [!NOTE]
> Documento vivo y transversal para defensa oral mantenido de forma continua en cada hito o cambio del proyecto junto a [`.agents/logs/ai_engineering_log.md`](../../.agents/logs/ai_engineering_log.md), [`B0_arquitectura_y_entorno.md`](B0_arquitectura_y_entorno.md), [`B1_portabilidad_cpp.md`](B1_portabilidad_cpp.md) y [`B2_openmp_cpu.md`](B2_openmp_cpu.md).

**Contexto rápido para el tribunal:** A lo largo de los distintos bloques del Reto Hipatia hemos trabajado con un flujo multiagente sincronizado entre dos equipos (**PC-Casa** `AMD Ryzen 5 3600` y **PC-Lab** `Intel Core i5-14400F` con GPU `RTX 3050`), combinando desarrollo C++17/HPC con verificación independiente. Esta bitácora registra cronológicamente tanto las **incidencias de usuario, cuotas, entorno y hardware** como los **errores o suposiciones erróneas de la propia IA** que fueron cazados, corregidos y verificados antes de consolidar cada fase.

---

## Fase 0 — Arranque, Descompresión y Sincronización Inicial en WSL2

1. **Descarga partida de Google Drive incompleta y mezcla de pares ZIP (`-001.zip` vs `-002.zip`):**
   - **Qué ocurrió:** Inicialmente solo estaba presente el lote `105031Z-1-002.zip` (faltaban `26` ficheros `.py`) y después quedaron mezclados archivos de lotes distintos (`105031Z` vs `123249Z`), faltando aún `15` archivos `.py` necesarios para `run_practice`.
   - **Solución:** Se verificó la integridad CRC (`testzip() -> None`) del par completo `123249Z-1-001.zip` + `-002.zip` (`300` entradas combinadas, `0` `.py` ausentes) y se extrajo de forma limpia.
2. **Anidamiento en subcarpeta `Reto/`, flujos NTFS `:Zone.Identifier` y fallo SSH hacia GitHub:**
   - **Qué ocurrió:** El paquete quedó inicialmente anidado bajo `Reto/`, Windows añadió flujos alternativos `:Zone.Identifier` y `git push` fallaba por `Permission denied (publickey)` al no existir clave SSH configurada.
   - **Solución:** Se aplanó la estructura oficial en la raíz, se limpió y bloqueó `*:Zone.Identifier` en [`.gitignore`](../../.gitignore) y se conmutó el remoto a HTTPS autenticado con `gh`.

---

## Fase 1 (Bloque 1) — Paso de Python a C++17 Secuencial

### 1.1 Problemas originados por cuotas, cuotas de modelos o entorno Multi-PC
1. **Límite de cuota en Claude y uso inicial de alias antiguos (`Hito 1.1`):**
   - **Qué ocurrió:** Al arrancar `View`, la cuota de tokens de Claude estaba agotada/restringida y en las primeras delegaciones se usaron alias genéricos antiguos (`pro` y `flash`).
   - **Solución:** Se actualizaron [`AGENTS.md`](../../AGENTS.md) y [`B5_metodologia_experimentacion_e_ia.md`](B5_metodologia_experimentacion_e_ia.md) para prohibir tanto Claude como los alias heredados, fijando exclusivamente modelos Google Gemini de última generación (`Orchestrator Carbon` y familia `Gemini 4`).
2. **Fricciones al alternar entre PC-Casa y PC-Lab:**
   - **Qué ocurrió:** Las carpetas `cpp/build-sanitize/` no estaban inicialmente ignoradas en Git, en la raíz de PC-Lab quedó olvidado un archivo vacío llamado `python`, y algunas tablas tenían rutas absolutas locales de una sola máquina.
   - **Solución:** Se blindó [`.gitignore`](../../.gitignore) con `cpp/build-*/`, se eliminó el fichero residual antes de perfilar `Rad` y se normalizaron las referencias a rutas relativas portables.
3. **Techo de memoria RAM (`7,72 GiB`) en WSL2 de PC-Casa al probar `xlarge` (`Hito 1.3`):**
   - **Qué ocurrió:** Ejecutar `View + Rad` en escala `xlarge` ($11.328$ celdas $\times$ $21.242$ parches) superaba los `7,72 GiB` asignados a WSL2 en Casa.
   - **Solución:** Se certificó el simulador completo `19/19 OK` hasta `large` en Casa y `Thermal xlarge` (`3.050` muros) de forma independiente (`10/10 OK`), reservando `View+Rad xlarge` para PC-Lab (`15,54 GiB` RAM).

### 1.2 Problemas técnicos y numéricos cazados a los modelos de IA en B1
4. **Primera versión de `View` funcional pero "sucia" en cronometraje y defensas (`Hito 1.1`):**
   - **El fallo del modelo:** La librería compartida se compilaba/cargaba de forma que podía contaminar `execute_models`, faltaban guardas defensivas de monotonicidad e índice (`rc=-8`, `rc=-9`) y no había caché compartida hacia `Rad`.
   - **Corrección:** Se movió `_preload_lib()` a la importación, se añadieron las guardas ABI y se expuso `district._hipatia_flat_view` para enlace *zero-copy*.
5. **Esquinas desordenadas y signo del módulo `%` en `View` (`Hito 1.1`):**
   - **El fallo:** Usar `.vertices` en lugar de `perimeter_polygon.coordinates` habría generado polígonos retorcidos; además, `std::fmod` en C++ difiere en signo de `%` de Python para ángulos negativos, amplificando redondeos en $\tan(\theta_n)$ sobre muros verticales.
   - **Corrección:** Se leyó el perímetro ordenado y se implementó `py_fmod` + `std::stable_sort` logrando **`0 / 3.231.312` discrepancias**.
6. **Choque `_Complex` C99 bajo `-std=c++17 -Werror`, OpenBLAS multihilo oculto y 4 sutilezas FP32/FP64 en `Rad` (`Hito 1.2`):**
   - **El fallo:** OpenBLAS/LAPACKE fallaba en C++17 estricto por `_Complex`; OpenBLAS abría hilos internos en pruebas monohilo; y faltaba replicar cuantización `float` en normales y entradas de Perez, `acos` directo en modo angular y disposición `LAPACK_COL_MAJOR`.
   - **Corrección:** Se añadieron macros de compatibilidad en [`CMakeLists.txt`](../../cpp/CMakeLists.txt), bloqueo explícito `openblas_set_num_threads(1)` + `OPENBLAS_NUM_THREADS=1` y ordenación `LAPACK_COL_MAJOR`, acertando `19/19` y el balance energético (`< 0,005 MWh`).
7. **Falsa alarma en un test escrito por la propia IA y riesgo de reordenación IEEE-754 en `Thermal` (`Hito 1.3`):**
   - **El fallo:** [`test_thermal_sanitize.cpp`](../../cpp/tests/test_thermal_sanitize.cpp) comparaba la temperatura de la iteración `k` con la radiosidad de `k-1` cuando la parada es `0,05 %`; y reordenar sumas `(ea - eb_o) - ed_i` podía cambiar el contador entero de iteraciones al acumular `8.761` pasos.
   - **Corrección:** Se añadió un segundo pase estricto (`1e-13`) en el test verificando `lw_res = 3,411e-13` y se conservó la parentización IEEE-754 exacta en C++ (`0` diferencias de iteraciones).

---

## Fase 2 (Bloque 2) — Paralelización OpenMP en CPU, Control de Concurrencia y Relevo Casa $\leftrightarrow$ Lab

### 2.1 Incidencias de entorno, hardware y validez experimental
1. **Separación estricta entre estimaciones `beta` de PC-Casa y mediciones oficiales de PC-Lab:**
   - **Qué ocurrió:** Las primeras pruebas, CSV y gráficas del Bloque 2 se generaron en **PC-Casa** (`AMD Ryzen 5 3600`, `7,72 GiB` RAM), donde además no cabía `View+Rad xlarge` en memoria (`OOM`).
   - **Solución:** Para no perder ni contaminar el análisis comparativo entre arquitecturas, se archivaron todos los artefactos de Casa bajo [`benchmarks/results/beta_pc_casa/`](../../benchmarks/results/beta_pc_casa/) con sufijo `_beta_casa` y se renombró el informe preliminar a [`B2_openmp_cpu_beta_pc_casa.md`](B2_openmp_cpu_beta_pc_casa.md). En **PC-Lab** (`15,54 GiB` RAM) se certificó por primera vez la ejecución completa **`View + Rad + Thermal xlarge`** (`9,23 GiB` de RSS pico, **`19/19 [OK]`** tanto `isotropic` como `anisotropic`) y se redactó el nuevo [`B2_openmp_cpu.md`](B2_openmp_cpu.md) oficial.
2. **Contaminación cruzada de máquinas al calcular $G_{\text{lang}} = T_{\text{Py}} / T_{\text{C++}(1)}$:**
   - **Qué ocurrió:** `measure_openmp_b2.py` reutilizaba por defecto `b1_view_profile_python.json` y `b1_thermal_profile_python.json` (medidos en `Ryzen 5 3600`), lo que al ejecutar en `i5-14400F` habría mezclado numerador y denominador de CPUs distintas violando el protocolo del Tema 4.
   - **Solución:** Se exigió comprobación `profile['cpu_model'] == cpu_model`; al diferir en `View` y `Thermal`, el script mide automáticamente `T_Python` local en la misma CPU `i5-14400F` (`1` warm-up + `3` repeticiones).
3. **Cierres o cortes en benchmarks largos de escala `xlarge` (`Rad` 1T..16T):**
   - **Qué ocurrió:** Al incluir la escala gigante `xlarge` (`11.328` celdas $\times$ `21.242` parches) con `1` warm-up + `5` repeticiones, una interrupción del chat/sesión cortó la ejecución tras completar Exp 1, Exp 2 y `View xlarge` (`Rad aniso xlarge 1T` requiere más de 1 minuto por repetición).
   - **Solución:** Se añadió guardado incremental (*checkpointing*) por bloque `(modelo, cielo, tamaño)` en [`benchmarks/measure_openmp_b2.py`](../../benchmarks/measure_openmp_b2.py) junto a la reconstrucción automática de Exp 1 y Exp 2 desde sus CSV, permitiendo reanudar `--only-scaling` sin perder los resultados previos ni repetir experimentos terminados.

### 2.2 Errores técnicos o de diseño de la IA cazados en el Bloque 2
4. **Corrección inicial de la heurística `omp_max / 2` y detección bajo enmascaramiento `8×2` de Hyper-V en WSL2:**
   - **El fallo de la IA:** En PC-Casa la IA estimó inicialmente los núcleos físicos con `omp_max / 2`, sin tener en cuenta que en CPUs Intel híbridas **solo los P-cores tienen Hyper-Threading (`2` hilos/núcleo), mientras que los E-cores carecen de HT (`1` hilo/núcleo)** (así, en el `i5-14400F` de PC-Lab con `6P + 4E` hay **`10` núcleos físicos y `16` hilos lógicos**, no `8`).
   - **Hallazgo adicional bajo WSL2:** Al verificar con `lscpu`, `sysfs` y `CPUID 0x1A` en PC-Lab, comprobamos que el hipervisor Hyper-V de WSL2 enmascara la hoja híbrida `0x1A` y virtualiza los `16` hilos como `8 cores × 2 threads`.
   - **Corrección:** Se implementó `detect_physical_cores()` en [`cpp/src/common/omp_utils.h`](../../cpp/src/common/omp_utils.h) y las funciones ABI `hipatia_omp_max_threads()` / `hipatia_detect_physical_cores()` en [`cpp/include/hipatia_flat_types.h`](../../cpp/include/hipatia_flat_types.h): en CPUs simétricas o Linux nativo lee los pares únicos `(physical_package_id, core_id)` de `sysfs`, y bajo WSL2 + Intel híbrido deduce `6 + (logical - 12)` en familia `i5-` (**`10` núcleos físicos exactos** en el `i5-14400F`) y `8 + (logical - 16)` en `i7`/`i9`. En `Thermal large`, esto permite que el modo `AUTO` use los `10` núcleos físicos reales (`0,50 s`) en lugar de quedar capado a `8` hilos (`0,60 s`).
5. **Brecha de control en `check_control.sh` para OpenMP B2 y falsos positivos de `TSAN`/`Helgrind` en `libgomp`:**
   - **El fallo:** El usuario detectó que [`check_control.sh`](../../check_control.sh) no auditaba nada de la paralelización OpenMP del Bloque 2 (podría desactivarse OpenMP, aparecer una *data race* o degradarse `Thermal base` y el script seguiría dando `6/6 OK`). Al evaluar herramientas automáticas en este equipo con GCC 14 (`libgomp`), verificamos empíricamente que tanto `-fsanitize=thread` (`TSAN`) como `valgrind --tool=helgrind` emiten falsos positivos internos sobre las barreras *futex* de `libgomp` (además de conflicto de mapeo ASLR en WSL2).
   - **Corrección:** Se amplió [`check_control.sh`](../../check_control.sh) a **7 controles**, incorporando el **Control 5/7 (`B2.1..B2.5`)**: verificación binaria (`ldd`/`nm -D` confirmando `libgomp`, `GOMP_parallel` y `omp_get_max_threads`), auditoría estática (`schedule(static/dynamic/guided)` en `View`, `openblas_set_num_threads(1)` en `Rad`, `spatial_threshold` y prohibición de `#pragma omp` sobre el bucle `step` en `Thermal`), **invarianza `1T vs NT` + repetibilidad exacta bit-a-bit `NT_A == NT_B`** contra carreras de datos (`0.0` exacto en los 3 modelos), control de umbral en `Thermal` (`base` sin degradación y `large` $\ge 1,3\times$) y *speedup* paralelo mínimo sin sobresuscripción (`View >= 2,0×`, `Rad >= 1,8×`, `Thermal >= 1,3×`).
6. **Contención de barreras en `Thermal` al saturar E-cores + SMT y errores iniciales de API en desarrollo B2:**
   - **Qué ocurrió:** Al calibrar `Thermal` hasta `16` hilos en `i5-14400F`, usar todos los hilos lógicos (`16T`) en `large` y `xlarge` degradó el tiempo frente a `10T` físicos (`0,78–0,79 s` vs `0,50–0,51 s` en `large`; `1,62–2,88 s` vs `1,14–1,20 s` en `xlarge`) porque las `~29.190` barreras anuales quedan frenadas por los hilos SMT compartidos y los E-cores más lentos. Además, durante el desarrollo inicial en Casa se cazaron y corrigieron errores de compilación/API (`cosine_zenith_patches` $\rightarrow$ `cos_zenith` en `test_view_sanitize.cpp`, llamada a `prepare_cells` sin `create_patches` previo, `len(candidates[i])` leyendo aridad en lugar de `len(candidates[i].cells)`, y `save_rad_outputs=False` $\rightarrow$ `save_global_irradiance=False` en `measure_openmp_b2.py`).
7. **Corrección humana de la topología real del clúster de evaluación (4 PCs idénticos con WSL2 e `Intel Core i5-14400F` `10C/16T`, descartando la asunción errónea de clúster Linux nativo `14C/20T`):**
   - **El fallo de la IA:** Al redactar inicialmente [`B2_openmp_cpu.md`](B2_openmp_cpu.md), chocaron la referencia inicial de [`AGENTS.md`](../../AGENTS.md) (`6P+8E = 20` hilos lógicos) y el hardware real donde se ejecutaron las pruebas (`/proc/cpuinfo` del PC de laboratorio). En lugar de consultar al usuario, la IA asumió por su cuenta que el equipo medido era un puesto aislado con WSL2 (`10C/16T`) y que el clúster de 4 nodos correría Linux nativo con CPUs de `14C/20T` (`6P+8E`).
   - **Verificación real y corrección:** El usuario detectó esta suposición al revisar [`B2_openmp_cpu.md`](B2_openmp_cpu.md) y confirmó que **los 4 nodos interconectados del clúster son ordenadores idénticos con WSL2 al equipo donde se ejecutaron las pruebas**. Revisando las capturas automáticas de `/proc/cpuinfo` registradas en [`b1_rad_profile_python.json`](../../benchmarks/results/b1_rad_profile_python.json), [`b1_rad_cpp_seq.json`](../../benchmarks/results/b1_rad_cpp_seq.json) y [`b2_openmp_cpu_results.json`](../../benchmarks/results/b2_openmp_cpu_results.json), se verificó con certeza que el procesador real grabado en silicio es **`Intel(R) Core(TM) i5-14400F`** (`6` P-cores HT + `4` E-cores = `10` núcleos físicos / `16` hilos lógicos por nodo; **`40` físicos / `64` lógicos + `4× RTX 3050`** en el clúster completo, frente al `i5-14600K` `6P+8E` que el usuario suponía inicialmente). Se actualizaron [`B0_arquitectura_y_entorno.md`](B0_arquitectura_y_entorno.md), [`B1_portabilidad_cpp.md`](B1_portabilidad_cpp.md), [`B1_resumen_divulgativo.md`](B1_resumen_divulgativo.md), [`B2_openmp_cpu.md`](B2_openmp_cpu.md), [`B2_openmp_cpu_beta_pc_casa.md`](B2_openmp_cpu_beta_pc_casa.md), [`B3_mpi_openmp.md`](B3_mpi_openmp.md), [`B5_metodologia_experimentacion_e_ia.md`](B5_metodologia_experimentacion_e_ia.md), [`AGENTS.md`](../../AGENTS.md), [`CLAUDE.md`](../../CLAUDE.md) y las *skills*/*prompts* correspondientes —hallazgo clave también para configurar la afinidad de OpenMPI/`hwloc` bajo Hyper-V en el Bloque 3.

---

## Fase 3 (Bloque 3) — Orquestación Híbrida MPI + OpenMP

### 3.1 Incidencias de entorno, afinidad y concurrencia híbrida
1. **Encierro de núcleos por defecto en OpenMPI 5 (`--bind-to core`) combinado con la caché `dlopen` de `libgomp`:**
   - **Qué ocurrió:** Bajo `mpirun -np 2` en Open MPI `5.0.7`, cada proceso MPI recibía una máscara de afinidad de **1 solo núcleo físico** (`[0, 1]` y `[2, 3]` en `Ryzen 5 3600`). Al cargar `libhipatia_cpp.so`, el constructor ELF de `libgomp` fijaba `omp_get_max_threads() = 2` permanentemente aunque se pidiesen más hilos. Además, `--map-by slot:PE=6 --bind-to core` abortaba con código `213` (`Out of resource`).
   - **Solución:** Se implementó `_configure_mpi_process_affinity()` en [`practice/student/geometry_model.py`](../../practice/student/geometry_model.py) invocada **antes** de `_preload_lib()` (`RTLD_GLOBAL`), ampliando la afinidad a subconjuntos disjuntos de núcleos físicos antes de que `libgomp` congele el presupuesto OpenMP, y se protegió la compilación CMake concurrente con `fcntl.flock` en `cpp/build/.hipatia_build.lock` (movido desde `cpp/.hipatia_build.lock` para mantener limpio Git).

### 3.2 Errores técnicos de la IA cazados y corregidos en Bloque 3
2. **Bloqueo (deadlock) de 58 minutos por asimetría en `defer_unpack` y cierre `atexit` (`task-117`):**
   - **El fallo de la IA:** En `execution.py`, la estrategia `pipelined` pasaba `defer_unpack=is_root_receiver or gather_to_all`, provocando que el `Rango 1` recibiese `None` en lugar de `(None, None)` y lanzase `TypeError: cannot unpack non-iterable NoneType object`. Al morir por la excepción, su manejador `atexit` invocaba `MPI_Finalize()` mientras el `Rango 0` esperaba eternamente en un `MPI_Allreduce` dentro de `Rad`.
   - **Corrección:** Se pasó `defer_unpack=True` en **todos** los rangos en `pipelined`, se añadió `hipatia_mpi_abort(int)` en C++ junto a la guarda `_MPI_ABORTED` en `_atexit_mpi_finalize()` y captura `try/except BaseException` en [`practice/student/execution.py`](../../practice/student/execution.py) que ejecuta `MPI_Abort(MPI_COMM_WORLD, 1)` ante cualquier fallo, además de acotar todas las ejecuciones `mpirun` con `timeout`.
3. **Acceso a memoria liberada (*use-after-free*, `SIGSEGV`) en `hipatia_rad_run_mpi` (`task-148`):**
   - **El fallo de la IA:** Tras localizar la señal `11` (`exit 139`) con `addr2line`, se detectó que la etapa 3 (`reflected_irradiance`) llamaba a `cache.release_view_factors()` para liberar RAM antes de que el epílogo (`process_epi_local`) leyese las columnas `N` y `N+1` de `vf_full_ptr`. (Durante la corrección, un `edit_file` intermedio también afectó accidentalmente al bloque `else` de `hipatia_rad_run`, detectado de inmediato con `grep` y revertido).
   - **Corrección:** Se copiaron `f_sink_local` y `f_sky_local` antes de liberar `cache.view_factors` y se puso `vf_full_ptr = nullptr`. Re-verificado en `task-165` con **`19/19 [OK]`** en `pipelined` (`-np 2`, `-np 3`) y `dag_split` (`-np 3`), y **paridad bit-a-bit `0,0`** entre `1` proceso y `3` rangos MPI.
   - *(Además, en revisión previa a pruebas se corrigieron: auto-inclusión de `cpp/src/mpi/hipatia_mpi.h`, falta de `<cstring>` en `hipatia_rad.cpp`, caché única de `g_dag_vr_comm` en `hipatia_mpi_prepare_strategy()` para que `thermal_owner` no se bloquee al inicio en `dag_split`, y validación de `need_out_ptrs` en rangos intermedios cuando `gather_to_all != 0`).*

---

## Regla Operativa de Mantenimiento (Bloques 2 $\rightarrow$ 5)

A partir de este hito queda fijado en [`step-by-step-documenter`](../../.agents/skills/step-by-step-documenter/SKILL.md) y en [`06_documentador_paso_a_paso.md`](../../.agents/prompts/06_documentador_paso_a_paso.md) que **este documento se actualiza obligatoriamente** ante cada nuevo hito, cambio de arquitectura o incidencia humana/de IA en los **Bloques 3 (MPI + OpenMP), 4 (GPU RTX 3050) y 5 (Estudio Final y Defensa)**.
