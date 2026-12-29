# B0 — Arquitectura del Sistema, Entorno Multi-PC y Línea Base Python

> [!NOTE]
> Capítulo vivo actualizado en **Fase 0 (Bootstrap)** siguiendo la skill `step-by-step-documenter`. Documenta el entorno verificado del equipo de laboratorio/desarrollo, el contrato oficial de Hipatia, la arquitectura multiagente y las incidencias detectadas durante la auditoría inicial.

---

## 1. Arquitectura Física de Hipatia y Grafo de Ejecución (DAG)

Hipatia es un simulador físico urbano anual ($T = 8.760\text{ h}$) compuesto por tres modelos acoplados parcialmente, cuya región cronometrada por el evaluador es `execute_models(inputs)` en `practice/student/execution.py`:

```text
Capturas -> practice/infrastructure/input_loader.py
                       |
                       v
             practice/student/execution.py :: execute_models(inputs)
               /                                      \
    [Rama 1: Secuencial interna]            [Rama 2: Independiente]
    run_geometry_model (Hipatia View)       run_thermal_model (Hipatia Thermal)
               |                                       |
               v                                       |
    run_radiation_model (Hipatia Rad)                  |
               \                                      /
                +------------------>+<---------------+
                                    |
                                    v
             practice/infrastructure/validation.py (19/19 Checks)
```

### Modelos y Puntos Críticos Computacionales
1. **Hipatia View (`modules/hipatia_view/`):** Visibilidad geométrica urbana.
   - `obstacles_precalculation` ($O(N^2)$): 7 filtros geométricos de descarte rápido sobre pares de celdas.
   - `ray_tracing` ($O(N \cdot P)$): intersección celda-parche con fuerte desequilibrio de carga (`shared_wall_cells` se saltan de inmediato y las ventanas angulares varían por celda).
   - `weights_sky_patches` y `view_factors`: matrices $N \times P$ y $N \times (N+2)$.
2. **Hipatia Rad (`modules/hipatia_rad/`):** Radiación solar de onda corta (depende del `District` enriquecido por *View*).
   - `beam_irradiance`: radiación directa horaria.
   - `diffuse_irradiance`: modos `isotropic` y `anisotropic` (modelo de Perez $P \times 8.760$ + producto matricial $(N \times P) \times (P \times 8.760)$).
   - `reflected_irradiance`: sistema lineal de radiosidad $(I - \text{diag}(\rho)\cdot \text{VF})\cdot J = B$. La matriz $N \times N$ no depende del tiempo $t$, permitiendo pre-factorizar (LU) una sola vez $O(N^3)$ y resolver $T$ columnas $O(N^2 \cdot T)$.
3. **Hipatia Thermal (`modules/hipatia_thermal/`):** Balance térmico horario anual (rama independiente).
   - Bucle temporal **estrictamente secuencial** de $8.761$ pasos (`0..8760`) con bucle `while` interno de punto fijo ($1\text{–}3$ iteraciones/hora) sobre $N_{\text{th}}$ celdas térmicas.
   - Dependencia *loop-carried* de las 100 horas previas (`surface_balance`) acoplada al sistema denso `long_wave_radiation` ($N_{\text{th}} \times N_{\text{th}}$). Solo paralelizable en el eje espacial $N_{\text{th}}$.

---

## 2. Contrato con el Corrector, Escalado y Tolerancias (19/19 Checks)

### 2.1 Frontera Legal del Repositorio
- **Zona Permitida (Modificable):** `practice/student/` (`__init__.py`, `execution.py`, `geometry_model.py`, `radiation_model.py`, `thermal_model.py`), además de nuevas carpetas propias: `cpp/`, `benchmarks/`, `docs/`, `.agents/`.
- **Zona Prohibida (Intocable):** `modules/`, `practice/infrastructure/`, `practice/run_practice.py`, `data/`. Prohibido leer `data/references/` o `expected/` desde código del alumno.
- **Prioridad y Flexibilidad Algorítmica:** El criterio supremo es superar los **19/19 checks** dentro de tolerancias sin tamaños literales (`1416`, `2282`, `61`, `8760`, etc.). Se permite rediseñar algoritmos/estructuras en C++/HPC respecto al Python original siempre que cualquier cambio drástico quede explícitamente justificado y documentado en `docs/memoria/`.

### 2.2 Escalas Oficiales (`--problem-size`) y Tolerancias
| Nivel | Celdas urbanas ($N$) | Parches cielo ($P$) | Pares $N \times P$ | Celdas térmicas ($N_{\text{th}}$) | Pasos ($T$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` *(defecto)* | 1.416 ($1\times$) | 2.282 (`high`) | $3{,}23 \times 10^6$ | 61 ($1\times$) | 8.760 |
| `medium` | 2.832 ($2\times$) | 4.652 (`super-high`) | $1{,}32 \times 10^7$ | 305 ($5\times$) | 8.760 |
| `large` | 5.664 ($4\times$) | 9.362 (`ultra`) | $5{,}30 \times 10^7$ | 1.220 ($20\times$) | 8.760 |
| `xlarge` | 11.328 ($8\times$) | 21.242 (`extreme`) | $2{,}41 \times 10^8$ | 3.050 ($50\times$) | 8.760 |

- **View (3 checks) + Rad (6 checks):** `atol = 1e-4 W/m²`, `rtol = 1e-6` (`+0.05 W/m²` en CSV de 1 decimal; balance anual `atol = 0.05 MWh`, `rtol = 1e-6`).
- **Thermal (10 checks):** `atol = 1e-8`, `rtol = 1e-9`, convergencia booleana exacta, contadores enteros en `[1, 100]` con diferencia máxima de $\pm 1$ iteración. Obligatorio `double` (FP64).

---

## 3. Inventario de Hardware y Cadena de Herramientas Verificada

### 3.1 Nodo del Laboratorio / PC-Lab (WSL2 — 4 Nodos Idénticos en Red)
| Componente | Especificación Verificada | Observaciones |
| :--- | :--- | :--- |
| **Sistema Operativo** | Linux `6.18.58.1-microsoft-standard-WSL2` (`x86_64`) | Entorno Debian/Ubuntu sobre WSL2 |
| **CPU** | Intel(R) Core(TM) i5-14400F | **6 P-cores con HT (`12` hilos) + 4 E-cores sin HT (`4` hilos) = `10` núcleos físicos / `16` hilos lógicos** (`0-15`, virtualizados como `8×2` por Hyper-V en WSL2) |
| **RAM** | `15,54 GiB` (`16.293.760 kB` en `/proc/meminfo`) | Supera el umbral `14 GiB` permitiendo validación completa `View+Rad+Thermal xlarge` (`19/19 [OK]`) |
| **GPU** | NVIDIA GeForce RTX 3050 (8.192 MiB VRAM) | Driver host/WSL `610.88` (recorte 1:64 en FP64) |
| **Python** | `Python 3.13.5` (`python3-venv`, `python3-dev`) | Entorno aislado en `.venv/` |
| **Compilador C/C++** | `g++ (Debian 14.2.0-19) 14.2.0` + `make 4.4.1` + `cmake 3.31.6` | Soporte OpenMP nativo y `-fsanitize=address,undefined` |
| **MPI / Álgebra / Debug** | `mpirun (Open MPI) 5.0.7`, `libopenblas-dev 0.3.29`, `liblapacke-dev 3.12.1`, `valgrind 3.24.0` | Cadena completa instalada |
| **VCS / CLI** | `git` + `gh 2.46.0` | Protección Multi-PC en `.gitignore` |

### 3.1b Equipo Secundario Multi-PC (PC-Casa — `DESKTOP-ER0FP09`, WSL2)
| Componente | Especificación Verificada | Observaciones |
| :--- | :--- | :--- |
| **CPU** | `AMD Ryzen 5 3600 6-Core Processor` | 12 hilos lógicos expuestos en WSL2 (`0-11`) |
| **GPU** | `NVIDIA GeForce RTX 2060` | Entorno de desarrollo/validación B1 en PC-Casa |
| **Python** | `Python 3.13.5` | Entorno aislado en `.venv/` |
| **Compilador C/C++** | `g++ (Debian 14.2.0-19) 14.2.0` + `cmake version 3.31.6` | Compilación local `Release` y `Sanitize` verificada |

### 3.2 Clúster Objetivo de Evaluación (4 Nodos WSL2 Interconectados)
- **Arquitectura:** 4 ordenadores idénticos ejecutando **WSL2 (Debian/Ubuntu sobre Windows)** conectados en red local entre sí.
- **Por nodo:** CPU híbrida **`Intel(R) Core(TM) i5-14400F`** (**6 P-cores con Hyper-Threading = 12 hilos + 4 E-cores sin Hyper-Threading = 4 hilos $\rightarrow$ 10 núcleos físicos / 16 hilos lógicos**, virtualizados como `8×2` por Hyper-V en WSL2) + **`15,54 GiB` RAM** + **1× NVIDIA GeForce RTX 3050 (8 GB VRAM, ~9 TFLOPS FP32, 1:64 en FP64)**.
- **Total clúster:** **40 núcleos físicos / 64 hilos lógicos + 4 GPUs NVIDIA RTX 3050**.

---

## 4. Arquitectura Multiagente y Estructura del Repositorio

Se ha desplegado la arquitectura de **7 agentes especializados + Orquestador (0)** con sus 8 *system prompts* en `.agents/prompts/` y sus **8 skills** en `.agents/skills/` (enlazadas en `.gemini/skills -> ../.agents/skills`):
- `hipatia-contract-guard`, `python-profiler-oracle`, `cpp-flat-porting`, `numeric-validator-19`, `hpc-parallelizer`, `benchmark-methodology`, `step-by-step-documenter`, `git-sync-gatekeeper`.
- **Política activa de modelos LLM (`AGENTS.md` / `CLAUDE.md`):** Prioridad exclusiva sobre la familia Google Gemini de última generación en T3 Code (`Orchestrator (Carbon / Neon / Argon)` y `Gemini 4 Carbon / Hydrogen / Neon`), excluyendo modelos de Claude por limitación de cuota de tokens y prohibiendo los alias heredados `pro`, `flash` y `flash_lite`.
- **Panel independiente de autoevaluación (`check_control.sh`):** Script único en la raíz del proyecto (`./check_control.sh`, `--quick`, `--full`) que audita en **8 controles automáticos** el contrato del profesor (historial Git desde el commit inicial), ausencia de literales/referencias prohibidas, compilación estricta `Release`/`Sanitize`, ausencia de fugas de memoria (`ASAN/UBSAN/LSAN`), paralelización OpenMP del Bloque 2 (enlace `libgomp`, políticas `static`/`dynamic`/`guided`, bloqueo `OpenBLAS 1T`, guarda espacial `Thermal`, invarianza `1T vs NT` + repetibilidad `NT_A == NT_B` anti-*data-race*, cruce espacial y *speedup* mínimo), orquestación híbrida MPI + OpenMP del Bloque 3 (`libmpi`, 5 símbolos ABI, `RTLD_GLOBAL`/`flock`/afinidad, `MPI_Abort`, `pipelined` `-np 2`, `dag_split` `-np 3`, sin sobresuscripción y paridad `1P vs 3MPI`), validación oficial `19/19 [OK]` sin `NaN`/`Inf` (hasta `xlarge` en equipos con $\ge 14\text{ GiB}$ RAM) e higiene del repositorio (`< 50 MB`).
- **Bitácora general de incidencias Humano–IA ([`Bitacora_incidencias_ia_defensa.md`](Bitacora_incidencias_ia_defensa.md)):** Documento vivo actualizado en cada hito/cambio para trazabilidad técnica y defensa oral.

---

## 5. Incidencias Detectadas y Resueltas en la Auditoría Inicial

Durante la verificación inicial del directorio `/home/PPD/hipatia-ppd` previa a la ejecución de la línea base se detectaron tres anomalías de empaquetado que quedaron resueltas en Fase 0:

1. **Descarga partida de Google Drive incompleta y mezcla de pares ZIP (`-001.zip` vs `-002.zip`):**
   - Inicialmente solo constaba `Reto-20261202T105031Z-1-002.zip` (faltando `26` ficheros `.py`) y posteriormente quedó una mezcla con un nuevo par `Reto-20261202T123249Z-1-001.zip` + `-002.zip` (quedando `15` `.py` ausentes al no haber fusionado ambos archivos del mismo lote).
   - **Resolución:** Se verificó la integridad CRC (`testzip() -> None`) de ambos archivos del lote `123249Z` (`300` entradas combinadas, `0` ficheros `.py` faltantes respecto a `__pycache__`) y se extrajo de forma íntegra sobre directorio limpio temporal.
2. **Anidamiento en subcarpeta `Reto/`:**
   - Se aplanó el contenido oficial completo (`LICENSE`, `README.md`, `requirements.txt`, `central_data_model/`, `data/`, `exports_and_plots/`, `helpers/`, `modules/`, `practice/`) directamente en la raíz `/home/PPD/hipatia-ppd/`, eliminando la carpeta parcial `Reto/`.
3. **Flujos alternativos de datos NTFS (`*:Zone.Identifier`):**
   - Al descomprimir desde Windows aparecieron ficheros `:Zone.Identifier`. Se eliminó `AGENTS.md:Zone.Identifier` y se blindó `.gitignore` con `*:Zone.Identifier` (además de excluir `data/`, `.venv/`, `practice/outputs/`, `cpp/build/` y `.oracle_snapshots/`).

---

## 6. Verificación de Entorno (`.venv`) y Línea Base Python (`T_Python`)

- **Ejecución de `bash setup_pc.sh`:** Completada sin errores (`exit code 0`).
- **Comprobación de dependencias en `.venv` (Python 3.13.5):** Verificadas `numpy 2.5.5`, `pandas 2.3.1`, `scipy 1.18.1`, `matplotlib 3.10.3`, `Shapely 2.1.1`, `pyproj 3.7.1`, `trimesh 5.2.2`, `pyinstrument 5.1.4`, `line_profiler 5.1.0` y `pytest 9.2.0`.
- **Enlace de skills:** `.gemini/skills -> ../.agents/skills` verificado.
- **Certificación Oficial (`python -m practice.run_practice --problem-size base`):** **19/19 comprobaciones `[OK]`** (`RESULTADO GLOBAL: CORRECTO`, `0` `NaN`/`Inf` en `practice/outputs/report.json`) tanto en `--sky-model isotropic` como en `--sky-model anisotropic`.
- **Evidencia de tiempos:** Instrumentación no intrusiva guardada en [`benchmarks/results/b0_baseline_python.json`](file:///home/PPD/hipatia-ppd/benchmarks/results/b0_baseline_python.json) mediante [`benchmarks/measure_baseline_b0.py`](file:///home/PPD/hipatia-ppd/benchmarks/measure_baseline_b0.py).

| Caso (`--problem-size` / `--sky-model`) | Estado Validación (`19/19`) | `T_load` (s) | `T_View` (s) | `T_Rad` (s) | `T_Thermal` (s) | `T_Total` (`execute_models`, s) | `T_validate` (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` / `isotropic` | **19/19 OK** | `0,4586` | `1,3566` (`32,7 %`) | `1,4584` (`35,1 %`) | `1,3372` (`32,2 %`) | **`4,1521`** | `4,2957` |
| `base` / `anisotropic` | **19/19 OK** | `0,4003` | `1,3350` (`23,7 %`) | `2,9541` (`52,5 %`) | `1,3416` (`23,8 %`) | **`5,6307`** | `4,5402` |
| `medium` / `isotropic` | *Por medir (Bloque 1/5)* | — | — | — | — | — | — |
| `medium` / `anisotropic` | *Por medir (Bloque 1/5)* | — | — | — | — | — | — |

### Análisis Inicial del Cuello de Botella Secuencial en Python
- **Equilibrio en `isotropic` (`4,1521 s`):** En escala `base`, los tres submodelos consumen tiempos casi idénticos (~`1,34–1,46 s`, ~`1/3` cada uno). La Rama 1 (`View + Rad = 2,8150 s`, `67,8 %`) ya duplica la duración de la Rama 2 (`Thermal = 1,3372 s`, `32,2 %`).
- **Impacto del cielo anisótropo de Perez en `Rad` (`5,6307 s`):** Al activar `--sky-model anisotropic`, `T_View` (`1,3350 s`) y `T_Thermal` (`1,3416 s`) permanecen invariantes, mientras `T_Rad` se duplica (`1,4584 s` $\rightarrow$ `2,9541 s`), pasando a acaparar el **`52,5 %`** de todo `execute_models` (`Rama 1 = 4,2891 s`, `76,2 %` del total). Esto confirma la prioridad del diseño *bottom-up* para el Bloque 1: portar primero `View` (desbloquea a `Rad`), atacar a continuación `Rad` (cálculo de Perez + LU única fuera del bucle horario en `reflected_irradiance`) y finalizar con `Thermal` en `double` (FP64 estricto).
