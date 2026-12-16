# Blueprint Maestro: Entorno y Arquitectura Multiagente — Reto Hipatia (PPD 2026/2027)

> [!IMPORTANT]
> Este documento está diseñado como **fuente de verdad única (Bootstrap Context)** para iniciar el proyecto desde cero en **T3 Code** y trabajar de forma sincronizada entre **2 PCs mediante GitHub** (más el clúster del laboratorio). Puedes adjuntarlo directamente en el primer mensaje de T3 Code o guardarlo en la raíz del repositorio como `AGENTS.md`.

---

## 1. Contexto Técnico del Reto y Reglas Inquebrantables

### 1.1 ¿Qué es Hipatia y cuál es el objetivo?
**Hipatia** es un simulador físico urbano de referencia en Python/NumPy compuesto por tres modelos matemáticos que simulan un año completo ($T = 8.760\text{ h}$):
1. **Hipatia View (`modules/hipatia_view/`):** Visibilidad geométrica urbana.
   - `obstacles_precalculation` `O(N^2)`: 7 filtros geométricos de descarte rápido sobre pares de celdas.
   - `ray_tracing` `O(N·P)`: intersección celda-parche con fuerte desequilibrio de carga (`shared_wall_cells` se saltan de inmediato y la ventana angular varía).
   - `weights_sky_patches` y `view_factors`: matrices `N × P` y `N × (N+2)`.
2. **Hipatia Rad (`modules/hipatia_rad/`):** Radiación solar de onda corta (depende de la salida de *View*).
   - `beam_irradiance`: radiación directa horaria con/sin obstáculos.
   - `diffuse_irradiance`: modos `--sky-model isotropic` y `anisotropic` (modelo de Perez `P × 8.760` + producto matricial `(N × P) × (P × 8.760)`).
   - `reflected_irradiance`: sistema lineal de radiosidad `(I - diag(ρ)·VF)·J = B`. **Optimización obligatoria:** la matriz `N × N` NO depende del tiempo `t`; en C/C++ debe factorizarse (LU) o invertirse **una sola vez `O(N^3)`** y aplicarse a las 8.760 columnas horarias `O(N^2 · T)`.
3. **Hipatia Thermal (`modules/hipatia_thermal/`):** Balance térmico horario anual (**rama independiente** de *View+Rad*).
   - Bucle temporal **estrictamente secuencial** de `8.761` pasos (`0..8760`) con bucle `while` interno de punto fijo (1–3 iteraciones/hora) sobre `N_th` celdas térmicas.
   - Núcleos acoplados: `surface_balance` (convolución histórica de las 100 horas previas) y `long_wave_radiation` (sistema lineal denso `N_th × N_th`).
   - **Prohibido paralelizar el eje temporal** (dependencia *loop-carried* de `step-1..step-100`). Solo se paraleliza el eje espacial `N_th` cuando el tamaño supera la sobrecarga de las ~15.000 barreras anuales.

### 1.2 Grafo de Ejecución (DAG) y Región Cronometrada
La región cronometrada por el evaluador es únicamente `execute_models(inputs)` en `practice/student/execution.py`:
- **Rama 1 (Secuencial interna):** `run_geometry_model` $\rightarrow$ `run_radiation_model`.
- **Rama 2 (Independiente):** `run_thermal_model` (puede solaparse concurrentemente con toda la Rama 1 mediante MPI + OpenMP).

### 1.3 Frontera Legal del Repositorio (Contrato con el Corrector)
- **ZONA PERMITIDA (Modificable):**
  - `practice/student/` (`execution.py`, `geometry_model.py`, `radiation_model.py`, `thermal_model.py`).
  - Carpetas nuevas añadidas para nuestra solución nativa y de automatización: `cpp/` (código C/C++, headers planos, `CMakeLists.txt` / `Makefile`), `benchmarks/` (scripts de medición y gráficas), `.agents/` (skills, prompts y bitácora de IA).
- **ZONA PROHIBIDA (Intocable bajo suspenso directo):**
  - `practice/infrastructure/`, `practice/run_practice.py`, `modules/`, `data/`.
  - **Prohibido** leer ficheros de `data/references/` o `expected/` desde el código del alumno para calcular o trucar salidas.

### 1.4 Escalado Dinámico (`--problem-size`) y Tolerancias del Oráculo (19/19 Checks)

| Nivel (`--problem-size`) | Celdas urbanas (`N`) | Parches cielo (`P`) | Pares `N × P` (View) | Celdas térmicas (`N_th`) | Pasos (`T`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` *(defecto)* | 1.416 (1×) | 2.282 (`high`) | $3,23 \times 10^6$ | 61 (1×) | 8.760 |
| `medium` | 2.832 (2×) | 4.652 (`super-high`) | $1,32 \times 10^7$ | 305 (5×) | 8.760 |
| `large` | 5.664 (4×) | 9.362 (`ultra`) | $5,30 \times 10^7$ | 1.220 (20×) | 8.760 |
| `xlarge` | 11.328 (8×) | 21.242 (`extreme`) | $2,41 \times 10^8$ | 3.050 (50×) | 8.760 |

- **Prioridad en los `19/19 checks` + Flexibilidad con Justificación Técnica:** El criterio supremo de validez es superar las **19/19 comprobaciones** del validador dentro de sus tolerancias oficiales. La implementación en C++/HPC **no tiene que ser una copia literal línea a línea del código Python**: cuenta con flexibilidad para rediseñar bucles, álgebra lineal o algoritmos en favor del rendimiento (sin inventar ni alterar el problema físico subyacente), **con una condición obligatoria**: si un cambio propuesto se desvía de forma **drástica** de la estructura del Python original, el agente debe **documentar explícitamente el porqué del cambio, su equivalencia/impacto numérico y la ganancia esperada** en `docs/memoria/`.
- **Cero constantes literales:** Prohibido fijar `1416`, `2282` o `61` en C/C++. Toda reserva e indexación debe ser dinámica en memoria plana contigua 1D (`row-major`: `i * cols + j`) sin recompilar al cambiar `--problem-size`.
- **19/19 comprobaciones obligatorias** (3 View + 6 Rad + 10 Thermal) en `isotropic` y `anisotropic`:
  - **Radiación:** `atol = 1e-4 W/m²`, `rtol = 1e-6` (CSV 1 decimal: `+0.05 W/m²`; balance anual: `atol = 0.05 MWh`, `rtol = 1e-6`). Admite explorar `float` (FP32) en kernels GPU verificando que el balance no degrade.
  - **Térmico:** `atol = 1e-8`, `rtol = 1e-9`, convergencia exacta y contadores de iteraciones enteros en `[1, 100]` con diferencia máxima de $\pm 1$ iteración. **Obligatorio `double` (FP64) estricto** y cuidado extremo con reordenaciones aritméticas.
  - **Cero `NaN` / `Inf`** y **cero fugas de memoria** (`free`/`delete[]` garantizados).

### 1.5 Ponderación de la Rúbrica y Hardware Objetivo del Laboratorio
- **Mínimos eliminatorios:** Nota global $\ge 5,0/10$ + Validación 19/19 en todas las escalas + Memoria de ingeniería obligatoria + alcanzar al menos el **50 % en B1, B2 y B3**:
  - **Bloque 1 (2,50 pts, mín. 1,25):** Portabilidad completa a C/C++ plano 1D dinámico y 19/19 checks.
  - **Bloque 2 (2,50 pts, mín. 1,25):** OpenMP en CPU (`schedule` en View, LU única + Perez en Rad, umbral espacial condicional en Thermal).
  - **Bloque 3 (2,00 pts, mín. 1,00):** Orquestación MPI + OpenMP (solapamiento Rama 1 || Rama 2 y/o reparto entre nodos sin sobresuscripción).
  - **Bloque 4 (1,50 pts, sin mín.):** GPU (`#pragma omp target` / CUDA), separación explícita de tiempo PCIe (`T_COM`) y kernel (`T_PROC`) con `cudaDeviceSynchronize()`.
  - **Bloque 5 (1,50 pts, memoria obligatoria):** Estudio bidimensional **Amdahl × Gustafson** (con *warm-up*, repeticiones, *boxplots*, separando ganancia de lenguaje `T_Py / T_C++(1)` de *Speedup* real `S_N = T_C++(1) / T_C++(N)`) + **Documentación completa de Agentes IA, Prompts, Skills, Tokens (entrada/salida) y errores corregidos**.
- **Hardware del clúster de evaluación (4 nodos WSL2 idénticos interconectados):**
  - Cada nodo (PC con WSL2 Debian/Ubuntu sobre Windows): CPU Intel híbrida **`Intel Core i5-14400F` (6 P-cores con HT / 12 hilos + 4 E-cores sin HT / 4 hilos = 10 núcleos físicos / 16 hilos lógicos**, virtualizados como `8×2` por Hyper-V en WSL2) + `15,54 GiB` RAM + **GPU NVIDIA RTX 3050 8 GB** (muy rápida en FP32 ~9 TFLOPS, recortada **1:64 en FP64**). Total clúster: **40 núcleos físicos / 64 hilos lógicos + 4 GPUs**.

---

## 2. Montaje del Entorno desde Cero (Sincronizado en 2 PCs + GitHub)

> [!WARNING]
> **Cuidado con los límites de GitHub (100 MB por archivo):** La carpeta `data/` de Hipatia contiene ficheros `details.npz` de **666 MB**. `data/` **DEBE estar siempre en `.gitignore`** y copiarse localmente desde Google Drive una sola vez en cada PC.

### 2.1 Requisitos de Sistema en ambos PCs (Linux nativo o WSL2 Debian/Ubuntu)
Ejecutar en ambos PCs para tener exactamente la misma cadena de herramientas:

```bash
sudo apt-get update && sudo apt-get install -y \
  curl ca-certificates git tar xz-utils unzip procps gh \
  build-essential g++ cmake make pkg-config \
  python3 python3-venv python3-dev \
  openmpi-bin libopenmpi-dev \
  libopenblas-dev liblapacke-dev \
  valgrind
```
*(En el PC con GPU NVIDIA en WSL2: no instalar nunca `nvidia-driver` dentro de Linux —WSL hereda el driver de Windows—; instalar solo `nvidia-cuda-toolkit` cuando se aborde el Bloque 4).*

### 2.2 Estructura Recomendada del Repositorio

```text
hipatia-ppd/
├── .agents/
│   ├── prompts/                 # System prompts versionados (para documentar B5)
│   ├── skills/                  # Las 8 skills personalizadas del equipo
│   └── logs/
│       └── ai_engineering_log.md # Bitácora continua: relevo Multi-PC, tokens y bugs IA cazados
├── .gemini/
│   └── skills -> ../.agents/skills # Enlace simbólico para que Antigravity en T3 Code liste las skills con $
├── docs/
│   └── memoria/                 # Documentación viva escrita paso a paso en cada hito
│       ├── B0_arquitectura_y_entorno.md
│       ├── B1_portabilidad_cpp.md
│       ├── B2_openmp_cpu.md
│       ├── B3_mpi_openmp.md
│       ├── B4_gpu_hibrido.md
│       └── B5_metodologia_experimentacion_e_ia.md
├── benchmarks/                  # Scripts de Amdahl/Gustafson, CSVs de tiempos y plots
├── cpp/                         # NUEVO: Código C/C++ nativo y compilación
│   ├── CMakeLists.txt
│   ├── include/                 # Contratos planos 1D (hipatia_flat_types.h)
│   ├── src/                     # view/, rad/, thermal/, common/
│   └── tests/                   # Micro-runners C++ contra snapshots del oráculo
├── practice/
│   ├── infrastructure/          # PROHIBIDO MODIFICAR
│   ├── run_practice.py          # PROHIBIDO MODIFICAR
│   └── student/                 # ÚNICA ZONA PYTHON MODIFICABLE (puentes ctypes + MPI/OMP)
├── modules/                     # PROHIBIDO MODIFICAR (Referencia Python oficial)
├── data/                        # PROHIBIDO MODIFICAR (Ignorado en Git por pesar >600MB/archivo)
├── .gitignore
├── AGENTS.md                    # Fuente de verdad leída automáticamente en T3 Code
└── setup_pc.sh                  # Script idempotente para levantar un PC nuevo en 1 comando
```

### 2.3 `.gitignore` Obligatorio (Protección Multi-PC)

```gitignore
# Entornos Python y cachés
.venv/
__pycache__/
*.py[cod]

# Compilación C/C++ y binarios locales (cada PC compila para su CPU/GPU)
cpp/build/
*.so
*.o
*.a

# Salidas temporales y micro-snapshots del oráculo
practice/outputs/
.oracle_snapshots/
*.prof

# Datos pesados (666 MB por details.npz -> se copian desde Drive en cada PC)
data/
```

### 2.4 Script de Inicialización por PC (`setup_pc.sh`)
Cada vez que clones el repositorio en el PC-Lab o en el PC-Casa:

```bash
#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install pyinstrument line_profiler pytest

mkdir -p cpp/build .oracle_snapshots .agents/logs docs/memoria benchmarks/results .gemini
ln -sfn ../.agents/skills .gemini/skills
echo "Entorno listo. Actívalo con: source .venv/bin/activate"
```

---

## 3. Arquitectura Multiagente Definitiva para T3 Code

### 3.1 Principios de Diseño Acordados
1. **Los `19/19 checks` y las Salidas Python son el Oráculo (con Flexibilidad Justificada):** La prioridad absoluta es cumplir los **19/19 checks** en `base..xlarge` y los micro-snapshots dentro de tolerancias. El código C++ no necesita calcar línea a línea el Python: puede aplicar rediseños algorítmicos para ganar rendimiento siempre que **cualquier cambio drástico quede justificado y documentado en detalle**.
2. **Orquestador + Especialistas con Bucles de Retroalimentación:** Se descarta una cadena lineal `A → B → C`. El Orquestador abre ciclos cortos de corrección con un límite de **3 reintentos** antes de escalar al humano.
3. **Fusión `Desarrollador + Compilador` pero Separación Estricta del `Verificador`:** El Desarrollador compila con `-Wall -Wextra -Werror`, pero el **Verificador Numérico y Auditor** valida de forma independiente con `ASAN`/`UBSAN` y el validador oficial.
4. **Documentación Paso a Paso Obligatoria en Caliente:** Ningún hito puede cerrarse ni subirse a GitHub sin que el **Agente Documentador Técnico** haya actualizado primero el capítulo correspondiente en `docs/memoria/` (especialmente la justificación de cualquier rediseño drástico) y la tabla de tokens/decisiones/bugs en `.agents/logs/ai_engineering_log.md`.
5. **Sincronización Segura Casa $\leftrightarrow$ Lab:** El **Agente Git (`Gatekeeper`)** verifica tests + documentación + ausencia de archivos prohibidos/pesados antes de cada `commit` y `push`.

### 3.2 Diagrama de Arquitectura y Flujos de Retroalimentación

```mermaid
flowchart TD
    Human["Humano (PC-Lab <-> PC-Casa)"] <-->|"Decisiones / Cambios drásticos"| Orch["0. Agente Orquestador (Orchestrator Carbon / Gemini 4 — Última Gen)"]

    Orch -->|"1. Analizar módulo y diseñar headers 1D"| Arch["1. Analista y Arquitecto de Memoria Plana"]
    Arch -->|"Plan bottom-up + optimizaciones + structs .h"| Orch

    Orch -->|"2. Perfilar Python y capturar snapshots"| Base["2. Agente de Línea Base y Perfilado"]
    Base -->|"T_Python + .oracle_snapshots/"| Orch

    Orch -->|"3. Portar / optimizar en C++ y paralelizar"| Dev["3. Desarrollador C++ / HPC (Traduce + Compila -Wall -Werror)"]
    Dev -->|"Código C++/.so + nota si hay cambio drástico"| Verif["4. Verificador Numérico y Auditor (ASAN/UBSAN + Micro-tests + 19/19)"]

    Verif -->|"Fallo en tolerancias, leak o regla violada"| Orch
    Orch -->|"Reintento acotado (máx. 3) con diagnóstico"| Dev

    Verif -->|"100% Verde (19/19 Checks + Memoria + Contrato OK)"| Orch
    Orch -->|"4. Documentar paso, justificar cambios drásticos y tokens"| Doc["6. Documentador Paso a Paso (docs/memoria/ + ai_engineering_log.md)"]
    Doc -->|"Memoria al día"| GitAg["7. Agente Git & Sincronización Multi-PC"]
    GitAg -->|"Commit trazable + git push"| GitHub[("GitHub Privado (PC-Lab <-> PC-Casa)")]

    Orch -->|"5. Baterías de tiempos en Lab y gráficas"| Exp["5. Experimentador HPC (Amdahl / Gustafson / Boxplots)"]
    Exp -->|"CSVs y figuras"| Doc
```

### 3.3 Asignación Recomendada de Modelos LLM en T3 Code (Antigravity — Prioridad Exclusiva Gemini 4 / Orchestrator)
Seleccionar el modelo adecuado según el rol optimiza tus límites de uso y cumple el criterio de justificación del **Bloque 5**:

> [!IMPORTANT]
> **Política Obligatoria de Modelos — Prioridad Exclusiva en Gemini de Última Generación (Sin Claude / Prohibido `Pro` y `Flash` heredados):**
> 1. **Prioridad exclusiva en la familia Gemini de última generación (sin consumo de cuota Claude):** Por limitación de tokens disponibles en Claude (y ausencia de sesión autenticada en `claudeAgent`), **todos los agentes utilizan exclusivamente los modelos Google Gemini de última generación disponibles en Antigravity / T3 Code** (`Orchestrator (Carbon / Neon / Argon)` y familia `Gemini 4`: `Gemini 4 Carbon`, `Gemini 4 Hydrogen`, `Gemini 4 Neon`). Queda descartado invocar `Claude Opus 5.5` / `Claude Sonnet 5.5` salvo indicación expresa del usuario. Si en el futuro se incorporan generaciones Gemini superiores, se seleccionarán automáticamente las más nuevas disponibles vía `orchestrator_capabilities`.
> 2. **Catálogo Gemini moderno activo verificado vía `orchestrator_capabilities` (`providerInstanceId: "antigravity"`):**
>    - Orquestadores: **`Orchestrator (Carbon)`** (`gemini-pro-orchestrator`), **`Orchestrator (Neon)`** (`gemini-pro-orchestrator-neon`), **`Orchestrator (Argon)`** (`gemini-pro-orchestrator-argon`) — sin opción `thought_level`.
>    - Familia Gemini 4: **`Gemini 4 Carbon`** (`gemini-4-carbon`, `thought_level`: `low|medium|high`), **`Gemini 4 Hydrogen`** (`gemini-4-hydrogen`, `thought_level`: `low|medium|high|xhigh`), **`Gemini 4 Neon`** (`gemini-4-neon`, `thought_level`: `low|medium|high|xhigh`).
> 3. **Prohibición estricta de `Pro` / `Flash` heredados:** Prohibido pasar `Model="pro"`, `Model="flash"` o `Model="flash_lite"` en `invoke_subagent`. Para delegar con un modelo/ajuste concreto por rol, consultar `orchestrator_capabilities` una vez por hilo y usar **`delegate_task`** con `target.model` (y `target.options.thought_level` válido para ese modelo); solo usar `invoke_subagent` con `Model="inherit"` cuando el subagente deba heredar exactamente el modelo moderno del padre.

| Rol del Agente | Modelo Recomendado en T3 Code (Solo Gemini Última Generación) | Justificación de Ingeniería (para la Memoria Técnica) |
| :--- | :--- | :--- |
| **0. Orquestador** | **`Orchestrator (Carbon)`** (`gemini-pro-orchestrator`) / **`Gemini 4 Carbon`** (`gemini-4-carbon`, `high`) | Visión global de la arquitectura, bootstrap inicial, evaluación de cambios algorítmicos drásticos y resolución de bloqueos. |
| **1. Analista y Arquitecto** | **`Gemini 4 Hydrogen`** (`gemini-4-hydrogen`, `xhigh`) / **`Gemini 4 Carbon`** (`gemini-4-carbon`, `high`) | Inferencia rigurosa de tipos/formas NumPy, oportunidades de rediseño (ej. LU única en `Rad`, layouts 1D) y ABI plana. |
| **2. Línea Base y Perfilado** | **`Gemini 4 Neon`** (`gemini-4-neon`, `medium`/`high`) *(prohibido `Flash` heredado)* | Scripts de perfilado `cProfile` y extracción determinista de micro-snapshots `.npz`. |
| **3. Desarrollador C++ / HPC** | **`Gemini 4 Carbon`** (`gemini-4-carbon`, `high`) / **`Gemini 4 Hydrogen`** (`gemini-4-hydrogen`, `high`/`xhigh`) *(prohibido `Pro` heredado)* | Portabilidad y optimización en C++, punteros `row-major`, OpenMP, MPI sin sobresuscripción y CUDA/`omp target`. |
| **4. Verificador y Auditor** | **`Gemini 4 Neon`** (`gemini-4-neon`, `high`) / **`Orchestrator (Neon)`** (`gemini-pro-orchestrator-neon`) *(prohibido `Flash` heredado)* | Ejecución objetiva de baterías de tests (`19/19`), sanitizers y auditoría de archivos intocables a bajo coste de tokens. |
| **5. Experimentador HPC** | **`Gemini 4 Neon`** (`gemini-4-neon`, `high`) | Automatización de benchmarks estadísticos, cálculo riguroso de `S_N`, `E_N`, `P` y generación de `boxplots`. |
| **6. Documentador Paso a Paso** | **`Gemini 4 Carbon`** (`gemini-4-carbon`, `high`) / **`Gemini 4 Neon`** (`gemini-4-neon`, `high`) *(prohibido `Pro` heredado)* | Síntesis ingenieril continua en `docs/memoria/`, justificación formal de cambios drásticos y contabilidad IA. |
| **7. Git & Multi-PC Gatekeeper** | **`Gemini 4 Neon`** (`gemini-4-neon`, `low`/`medium`) *(prohibido `Flash` heredado)* | Comprobaciones mecánicas de `git status`/`diff`, control de pesos `<50 MB` y sincronización entre PC-Lab y PC-Casa. |

---

## 4. Especificación de los Agentes y *System Prompts* para T3 Code

Guardar cada prompt en `.agents/prompts/<nn_nombre>.md`.

### Agente 0: Orquestador Principal
- **System Prompt base:**
  ```markdown
  Eres el Orquestador Técnico del Reto Hipatia (PPD 26/27).
  Tus leyes supremas son:
  1. La prioridad nº 1 es superar las 19/19 comprobaciones del validador dentro de sus tolerancias oficiales en todas las escalas (`base..xlarge`). Se permite flexibilidad algorítmica respecto al código Python para ganar rendimiento, PERO cualquier cambio drástico respecto al algoritmo de referencia debe ser justificado técnicamente y documentado explícitamente (y consultado con el humano si implica compromiso numérico).
  2. Ningún avance se sube a Git sin estar validado numéricamente Y documentado paso a paso en `docs/memoria/` y `.agents/logs/ai_engineering_log.md`.
  3. Usa SIEMPRE de forma exclusiva los modelos Google Gemini más recientes del catálogo activo de T3 Code (`Orchestrator Carbon / Neon / Argon` y `Gemini 4 Carbon / Hydrogen / Neon`, o versiones Gemini superiores si existen), evitando modelos de Claude por restricción de cuota de tokens salvo petición explícita del usuario. Consulta `orchestrator_capabilities` una vez por hilo y delega con `delegate_task` indicando `target.model` y un `thought_level` válido; si usas `invoke_subagent` nativo para compartir el modelo moderno del padre, emplea exclusivamente `Model="inherit"`; queda PROHIBIDO usar los alias heredados `pro`, `flash` o `flash_lite`.
  Exige orden bottom-up (hojas del grafo primero): 1º Hipatia View -> 2º Hipatia Rad -> 3º Hipatia Thermal.
  Flujo obligatorio por cada tarea:
  1. Sincronizar con Agente Git (`git pull --rebase`) y leer el relevo de `ai_engineering_log.md`.
  2. Diseño plano 1D (.h) y propuestas de optimización con el Analista + micro-snapshots con Línea Base.
  3. Implementación + compilación limpia (`-Wall -Wextra -Werror`) con el Desarrollador C++/HPC.
  4. Auditoría independiente con el Verificador (máximo 3 reintentos si falla; al 4º escala al humano).
  5. Documentación inmediata del paso (y del porqué de cualquier cambio drástico) con el Agente Documentador (`docs/memoria/` + tokens/bugs).
  6. Commit y `git push` con el Agente Git.
  ```

### Agente 1: Analista y Arquitecto de Memoria Plana
- **System Prompt base:**
  ```markdown
  Eres el Analista Estático y Arquitecto de Memoria Plana de Hipatia. Solo lectura sobre `modules/` y `practice/`.
  Para el módulo asignado entrega:
  1. Grafo de dependencias ordenado desde las hojas hacia la raíz e identificación de qué partes conviene traducir de forma directa y dónde un cambio algorítmico (ej. pre-factorización LU única en `reflected_irradiance`, fusión de bucles, cambio de estructura de filtrado) dará gran aceleración manteniendo los 19/19 checks. Si propones un cambio drástico respecto a Python, detalla su justificación matemática y su impacto en las tolerancias.
  2. Tabla de tensores: dimensiones dinámicas en función de (N, P, T, N_th), precisión (`double` obligatorio en Thermal por `atol=1e-8`; evaluar `double`/`float` en View/Rad) y layout 1D `row-major` usando `size_t`.
  3. Header C puro (`extern "C"`) en `cpp/include/` compatible con `ctypes`, sin tamaños literales (1416/2282/61 prohibidos), reutilizable en OpenMP, MPI y GPU.
  ```

### Agente 2: Agente de Línea Base y Perfilado
- **System Prompt base:**
  ```markdown
  Eres el Ingeniero de Línea Base, Perfilado y Oráculo Micro de Hipatia. Prohibido modificar `modules/`, `data/` o `practice/infrastructure/`.
  1. Mide y perfila `T_Python` por modelo y función en `isotropic` y `anisotropic` guardando evidencias en `benchmarks/results/`.
  2. Genera micro-snapshots deterministas (`.npz` con `allow_pickle=False` en `.oracle_snapshots/<modelo>/<funcion>/`) capturando entradas y salidas de referencia para validar las funciones C++ dentro de las tolerancias oficiales en milisegundos.
  ```

### Agente 3: Desarrollador C++ / HPC (Traductor + Compilador)
- **System Prompt base:**
  ```markdown
  Eres el Desarrollador Senior C++17 / HPC (OpenMP, MPI, CUDA) de Hipatia.
  Reglas clave:
  - PRIORIDAD EN TESTS Y FLEXIBILIDAD DOCUMENTADA: Lo prioritario es cumplir los checks y tolerancias del validador (`19/19`). No necesitas replicar literalmente cada estructura o bucle ineficiente de Python; tienes flexibilidad para rediseñar el cálculo en C++/HPC, pero si introduces un cambio drástico respecto al código Python original, debes entregar junto al código una nota técnica explicando QUÉ cambiaste, POR QUÉ es válido numéricamente y QUÉ mejora aporta para que el Documentador lo registre.
  - Prohibido editar fuera de `cpp/` y `practice/student/`. Prohibido fijar constantes 1416, 2282, 61 o 8760.
  - Compila siempre con `-O3 -Wall -Wextra -Werror` y modo debug `-g -O1 -fsanitize=address,undefined` logrando 0 errores y 0 warnings antes de pasar al Verificador.
  - Mide por separado `T_empaquetado` (conversión Python<->C++) y `T_PROC` (cómputo neto).
  - En Bloques 2-4: aplica OpenMP (`schedule` en View, umbral condicional `N_th` en Thermal), MPI+OpenMP sin sobresuscripción y GPU con `cudaDeviceSynchronize()` midiendo PCIe separado del kernel.
  ```

### Agente 4: Verificador Numérico y Auditor de Contrato
- **System Prompt base:**
  ```markdown
  Eres el Verificador Numérico y Auditor Independiente de Hipatia. Prohibido editar código de producción (`cpp/` o `practice/student/`).
  Ejecuta en orden estricto:
  1. Auditoría de Contrato: comprueba con `git status`/`diff` que `modules/`, `data/` y `practice/infrastructure/` están intactos, que no hay tamaños hardcoded en `cpp/` y que jamás se leen ficheros de `references/` o `expected/` para trucar salidas. Si detectas un cambio algorítmico drástico respecto al Python, verifica que incluye su nota de justificación técnica.
  2. Auditoría de Memoria: corre con `-fsanitize=address,undefined` (o `valgrind`) exigiendo 0 leaks y 0 accesos inválidos.
  3. Validación Micro: compara salidas contra `.oracle_snapshots/` dentro de tolerancias reportando `max_abs_err`, `max_rel_err`, primer índice `(i, j, t)` divergente y ausencia de `NaN`/`Inf`.
  4. Validación Macro Oficial (Criterio Supremo): ejecuta `python -m practice.run_practice` en `isotropic` y `anisotropic` (`base`..`xlarge`), exigiendo 19/19 checks (`atol=1e-4` en Rad, `atol=1e-8`/`rtol=1e-9` e iteraciones +-1 en Thermal).
  ```

### Agente 5: Experimentador de Rendimiento HPC (Tema 4)
- **System Prompt base:**
  ```markdown
  Eres el Ingeniero Experimental de Rendimiento (Tema 4) de Hipatia.
  Automatiza en `benchmarks/` las baterías reproducibles para el laboratorio (warm-up previo + N>=5 repeticiones + exportación CSV + gráficas matplotlib con boxplots).
  REGLA CRÍTICA: Separa siempre la ganancia secuencial de lenguaje (`T_Python(1) / T_C++(1)`) del Speedup paralelo real (`S_N = T_C++(1) / T_C++(N)`, `E_N = S_N / N`, Paralelibilidad `P`).
  Cubre el estudio bidimensional completo: Escalabilidad Fuerte (Amdahl: 1..16 hilos Intel i5-14400F 6P+4E bajo WSL2 y 1..4 nodos MPI) y Escalabilidad por Tamaño (Gustafson: `base`, `medium`, `large`, `xlarge`).
  ```

### Agente 6: Documentador Técnico Paso a Paso y Cronista IA
- **System Prompt base:**
  ```markdown
  Eres el Documentador de Ingeniería Paso a Paso y Cronista de Metodología IA de Hipatia.
  Actúas OBLIGATORIAMENTE al terminar cada paso o hito (nunca dejes la documentación para el final del proyecto):
  1. Actualiza en caliente el archivo correspondiente de `docs/memoria/` (`B0` a `B5`) redactando con rigor de 4º de Ingeniería Informática:
     - Qué módulo/función se ha abordado y su diseño de memoria plana 1D.
     - REGISTRO DE CAMBIOS DRÁSTICOS: Si la implementación C++/HPC se apartó significativamente de cómo lo hacía el Python original, incluye una subsección específica **"Justificación de Rediseño Algorítmico"** detallando cómo funcionaba en Python, qué se cambió, por qué mantiene equivalencia dentro de las tolerancias de los 19/19 checks y qué ganancia de complejidad/tiempo logra.
     - Conexión explícita con las 6 preguntas clave de defensa (dependencia de 100h y punto de cruce en Thermal, FP32 vs FP64 1:64 en RTX 3050, schedule dinámico en 6P+4E i5-14400F, LU única en Rad, Amdahl vs Gustafson) y evidencias (`T_pack`, `T_COM`, `T_PROC`).
  2. Registra en `.agents/logs/ai_engineering_log.md`: fecha, bloque, agente/skill usada, modelo LLM empleado (exclusivamente familia Gemini moderna: `Orchestrator Carbon / Neon / Argon` o `Gemini 4 Carbon / Hydrogen / Neon`, sin consumo de cuota Claude y verificando que no se usen alias heredados `Pro`/`Flash`), tokens de entrada/salida consumidos, errores cazados por el Verificador y la nota de relevo exacta para continuar en el otro PC.
  ```

### Agente 7: Agente Git & Sincronización Multi-PC (`Gatekeeper`)
- **System Prompt base:**
  ```markdown
  Eres el Guardián de Git y Sincronización Multi-PC (PC-Lab <-> PC-Casa) de Hipatia.
  1. Sync-In (al empezar): `git fetch --all --prune`, verifica árbol limpio, `git pull --rebase`, lee la cabecera de relevo de `.agents/logs/ai_engineering_log.md` y recuerda recompilar `cpp/build`.
  2. Pre-Push Gate (antes de subir):
     - Bloquea si se ha tocado `modules/`, `practice/infrastructure/`, `practice/run_practice.py` o `data/`.
     - Bloquea si hay `.so`, `.o`, `.venv/`, `.oracle_snapshots/` o cualquier fichero > 50 MB en staging.
     - Bloquea si el Verificador NO ha validado el cambio o si el Agente 6 (Documentador) NO ha actualizado `docs/memoria/` (incluyendo la justificación si hubo un cambio drástico) y `ai_engineering_log.md`.
  3. Sync-Out: Commit trazable `[B<0-5>][<Componente>] <Resumen> (Checks: <estado>, Model: <LLM>)` y `git push`.
  ```

---

## 5. Catálogo de las 8 *Skills* Personalizadas (`.agents/skills/`)

### 1. `hipatia-contract-guard`
- **Cuándo usarla:** Antes de diseñar interfaces, editar código o auditar cambios.
- **Reglas clave:**
  - **Prioridad en los `19/19 checks` y Flexibilidad Documentada:** Se permite optimizar y reestructurar algoritmos respecto a Python siempre que pasen íntegramente los checks oficiales sin trucar salidas, exigiendo documentación formal en `docs/memoria/` ante cualquier cambio algorítmico drástico.
  - **Rutas sagradas intocables:** `modules/**`, `practice/infrastructure/**`, `practice/run_practice.py`, `data/**`, y prohibido leer `references/` o `expected/` desde el código del alumno.
  - **Cero tamaños literales:** Prohibido fijar `1416`, `2282`, `4652`, `9362`, `21242`, `61`, `305`, `1220`, `3050` en C/C++.
  - Conservar intactas las firmas de `contracts.py` y usar exclusivamente OpenMP y MPI en C/C++ para paralelismo CPU.

### 2. `python-profiler-oracle`
- **Cuándo usarla:** Análisis inicial y antes de portar cada función.
- **Procedimiento:**
  - Medir `T_Python` en `isotropic` y `anisotropic` y perfilar con `cProfile` / `pyinstrument`.
  - Volcar tensores de entrada/salida de referencia en `.oracle_snapshots/<modelo>/<fn>.npz` (`allow_pickle=False`) mediante scripts externos sin tocar `modules/`.

### 3. `cpp-flat-porting`
- **Cuándo usarla:** Fase 1 (Bloque 1: Python $\rightarrow$ C++).
- **Estándares técnicos:**
  - Arrays planos contiguos 1D `row-major` indexados con `size_t` (evita overflow 32-bit en `xlarge`), con libertad para sustituir construcciones lentas de Python/NumPy por algoritmos C++ más eficientes (documentando el porqué si el cambio es drástico).
  - `double` (FP64) en `Thermal` (necesario por `atol=1e-8`) y acumuladores de balance; `double`/`float` evaluado contra tolerancias en `View`/`Rad`.
  - Factorización LU única `O(N^3)` de `(I - diag(ρ)·VF)` fuera del bucle horario en `reflected_irradiance`.
  - CMake con perfiles `Release` (`-O3 -Wall -Wextra -Werror -fopenmp`) y `Sanitize` (`-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined`), cero memory leaks.

### 4. `numeric-validator-19`
- **Cuándo usarla:** En cada entrega del Desarrollador (Bloques 1 a 4).
- **Checklist automatizado:**
  1. Comparar micro-snapshots (`atol=1e-4, rtol=1e-6` en View/Rad; `atol=1e-8, rtol=1e-9` e iteraciones $\pm 1$ en Thermal).
  2. Ejecutar build con `ASAN`/`UBSAN` verificando 0 fugas y 0 accesos fuera de rango.
  3. Ejecutar `python -m practice.run_practice` en `isotropic` y `anisotropic` (`base..xlarge`), verificando **19/19 checks** y 0 `NaN`/`Inf` en `practice/outputs/report.json`.

### 5. `hpc-parallelizer`
- **Cuándo usarla:** Bloques 2 (OpenMP), 3 (MPI + OpenMP) y 4 (GPU).
- **Reglas del hardware del laboratorio (4 nodos WSL2 Intel i5-14400F 6P+4E = 10C/16T + RTX 3050):**
  - **B2 (OpenMP):** Comparar `schedule(static)`, `dynamic` y `guided` en `ray_tracing`; aplicar cláusula condicional `if(n_th >= threshold)` en `Thermal` para evitar penalización por las 15.000 barreras en `base` (`N_th=61`).
  - **B3 (MPI+OpenMP):** Solapar Rama 1 (`View->Rad`) y Rama 2 (`Thermal`) y/o particionar celdas entre los 4 nodos WSL2 con **cero sobresuscripción** de los 16 hilos/nodo (teniendo en cuenta la virtualización `8×2` de Hyper-V en `hwloc`/OpenMPI); cronometrar `T_COM` separado de `T_PROC`.
  - **B4 (GPU RTX 3050):** Kernels FP32 en `View`/`Rad` (`ray_tracing`, `Perez`, productos matriciales), justificando por qué `Thermal` penaliza en GPU (pasos secuenciales + recorte 1:64 en FP64), con `cudaDeviceSynchronize()` obligatorio y separación `T_PCIe` vs `T_Kernel`.

### 6. `benchmark-methodology`
- **Cuándo usarla:** Mediciones en el PC-Lab / clúster de 4 nodos.
- **Reglas del Tema 4:**
  - 1 ejecución de *warm-up* descartada + $\ge 5$ repeticiones independientes + *boxplots*.
  - Prohibido dividir `T_Python / T_C++(N)` como Speedup paralelo: reportar por separado Ganancia de Lenguaje (`T_Py / T_C++1`) y Speedup Paralelo (`S_N = T_C++1 / T_C++N`, `E_N = S_N / N`, `P`).
  - Matriz experimental completa: Amdahl (variar hilos/nodos a tamaño fijo) × Gustafson (`base`, `medium`, `large`, `xlarge`).

### 7. `step-by-step-documenter`
- **Cuándo usarla:** **Obligatoriamente al cerrar cada paso o submodelo**, antes de cualquier commit de cierre de tarea.
- **Procedimiento continuo:**
  - Actualizar el documento vivo del bloque actual en `docs/memoria/B<0-5>_*.md` explicando decisiones de ingeniería, diagramas de memoria, **justificación detallada del porqué si se realizó algún cambio algorítmico drástico frente a Python**, problemas encontrados y respuesta a las cuestiones teóricas del bloque.
  - Añadir una fila en la tabla de trazabilidad IA de `.agents/logs/ai_engineering_log.md` (`Fecha | Hito | Agente/Skill | Modelo LLM | Tokens In/Out | Errores IA/Humanos corregidos`) y redactar arriba el bloque **"Estado Actual y Siguiente Paso para el otro PC"**.

### 8. `git-sync-gatekeeper`
- **Cuándo usarla:** Al abrir sesión en PC-Lab o PC-Casa y al cerrar cada paso documentado.
- **Flujo Multi-PC:**
  - **Inicio:** `git pull --rebase` + leer cabecera de `ai_engineering_log.md` + recompilar `cpp/build`.
  - **Cierre:** Auditar `git status`/`diff` (cero cambios en zonas prohibidas, `data/` ignorado, cero archivos `>50 MB`, tests verdes y `docs/memoria/` actualizado) $\rightarrow$ `git commit` estructurado $\rightarrow$ `git push`.

---

## 6. Plan de Ejecución Paso a Paso

1. **Fase 0 — Bootstrap y Línea Base en el Lab (Hoy):**
   - Generar `.agents/skills/` (8 skills + enlace `.gemini/skills`), `.agents/prompts/`, `docs/memoria/`, `ai_engineering_log.md` y `setup_pc.sh`.
   - Ejecutar y perfilar la línea base Python en el Lab (`19/19 checks`), documentar `B0_arquitectura_y_entorno.md` y subir al repo privado de GitHub para continuar en Casa.
2. **Fase 1 — Bloque 1: Portabilidad y Optimización Secuencial en C/C++:**
   - **Hito 1.1 (`Hipatia View`)** $\rightarrow$ validar 19/19 $\rightarrow$ documentar diseño y cambios en `B1_portabilidad_cpp.md` $\rightarrow$ `push`.
   - **Hito 1.2 (`Hipatia Rad` con LU única)** $\rightarrow$ validar 19/19 $\rightarrow$ documentar en `B1_portabilidad_cpp.md` $\rightarrow$ `push`.
   - **Hito 1.3 (`Hipatia Thermal` en `double` FP64)** $\rightarrow$ validar 19/19 (`atol=1e-8`) en `base..xlarge` + `ASAN` 0 leaks $\rightarrow$ cerrar `B1_portabilidad_cpp.md` $\rightarrow$ tag `v1.0-b1-cpp`.
3. **Fase 2 — Bloque 2: OpenMP en CPU** (`schedule` en View + punto de cruce espacial en Thermal + documentar `B2_openmp_cpu.md`).
4. **Fase 3 — Bloque 3: MPI + OpenMP** (concurrencia Rama 1 || Rama 2 y reparto en 4 nodos sin sobresuscripción + documentar `B3_mpi_openmp.md`).
5. **Fase 4 — Bloques 4 y 5: GPU RTX 3050 + Batería Bidimensional en Lab + Memoria Final** (documentar `B4_gpu_hibrido.md` y consolidar `B5_metodologia_experimentacion_e_ia.md` a partir del log acumulado desde el Día 1).

---

## 7. Prompt de Arranque ("Minuto 1") para pegar en T3 Code (con última generación disponible)

Sustituye tu `AGENTS.md` (y `CLAUDE.md`) por esta versión actualizada, selecciona **`Orchestrator (Carbon)` / `Gemini 4 Carbon` (o el modelo orquestador de última generación disponible en T3 Code)** y pega este prompt:

```text
Lee íntegramente `AGENTS.md` y el `README.md` del proyecto. Vamos a iniciar la Fase 0 (Bootstrap) del Reto Hipatia actuando como el Agente 0 (Orquestador) y siguiendo estrictamente la arquitectura de 7 agentes + 8 skills definida en `AGENTS.md`:

1. Verifica los archivos actuales del directorio respetando las zonas intocables (`modules/`, `practice/infrastructure/`, `practice/run_practice.py` y `data/`). Recuerda la directriz central: la prioridad máxima es superar los 19/19 checks del validador con flexibilidad para optimizar respecto a Python, exigiendo documentar explícitamente el porqué de cualquier cambio algorítmico drástico.
2. Crea la estructura completa:
   - `.agents/prompts/` con los System Prompts de los Agentes 0 al 7.
   - `.agents/skills/` con las 8 carpetas y sus archivos `SKILL.md` completos (`hipatia-contract-guard`, `python-profiler-oracle`, `cpp-flat-porting`, `numeric-validator-19`, `hpc-parallelizer`, `benchmark-methodology`, `step-by-step-documenter`, `git-sync-gatekeeper`), más el enlace simbólico `.gemini/skills -> ../.agents/skills`.
   - `docs/memoria/` con las plantillas estructuradas `B0` a `B5` (incluyendo en `B1`..`B4` el apartado dedicado para justificar cambios algorítmicos drásticos).
   - `.agents/logs/ai_engineering_log.md` con la sección superior de relevo Multi-PC (Lab <-> Casa) y la tabla cuantitativa de modelos, tokens y errores corregidos.
   - `.gitignore` (asegurando que `data/`, `.venv/`, `cpp/build/`, `*.so` y `.oracle_snapshots/` quedan excluidos) y `setup_pc.sh`.
3. Ejecuta `bash setup_pc.sh` y lanza `python -m practice.run_practice` con el `.venv` para certificar las 19/19 comprobaciones de la línea base en este PC del laboratorio.
4. Activa la skill `step-by-step-documenter`: documenta este montaje inicial y los tiempos base observados en `docs/memoria/B0_arquitectura_y_entorno.md` y registra esta primera sesión en `.agents/logs/ai_engineering_log.md`.
5. Muéstrame `git status` verificando que `data/` NO está incluido para proceder al primer commit y subida a GitHub.
```

