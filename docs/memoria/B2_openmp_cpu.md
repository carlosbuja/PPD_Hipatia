# B2 — Paralelismo en Memoria Compartida con OpenMP (CPU)

> [!NOTE]
> Documento vivo del **Bloque 2 (2,50 pts, mín. 1,25)**. Registra la paralelización OpenMP sobre CPU híbrida (Intel 6P+8E = 20 hilos en laboratorio / 16 hilos locales), estrategias de planificación, punto de cruce en `Thermal` y verificación `19/19`.

---

## 1. Estrategias OpenMP por Submodelo

### 1.1 `Hipatia View`: Planificación Dinámica frente a Desequilibrio de Carga
- **Problema:** `ray_tracing` presenta fuerte irregularidad entre celdas (`shared_wall_cells` omitidas de inmediato y ventanas angulares variables) y heterogeneidad entre P-cores y E-cores en el procesador Intel híbrido.
- **Comparativa de planificadores:** `schedule(static)` vs `schedule(dynamic, chunk)` vs `schedule(guided)`.
- **Resultados empíricos (Completar en Fase 2):** *(Tabla comparativa de tiempos, Speedup $S_N$ y eficiencia $E_N$ por `schedule`).*

### 1.2 `Hipatia Rad`: Paralelismo en `beam`, `Perez` y Multi-RHS
- **Control de hilos BLAS:** Desactivar hilos internos de OpenBLAS (`OPENBLAS_NUM_THREADS=1`) dentro de regiones OpenMP para evitar sobresuscripción.
- **Resultados empíricos:** *(Completar en Fase 2).*

### 1.3 `Hipatia Thermal`: Dependencia Temporal de 100 h y Umbral Espacial Condicional
- **Prohibición de paralelismo temporal:** El bucle `0..8760` presenta dependencia *loop-carried* sobre las 100 horas previas (`surface_balance`).
- **Cláusula condicional `if(n_th >= threshold)`:** En tamaño `base` ($N_{\text{th}} = 61$), ~15.000 barreras OpenMP anuales superan la ganancia de cómputo. Se mide empíricamente el punto de cruce a lo largo de `base` ($61$), `medium` ($305$), `large` ($1.220$) y `xlarge` ($3.050$).
- **Resultados empíricos:** *(Completar en Fase 2).*

---

## 2. Justificación de Rediseños Algorítmicos Drásticos respecto a Python

> [!IMPORTANT]
> Documentar aquí cualquier reorganización de bucles, cambio de orden de reducción o reestructuración de datos introducida en OpenMP para evitar condiciones de carrera, false sharing o pérdida de precisión en FP64 (`atol=1e-8`).

- **Qué hacía la referencia Python / C++ secuencial:** *(Completar si aplica).*
- **Qué se rediseñó para OpenMP:** *(Completar si aplica).*
- **Equivalencia matemática e impacto en tolerancias (19/19):** *(Completar si aplica).*
- **Ganancia de complejidad y tiempo:** *(Completar si aplica).*

---

## 3. Validación (19/19 Checks) y Métricas OpenMP ($S_N$, $E_N$, $P$)

| Submodelo | Tamaño | Hilos ($N$) | `T_C++(1)` (s) | `T_C++(N)` (s) | Speedup $S_N$ | Eficiencia $E_N$ | Fracción Paralela $P$ | Checks (`19/19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `View` | — | — | — | — | — | — | — | — |
| `Rad` | — | — | — | — | — | — | — | — |
| `Thermal` | — | — | — | — | — | — | — | — |
