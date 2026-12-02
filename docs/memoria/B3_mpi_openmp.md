# B3 — Orquestación Híbrida MPI + OpenMP (Solapamiento DAG y Multinodo)

> [!NOTE]
> Documento vivo del **Bloque 3 (2,00 pts, mín. 1,00)**. Detalla la ejecución concurrente de Rama 1 (`View -> Rad`) || Rama 2 (`Thermal`) y la distribución multinodo en el clúster (4 nodos × 20 hilos = 80 hilos lógicos) sin sobresuscripción.

---

## 1. Arquitectura de Orquestación MPI + OpenMP

- **Solapamiento a nivel de ramas del DAG:** Ejecución simultánea de la rama secuencial interna (`run_geometry_model -> run_radiation_model`) y la rama térmica independiente (`run_thermal_model`).
- **Partición y afinidad sin sobresuscripción:** Regla estricta $\text{ranks\_por\_nodo} \times \text{OMP\_NUM\_THREADS} \le 20$ (clúster Lab) o $\le 16$ (WSL2 local), usando mapeo por socket/nodo (`--bind-to`, `OMP_PROC_BIND`).
- **Instrumentación separada:** Registro explícito de `T_COM` (serialización, `MPI_Send`/`MPI_Recv`/`MPI_Gatherv`) frente a `T_PROC` (cómputo neto).

---

## 2. Justificación de Rediseños Algorítmicos Drásticos respecto a Python

> [!IMPORTANT]
> Documentar aquí cualquier cambio drástico en el esquema de comunicación, descomposición de dominio, reparto estático/dinámico entre rangos MPI o reordenamiento de memoria necesario para la distribución multinodo.

- **Qué hacía la referencia Python / OpenMP:** *(Completar si aplica).*
- **Qué se rediseñó en MPI + OpenMP:** *(Completar si aplica).*
- **Equivalencia matemática e impacto en tolerancias (19/19):** *(Completar si aplica).*
- **Ganancia de complejidad y tiempo:** *(Completar si aplica).*

---

## 3. Resultados Experimentales Multinodo y Validación (19/19 Checks)

| Escala | Nodos / Rangos MPI | `OMP_NUM_THREADS` | `T_COM` (s) | `T_PROC` (s) | `T_Total` (s) | Speedup $S_N$ | Eficiencia $E_N$ | Checks (`19/19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | — | — | — | — | — | — | — | — |
| `medium` | — | — | — | — | — | — | — | — |
| `large` | — | — | — | — | — | — | — | — |
| `xlarge` | — | — | — | — | — | — | — | — |
