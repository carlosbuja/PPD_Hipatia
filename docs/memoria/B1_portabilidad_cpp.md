# B1 — Portabilidad y Optimización Secuencial en C++17 (Memoria Plana 1D)

> [!NOTE]
> Documento vivo del **Bloque 1 (2,50 pts, mín. 1,25)**. Se actualiza de forma incremental al cerrar cada hito: Hito 1.1 (`Hipatia View`), Hito 1.2 (`Hipatia Rad`), Hito 1.3 (`Hipatia Thermal`).

---

## 1. Diseño de Memoria Plana 1D y Contratos ABI (`cpp/include/`)

- **Layout:** Vectores contiguos 1D `row-major` (`idx = static_cast<size_t>(i) * cols + static_cast<size_t>(j)`).
- **Cero literales:** Sin constantes `1416`, `2282`, `4652`, `9362`, `21242`, `61`, `305`, `1220`, `3050` ni `8760` fijas en C/C++.
- **Precisión numérica:** `double` (FP64) obligatorio en `Thermal` y acumuladores de balance; evaluación de precisión `double`/`float` en `View`/`Rad`.
- **Interfaz:** Cabeceras C puras (`extern "C"`) para consumo vía `ctypes` desde `practice/student/`.

### Tabla de Tensores Planos 1D
| Módulo | Tensor | Dimensiones Dinámicas | Tipo | Rol |
| :--- | :--- | :--- | :---: | :--- |
| `View` | *(Por completar en Hito 1.1)* | — | — | — |
| `Rad` | *(Por completar en Hito 1.2)* | — | — | — |
| `Thermal` | *(Por completar en Hito 1.3)* | — | `double` | Obligatorio por `atol=1e-8` |

---

## 2. Hito 1.1 — `Hipatia View` (Secuencial C++17)

- **Funciones portadas:** `obstacles_precalculation`, `ray_tracing`, `weights_sky_patches`, `view_factors`.
- **Compilación y ASAN/UBSAN:** *(Pendiente)*
- **Validación Micro + Macro (19/19):** *(Pendiente)*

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

### 5.1 Ejemplo Previsto: Pre-factorización LU Única en `reflected_irradiance` (`Hipatia Rad`)
- **Qué hacía la referencia Python:** *(Completar tras analizar `modules/hipatia_rad/reflected_irradiance.py` en Hito 1.2).*
- **Qué se rediseñó en C++/HPC:** Factorización LU única de $(I - \text{diag}(\rho)\cdot\text{VF})$ en $O(N^3)$ fuera del bucle horario, seguida de $T$ sustituciones hacia adelante/atrás $O(N^2 \cdot T)$ (LAPACKE `dgetrf`/`dgetrs`).
- **Equivalencia matemática e impacto en tolerancias (19/19):** *(Completar con errores medidos `max_abs_err` / `max_rel_err`).*
- **Ganancia de complejidad y tiempo:** *(Completar con mediciones `T_Python` vs `T_C++(1)`).*

*(Añadir aquí nuevas subsecciones `5.x` para cualquier otro cambio drástico en View, Rad o Thermal).*

---

## 6. Desglose de Tiempos Secuenciales (`T_pack` vs `T_PROC`) y Ganancia de Lenguaje

| Submodelo | `T_Python` (s) | `T_pack` Python$\leftrightarrow$C++ (s) | `T_PROC` C++17 (s) | `T_C++(1)` Total (s) | Ganancia de Lenguaje $G_{\text{lang}} = T_{\text{Py}} / T_{\text{C++}(1)}$ | Checks (`19/19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `View` | — | — | — | — | — | — |
| `Rad (iso)` | — | — | — | — | — | — |
| `Rad (aniso)` | — | — | — | — | — | — |
| `Thermal (iso)` | — | — | — | — | — | — |
| `Thermal (aniso)` | — | — | — | — | — | — |
