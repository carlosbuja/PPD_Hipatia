# B5 — Metodología Experimental (Amdahl × Gustafson) e Ingeniería con IA

> [!NOTE]
> Documento vivo del **Bloque 5 (1,50 pts, memoria obligatoria)**. Consolida la batería estadística experimental (Tema 4), las respuestas de defensa técnica y la trazabilidad completa de agentes IA, prompts, skills, tokens y bugs corregidos desde el Día 1.

---

## 1. Protocolo Estadístico y Separación de Métricas (Tema 4)

- **Regla de muestreo:** 1 ejecución de *warm-up* descartada + $N \ge 5$ repeticiones independientes por configuración, almacenadas en CSV bajo `benchmarks/results/` y representadas con *boxplots* (`matplotlib`).
- **Separación obligatoria de métricas:**
  - **Ganancia secuencial de lenguaje:** $G_{\text{lang}} = \frac{T_{\text{Python}}}{T_{\text{C++}(1)}}$
  - **Speedup paralelo real:** $S_N = \frac{T_{\text{C++}(1)}}{T_{\text{C++}(N)}}$
  - **Eficiencia paralela:** $E_N = \frac{S_N}{N}$
  - **Fracción paralelizable (Ley de Amdahl):** $P = \frac{1 - 1/S_N}{1 - 1/N}$

---

## 2. Estudio Bidimensional: Amdahl × Gustafson

### 2.1 Escalabilidad Fuerte (Ley de Amdahl)
- Barrido de hilos ($1 \dots 16$ local / $1 \dots 20$ nodo Lab 6P+8E) y nodos MPI ($1 \dots 4$) a tamaño fijo (`base`, `medium`, `large`, `xlarge`).
- *(Insertar tablas, CSVs referenciados y rutas a boxplots en Fase 4).*

### 2.2 Escalabilidad por Tamaño (Ley de Gustafson)
- Evolución de rendimiento y eficiencia escalada a través de `base` ($1\times$), `medium` ($2\times/5\times$), `large` ($4\times/20\times$) y `xlarge` ($8\times/50\times$) en `isotropic` y `anisotropic`.
- *(Insertar tablas y figuras en Fase 4).*

---

## 3. Síntesis de las 6 Cuestiones Clave de Defensa Técnica

1. **Dependencia temporal de 100 h y punto de cruce espacial en `Thermal`:** *(Resumen con evidencias de B2).*
2. **FP32 vs FP64 (recorte 1:64) en GPU NVIDIA RTX 3050:** *(Resumen con evidencias de B4).*
3. **Desequilibrio de carga y `schedule` dinámico en CPU híbrida 6P+8E (`ray_tracing`):** *(Resumen con evidencias de B2).*
4. **Factorización LU única en `reflected_irradiance` (`Hipatia Rad`):** *(Resumen con evidencias de B1).*
5. **Interpretación conjunta de Amdahl vs Gustafson en el clúster de 4 nodos:** *(Resumen con evidencias de B3 y B5).*
6. **Separación entre ganancia de lenguaje ($G_{\text{lang}}$), sobrecostes (`T_pack`, `T_COM`, `T_PCIe`) y Speedup paralelo real ($S_N$):** *(Resumen con evidencias de B1–B5).*

---

## 4. Auditoría de Metodología e Ingeniería Asistida por IA

- **Arquitectura multiagente documentada:** 8 roles (`00_orquestador` .. `07_git_sync_gatekeeper`) en `.agents/prompts/` + 8 skills en `.agents/skills/`.
- **Criterios de selección de modelos LLM:** Asignación diferenciada por complejidad de razonamiento vs coste de tokens adoptando de forma exclusiva el ecosistema Gemini de última generación en Antigravity / T3 Code por restricción de cuota de tokens en Claude: **`Orchestrator (Carbon)`** (`gemini-pro-orchestrator`) y **`Gemini 4 Carbon` / `Hydrogen`** (`gemini-4-carbon`, `gemini-4-hydrogen`) para orquestación, arquitectura de memoria plana, desarrollo C++17/HPC y síntesis técnica; y **`Gemini 4 Neon`** (`gemini-4-neon`) / **`Orchestrator (Neon)`** (`gemini-pro-orchestrator-neon`) para perfilado, verificación independiente, baterías estadísticas y Git gatekeeping. Quedan descartados los modelos Claude y prohibidos los alias heredados `Pro`/`Flash` a partir de la auditoría de cierre del Hito 1.1 y el Hito 1.2.
- **Resumen consolidado desde `.agents/logs/ai_engineering_log.md`:** *(Consolidar tabla final de tokens In/Out, hitos y catálogo de errores de IA y humanos cazados durante el proyecto).*
