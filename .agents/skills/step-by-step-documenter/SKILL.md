---
name: step-by-step-documenter
description: >-
  Updates the live engineering report in docs/memoria/ (including explicit algorithmic
  redesign justifications) and logs AI models, tokens, bug fixes, and PC handoff notes
  in .agents/logs/ai_engineering_log.md. Must be used at the end of every milestone.
---

# Step-by-Step Technical Documenter & AI Chronicler

## Mandatory Trigger
Execute **immediately upon closing any step or submodel milestone**—never defer documentation to the end of the project and never allow a Git push without updated docs and AI logs.

## Procedure

1. **Update `docs/memoria/B<0-5>_*.md`:**
   - Document the module/function addressed, dynamic 1D `row-major` memory design, and compilation/validation evidence (`19/19 checks`, `ASAN` status, `T_pack`, `T_COM`/`T_PCIe`, `T_PROC`).
   - **Mandatory Drastic-Change Subsection (`Justificación de Rediseño Algorítmico`):** Whenever the C++/HPC implementation departs significantly from Python, write clearly:
     1. *Qué hacía la referencia Python*
     2. *Qué rediseño se implementó en C++/HPC*
     3. *Justificación matemática y validación numérica (cumplimiento 19/19)*
     4. *Ganancia de complejidad asintótica y tiempo medido*
   - Connect technical findings directly to the 6 core defense questions (100h dependency & spatial crossover in Thermal; FP32 vs FP64 1:64 ratio on RTX 3050; dynamic scheduling on hybrid 6P+4E i5-14400F cores; single LU factorization in Rad; Amdahl vs Gustafson; language gain vs parallel speedup).

2. **Update `docs/memoria/Bitacora_incidencias_ia_defensa.md` (General Incident & Change Log):**
   - Append any new engineering, hardware, environment, human-correction, or AI-generated incident/fix encountered in the active block (`B0..B5`) so the defense log stays continuously up to date across every change and milestone.

3. **Update `.agents/logs/ai_engineering_log.md`:**
   - Update the top **"Estado Actual y Siguiente Paso para el otro PC (Relevo Lab <-> Casa)"** banner with current branch/commit status, validated checks, and exact next step.
   - Append a quantitative row to the traceability table:
     `Fecha | Hito / Bloque | Agente / Skill | Modelo LLM | Tokens In (est.) | Tokens Out (est.) | Errores IA / Humanos Cazados y Corregidos | Estado`
