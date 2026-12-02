# Bitácora de Ingeniería IA y Relevo Multi-PC — Reto Hipatia (PPD 2026/2027)

## Estado Actual y Siguiente Paso para el otro PC (Relevo Lab <-> Casa)

- **Última actualización:** 2026-12-02 (Cierre de jornada Fase 0 en PC-Lab `DESKTOP-ER0FP09` WSL2 $\rightarrow$ Relevo hacia PC-Casa)
- **Bloque / Hito actual:** **Fase 0 — Bootstrap, Entorno y Línea Base (`19/19` Certificada y Sincronizada en GitHub)**
- **Resumen de lo completado hoy:**
  - **(a) Arquitectura Multiagente y Entorno:** Desplegados los 8 *system prompts* (`.agents/prompts/00..07`), 8 skills (`.agents/skills/*` + `.gemini/skills -> ../.agents/skills`), plantillas vivas de memoria (`docs/memoria/B0..B5`), `.gitignore` (blindado contra `data/`, `.venv/`, `cpp/build/`, `.oracle_snapshots/`, `practice/outputs/`, `*:Zone.Identifier`) y `setup_pc.sh`.
  - **(b) Distribución Oficial:** Verificados por CRC (`None`, `300` entradas, `0` `.py` faltantes) y aplanados en raíz los paquetes oficiales de Hipatia manteniendo intactas `modules/`, `practice/infrastructure/`, `practice/run_practice.py` y `data/`.
  - **(c) Entorno `.venv` y Certificación `19/19`:** Entorno Python 3.13.5 operativo y validado **`19/19 [OK]` (`RESULTADO GLOBAL: CORRECTO`)** en tamaño `base` tanto para `isotropic` (`T_execute_models = 4,1521 s`) como para `anisotropic` (`T_execute_models = 5,6307 s`), documentado en `docs/memoria/B0_arquitectura_y_entorno.md` y `benchmarks/results/b0_baseline_python.json`.
  - **(d) Sincronización GitHub:** Subida inicial al repositorio privado `https://github.com/carlosbuja/PPD_Hipatia.git` (commit `145f016`) tras corregir el remoto `origin` de SSH a HTTPS autenticado con `gh`.
- **Estado Git / Remoto:** Rama `main` sincronizada con `origin/main` (`https://github.com/carlosbuja/PPD_Hipatia.git`), con `data/` y `.venv/` excluidos del control de versiones.
- **Checklist exacto al abrir sesión en PC-Casa:**
  1. Clonar o actualizar el repositorio: `git clone https://github.com/carlosbuja/PPD_Hipatia.git` (o `git pull --rebase` si ya existe).
  2. Copiar localmente `data/` en la raíz del repositorio desde Google Drive (fusionando los ZIPs `-001` y `-002` sin subcarpeta `Reto/`).
  3. Ejecutar `bash setup_pc.sh`, activar `source .venv/bin/activate` y comprobar `python -m practice.run_practice` (`19/19 OK`).
  4. Iniciar **Bloque 1 — Hito 1.1 (`Hipatia View`)**:
     - Perfilado y extracción de micro-snapshots `.npz` (`allow_pickle=False`) en `.oracle_snapshots/view/` (`python-profiler-oracle`).
     - Diseño de header C plano 1D (`cpp/include/`, indexación `size_t`, sin tamaños literales) con `hipatia-contract-guard` + Agente 1.
     - Implementación C++17 secuencial (`cpp/src/view/`), compilación limpia (`-O3 -Wall -Wextra -Werror` y perfil `Sanitize`), validación `19/19` y documentación en `docs/memoria/B1_portabilidad_cpp.md`.

---

## Registro Cuantitativo de Sesiones, Modelos LLM, Tokens y Errores Corregidos

> [!NOTE]
> Cuando T3 Code / Antigravity no exponga telemetría exacta de tokens en el terminal, se anota la indicación `Est. sesión / ver panel T3` evitando inventar cifras no observadas.

| Fecha | Hito / Bloque | Agente / Skill | Modelo LLM | Tokens In (est.) | Tokens Out (est.) | Errores IA / Humanos Cazados y Corregidos | Estado |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| 2026-12-02 | **B0 — Bootstrap Multiagente y Entorno** | `00_orquestador` (`hipatia-contract-guard`, `step-by-step-documenter`) | Carbon (Gemini Pro Orchestrator) | *Ver panel T3* | *Ver panel T3* | **1)** Detectada ausencia de 26 `.py` y mitad de `data/` en `Reto/` por descarga split-ZIP incompleta de Google Drive (`-001.zip` pendiente; solo `-002.zip` presente). **2)** Detectados flujos NTFS `*:Zone.Identifier` al copiar desde Windows a WSL2; limpiado en raíz y bloqueado en `.gitignore`. **3)** Detectado que `Reto/` estaba anidado bajo raíz; adaptado `setup_pc.sh` sin tocar zonas prohibidas. | Estructura + `.venv` listos; `19/19` pendiente de `-001.zip` |
| 2026-12-02 | **B0 — Consolidación Oficial y Línea Base `19/19`** | `00_orquestador`, `04_verificador_auditor`, `06_documentador` (`step-by-step-documenter`, `git-sync-gatekeeper`) | Ejecutor + Carbon (Planificador) | *Ver panel T3* | *Ver panel T3* | **1)** Detectado desajuste entre dos pares de split-ZIP de Google Drive (`105031Z` vs `123249Z`, dejando inicialmente 15 `.py` ausentes al extraer un lote distinto); resuelto extrayendo íntegramente el par completo `123249Z-1-001.zip` + `-002.zip` (`CRC None`, `300` entradas, `0` `.py` faltantes). **2)** Aplanado `Reto/` a la raíz del proyecto, unificado `.gitignore` con reglas oficiales del reto y ajustado `setup_pc.sh`. **3)** Certificados `19/19` en `isotropic` (`4,1521 s`) y `anisotropic` (`5,6307 s`). | **Fase 0 100 % Completada (`19/19 OK`)** |
| 2026-12-02 | **B0 — Relevo Multi-PC y Push GitHub** | `06_documentador`, `07_git_sync_gatekeeper` (`step-by-step-documenter`, `git-sync-gatekeeper`) | Ejecutor + Carbon (Planificador) | *Ver panel T3* | *Ver panel T3* | **1)** Detectado fallo de `origin` vía SSH (`git@github.com: Permission denied (publickey)`) al no existir clave SSH pública configurada; conmutado `origin` a HTTPS (`https://github.com/carlosbuja/PPD_Hipatia.git`) autenticado con `gh`. **2)** Auditado staging antes de subir verificando exclusión de `data/`, `.venv/`, `practice/outputs/` y `cpp/build/`, y actualizado relevo exacto Lab $\rightarrow$ Casa. | **Sincronizado en `origin/main` (listo para PC-Casa)** |
