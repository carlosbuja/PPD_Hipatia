# Bitácora de Ingeniería IA y Relevo Multi-PC — Reto Hipatia (PPD 2026/2027)

## Estado Actual y Siguiente Paso para el otro PC (Relevo Lab <-> Casa)

- **Última actualización:** 2026-12-02 (Fase 0 — Bootstrap completado y certificado en PC `DESKTOP-ER0FP09` WSL2)
- **Bloque / Hito actual:** **Fase 0 — Bootstrap, Entorno y Línea Base (`19/19` Certificada)**
- **Estado de validación (`19/19`):** **19/19 `[OK]` (`RESULTADO GLOBAL: CORRECTO`)** tanto en `isotropic` (`T_execute_models = 4,1521 s`) como en `anisotropic` (`T_execute_models = 5,6307 s`) en escala `base`, con `0` `NaN`/`Inf` en `practice/outputs/report.json`. Distribución oficial completa (`0` `.py` faltantes) aplanada en raíz.
- **Rama Git / Commit:** `main` inicializada localmente y verificada (`data/` y `.venv/` excluidos por `.gitignore`), lista para el primer `git commit` y `git push`.
- **Siguiente paso exacto al retomar (Lab o Casa):**
  1. Tras `git pull --rebase` en el PC destino, copiar `data/` localmente desde Google Drive y ejecutar `bash setup_pc.sh` para levantar `.venv`.
  2. Iniciar **Bloque 1 — Hito 1.1 (`Hipatia View`)**:
     - Activar `python-profiler-oracle` (Agente 2) para perfilar `modules/hipatia_view/` y generar micro-snapshots `.npz` (`allow_pickle=False`) en `.oracle_snapshots/view/`.
     - Activar `hipatia-contract-guard` + Agente 1 para diseñar el header C plano 1D (`cpp/include/`) de `View` sin constantes literales y con índice `size_t`.
     - Portar a C++17 secuencial (`cpp/src/view/`), compilar con `-O3 -Wall -Wextra -Werror` y `-fsanitize=address,undefined`, validar `19/19` y documentar en `docs/memoria/B1_portabilidad_cpp.md`.

---

## Registro Cuantitativo de Sesiones, Modelos LLM, Tokens y Errores Corregidos

> [!NOTE]
> Cuando T3 Code / Antigravity no exponga telemetría exacta de tokens en el terminal, se anota la indicación `Est. sesión / ver panel T3` evitando inventar cifras no observadas.

| Fecha | Hito / Bloque | Agente / Skill | Modelo LLM | Tokens In (est.) | Tokens Out (est.) | Errores IA / Humanos Cazados y Corregidos | Estado |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| 2026-12-02 | **B0 — Bootstrap Multiagente y Entorno** | `00_orquestador` (`hipatia-contract-guard`, `step-by-step-documenter`) | Carbon (Gemini Pro Orchestrator) | *Ver panel T3* | *Ver panel T3* | **1)** Detectada ausencia de 26 `.py` y mitad de `data/` en `Reto/` por descarga split-ZIP incompleta de Google Drive (`-001.zip` pendiente; solo `-002.zip` presente). **2)** Detectados flujos NTFS `*:Zone.Identifier` al copiar desde Windows a WSL2; limpiado en raíz y bloqueado en `.gitignore`. **3)** Detectado que `Reto/` estaba anidado bajo raíz; adaptado `setup_pc.sh` sin tocar zonas prohibidas. | Estructura + `.venv` listos; `19/19` pendiente de `-001.zip` |
| 2026-12-02 | **B0 — Consolidación Oficial y Línea Base `19/19`** | `00_orquestador`, `04_verificador_auditor`, `06_documentador` (`step-by-step-documenter`, `git-sync-gatekeeper`) | Ejecutor + Carbon (Planificador) | *Ver panel T3* | *Ver panel T3* | **1)** Detectado desajuste entre dos pares de split-ZIP de Google Drive (`105031Z` vs `123249Z`, dejando inicialmente 15 `.py` ausentes al extraer un lote distinto); resuelto extrayendo íntegramente el par completo `123249Z-1-001.zip` + `-002.zip` (`CRC None`, `300` entradas, `0` `.py` faltantes). **2)** Aplanado `Reto/` a la raíz del proyecto, unificado `.gitignore` con reglas oficiales del reto y ajustado `setup_pc.sh`. **3)** Certificados `19/19` en `isotropic` (`4,1521 s`) y `anisotropic` (`5,6307 s`). | **Fase 0 100 % Completada (`19/19 OK`)** |
