#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="base"
for arg in "$@"; do
  case "$arg" in
    --quick)
      MODE="quick"
      ;;
    --full)
      MODE="full"
      ;;
    -h|--help)
      cat <<'EOF'
Uso: ./check_control.sh [--quick | --full | --help]

Panel de autoevaluación para el Reto Hipatia (comprueba normas, memoria y corrector oficial):
  (sin opciones)  Modo estándar (~25 s): ejecuta los 6 controles con validación 19/19 en 'base' (iso + aniso).
  --quick         Modo rápido (~3 s): comprueba contrato, cero trampas, compilación, ASAN/UBSAN e higiene Git.
  --full          Modo completo (~2-3 min): validación 19/19 en 'base', 'medium', 'large' + 'xlarge' (19/19 si RAM >= 14 GiB, o Thermal 10/10 en equipos con menor RAM).
  -h, --help      Muestra esta ayuda.
EOF
      exit 0
      ;;
    *)
      echo "Opción no reconocida: '$arg'. Usa --help para ver las opciones disponibles." >&2
      exit 2
      ;;
  esac
done

if [[ -t 1 ]]; then
  C_GREEN='\033[0;32m'
  C_RED='\033[0;31m'
  C_YELLOW='\033[0;33m'
  C_CYAN='\033[0;36m'
  C_BOLD='\033[1m'
  C_RESET='\033[0m'
else
  C_GREEN=''
  C_RED=''
  C_YELLOW=''
  C_CYAN=''
  C_BOLD=''
  C_RESET=''
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
WARN_COUNT=0

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3 || true)"
fi

record_pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf "${C_GREEN}[OK]${C_RESET}    %s\n" "$1"
}

record_fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf "${C_RED}[FALLO]${C_RESET} %s\n" "$1"
}

record_warn() {
  WARN_COUNT=$((WARN_COUNT + 1))
  printf "${C_YELLOW}[AVISO]${C_RESET} %s\n" "$1"
}

record_skip() {
  SKIP_COUNT=$((SKIP_COUNT + 1))
  printf "${C_YELLOW}[OMITIDO]${C_RESET} %s\n" "$1"
}

printf "${C_BOLD}========================================================================${C_RESET}\n"
printf "${C_BOLD}  PANEL DE CONTROL HIPATIA (Contrato + Memoria C++ + Validador 19/19)  ${C_RESET}\n"
printf "${C_BOLD}  Modo: %-10s | Entorno: %s${C_RESET}\n" "$MODE" "$(uname -s -m)"
printf "${C_BOLD}========================================================================${C_RESET}\n\n"

# ------------------------------------------------------------------------------
# Control 1/6: Frontera legal del profesor intacta (actual + historial Git)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 1/6] Frontera legal del profesor intacta (rutas prohibidas)${C_RESET}\n"
FIXED_PATHS=(
  central_data_model/
  exports_and_plots/
  helpers/
  modules/
  practice/infrastructure/
  practice/run_practice.py
  README.md
  LICENSE
  requirements.txt
)
ROOT_COMMIT="$(git rev-list --max-parents=0 HEAD 2>/dev/null | head -n 1 || true)"
if [[ -z "$ROOT_COMMIT" ]]; then
  record_fail "No se pudo localizar el commit inicial en Git."
else
  HIST_DIFF="$(git diff --stat "$ROOT_COMMIT" -- "${FIXED_PATHS[@]}" 2>&1 || true)"
  UNTRACKED_FIXED="$(git status --porcelain -- "${FIXED_PATHS[@]}" data/ 2>&1 || true)"
  if [[ -z "$HIST_DIFF" && -z "$UNTRACKED_FIXED" ]]; then
    record_pass "0 cambios históricos ni locales en modules/, data/, practice/infrastructure/ y ficheros fijos."
  else
    record_fail "Se detectaron modificaciones o ficheros no permitidos en rutas protegidas:"
    [[ -n "$HIST_DIFF" ]] && printf "%s\n" "$HIST_DIFF"
    [[ -n "$UNTRACKED_FIXED" ]] && printf "%s\n" "$UNTRACKED_FIXED"
  fi
fi
printf "\n"

# ------------------------------------------------------------------------------
# Control 2/6: Cero trampas, cero tamaños fijos y paralelismo legal
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 2/6] Cero constantes literales, cero lecturas de referencias y paralelismo legal${C_RESET}\n"
C2_OK=1

LIT_HITS="$(grep -rnw --exclude-dir='build*' --exclude-dir='__pycache__' \
  -E '1416|2832|5664|11328|2282|4652|9362|21242|61|305|1220|3050|8760|8761' \
  cpp/ practice/student/ 2>&1 || true)"
if [[ -n "$LIT_HITS" ]]; then
  C2_OK=0
  record_fail "Detectados tamaños de problema fijados literalmente en cpp/ o practice/student/:"
  printf "%s\n" "$LIT_HITS"
fi

REF_HITS="$(grep -rn --exclude-dir='build*' --exclude-dir='__pycache__' \
  -E 'data/references|/expected|details\.npz|energy_balance\.json' \
  cpp/include/ cpp/src/ practice/student/ 2>&1 || true)"
if [[ -n "$REF_HITS" ]]; then
  C2_OK=0
  record_fail "Detectada posible lectura de referencias/expected en código del alumno:"
  printf "%s\n" "$REF_HITS"
fi

PY_PAR_HITS="$(grep -rnw --exclude-dir='__pycache__' \
  -E 'multiprocessing|concurrent\.futures|joblib|numba' \
  practice/student/ 2>&1 || true)"
if [[ -n "$PY_PAR_HITS" ]]; then
  C2_OK=0
  record_fail "Detectado paralelismo Python no permitido en practice/student/ (CPU debe usar OpenMP/MPI en C/C++):"
  printf "%s\n" "$PY_PAR_HITS"
fi

if [[ "$C2_OK" -eq 1 ]]; then
  record_pass "0 tamaños literales prohibidos, 0 lecturas de referencias y paralelismo conforme a reglas."
fi
printf "\n"

# ------------------------------------------------------------------------------
# Control 3/6: Compilación estricta C++17 (Release y Sanitize con -Werror)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 3/6] Compilación C++17 estricta (-Wall -Wextra -Werror)${C_RESET}\n"
C3_LOG="$TMP_DIR/cmake_build.log"
if (cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build cpp/build --parallel && \
    cmake -S cpp -B cpp/build-sanitize -DCMAKE_BUILD_TYPE=Sanitize && \
    cmake --build cpp/build-sanitize --parallel) >"$C3_LOG" 2>&1 && \
   [[ -f "$SCRIPT_DIR/cpp/build/libhipatia_cpp.so" ]]; then
  record_pass "Compilación Release y Sanitize limpia (0 errores, 0 warnings) -> cpp/build/libhipatia_cpp.so listo."
else
  record_fail "Fallo al compilar Release o Sanitize. Últimas líneas del log:"
  tail -n 30 "$C3_LOG" || true
fi
printf "\n"

# ------------------------------------------------------------------------------
# Control 4/6: Detectores automáticos de memoria C++ (ASAN / UBSAN / LSAN)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 4/6] Auditoría automática de memoria (ASAN / UBSAN / LSAN)${C_RESET}\n"
mapfile -t SAN_BINS < <(find "$SCRIPT_DIR/cpp/build-sanitize" -maxdepth 1 -type f -executable -name 'test_*_sanitize' | sort)
if [[ "${#SAN_BINS[@]}" -eq 0 ]]; then
  record_fail "No se encontró ningún binario cpp/build-sanitize/test_*_sanitize."
else
  C4_OK=1
  for bin in "${SAN_BINS[@]}"; do
    bname="$(basename "$bin")"
    blog="$TMP_DIR/${bname}.log"
    if OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" "$bin" >"$blog" 2>&1; then
      printf "        - %s: 0 fugas / 0 errores de memoria\n" "$bname"
    else
      C4_OK=0
      record_fail "Fallo en $bname (fuga de memoria, acceso ilegal o error numérico):"
      tail -n 30 "$blog" || true
    fi
  done
  if [[ "$C4_OK" -eq 1 ]]; then
    record_pass "Todos los tests de memoria (${#SAN_BINS[@]}) superados sin fugas ni accesos inválidos."
  fi
fi
printf "\n"

# ------------------------------------------------------------------------------
# Control 5/6: Corrector oficial del profesor (19/19 checks y 0 NaN/Inf)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 5/6] Corrector oficial del profesor (practice.run_practice -> 19/19 checks)${C_RESET}\n"
if [[ "$MODE" == "quick" ]]; then
  record_skip "Validación anual 19/19 omitida en modo --quick (ejecuta './check_control.sh' para verificarla)."
elif [[ -z "$PYTHON_BIN" ]]; then
  record_fail "No se encontró intérprete Python (.venv/bin/python ni python3)."
else
  if [[ "$MODE" == "full" ]]; then
    SIZES_TO_RUN=(base medium large)
  else
    SIZES_TO_RUN=(base)
  fi

  C5_OK=1
  run_official_case() {
    local sz="$1"
    local sky="$2"
    local rlog="$TMP_DIR/run_${sz}_${sky}.log"
    local t0 t1 elapsed summary
    t0="$("$PYTHON_BIN" -c 'import time; print(time.perf_counter())')"
    if OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" "$PYTHON_BIN" -m practice.run_practice --sky-model "$sky" --problem-size "$sz" >"$rlog" 2>&1; then
      t1="$("$PYTHON_BIN" -c 'import time; print(time.perf_counter())')"
      summary="$("$PYTHON_BIN" - "$SCRIPT_DIR/practice/outputs/report.json" "$t0" "$t1" <<'PYEOF'
import json, sys

def reject_nonfinite(tok):
  raise ValueError(f'Valor JSON no finito detectado: {tok}')

report_path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
with open(report_path, 'r', encoding='utf-8') as f:
  data = json.load(f, parse_constant=reject_nonfinite)

checks = data.get('checks', [])
passed = bool(data.get('passed')) and len(checks) == 19 and all(c.get('passed') for c in checks)
err_by_branch = {'geometry': 0.0, 'radiation': 0.0, 'thermal': 0.0}
for c in checks:
  branch = c['name'].split('.', 1)[0]
  err = c.get('maximum_absolute_error')
  if branch in err_by_branch and err is not None:
    err_by_branch[branch] = max(err_by_branch[branch], float(err))

if not passed:
  failed = [c['name'] for c in checks if not c.get('passed')]
  print(f'FAIL:{len(checks)}:failed={failed}')
  sys.exit(1)

print(
  f"OK:{len(checks)}/19|wall={t1 - t0:.2f}s|"
  f"err_view={err_by_branch['geometry']:.2e}|"
  f"err_rad={err_by_branch['radiation']:.2e}|"
  f"err_th={err_by_branch['thermal']:.2e}"
)
PYEOF
)"
      if [[ "$?" -eq 0 ]]; then
        printf "        - %-6s / %-11s -> %s\n" "$sz" "$sky" "$summary"
      else
        C5_OK=0
        record_fail "report.json inválido o incompleto en $sz/$sky: $summary"
      fi
    else
      C5_OK=0
      record_fail "practice.run_practice falló en $sz/$sky. Últimas líneas del log:"
      tail -n 30 "$rlog" || true
    fi
  }

  for sz in "${SIZES_TO_RUN[@]}"; do
    for sky in isotropic anisotropic; do
      run_official_case "$sz" "$sky"
    done
  done

  if [[ "$MODE" == "full" ]]; then
    MEM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
    # 14 GiB = 14 * 1024 * 1024 = 14680064 KiB
    if [[ "$MEM_KB" -ge 14680064 ]]; then
      for sky in isotropic anisotropic; do
        run_official_case xlarge "$sky"
      done
    else
      MEM_GIB="$("$PYTHON_BIN" -c "print(f'{${MEM_KB}/1048576:.1f}')")"
      printf "        - RAM total detectada (%s GiB < 14 GiB): validando Thermal xlarge (10/10 oficial) evitando OOM de View+Rad...\n" "$MEM_GIB"
      XL_LOG="$TMP_DIR/xlarge_thermal.log"
      if OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" "$PYTHON_BIN" - "$SCRIPT_DIR" <<'PYEOF' >"$XL_LOG" 2>&1
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from practice.infrastructure.contracts import ThermalInput
from practice.infrastructure.data_io import load_coupling_inputs
from practice.infrastructure.input_loader import DEFAULT_THERMAL_ROOT, PROBLEM_SIZES, _scale_thermal_inputs
from practice.infrastructure.validation import DEFAULT_THERMAL_REFERENCE, _validate_thermal
from practice.student.thermal_model import run_thermal_model

factor = PROBLEM_SIZES['xlarge']['thermal_factor']
for sky in ('isotropic', 'anisotropic'):
  arrays, meta = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / sky / 'input', verify=True)
  sa, sm = _scale_thermal_inputs(arrays, meta, factor)
  out = run_thermal_model(ThermalInput(arrays=sa, metadata=sm)).arrays
  checks = _validate_thermal(out, Path(DEFAULT_THERMAL_REFERENCE) / sky / 'expected', problem_size='xlarge')
  assert len(checks) == 10 and all(c.passed for c in checks), (sky, checks)
  max_err = max((c.maximum_absolute_error or 0.0) for c in checks)
  print(f'        - xlarge / {sky:11s} (Thermal) -> OK:10/10|max_err={max_err:.2e}')
PYEOF
      then
        cat "$XL_LOG"
      else
        C5_OK=0
        record_fail "Fallo en validación Thermal xlarge:"
        tail -n 30 "$XL_LOG" || true
      fi
    fi
  fi

  if [[ "$C5_OK" -eq 1 ]]; then
    record_pass "Validador oficial superado al 100 % (19/19 checks y 0 valores NaN/Inf)."
  fi
fi
printf "\n"

# ------------------------------------------------------------------------------
# Control 6/6: Higiene de entrega en Git y límites de GitHub (< 50 MB)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 6/6] Higiene de repositorio Git y exclusión de ficheros pesados${C_RESET}\n"
C6_OK=1

if ! (git check-ignore -q data/ 2>/dev/null || grep -qx 'data/' .gitignore 2>/dev/null); then
  C6_OK=0
  record_fail "La carpeta data/ no está protegida en .gitignore (contiene ficheros >600 MB)."
fi

BAD_GIT_FILES="$("$PYTHON_BIN" - <<'PYEOF'
import os, subprocess

tracked = subprocess.check_output(['git', 'ls-files']).decode().splitlines()
staged = subprocess.check_output(['git', 'diff', '--cached', '--name-only']).decode().splitlines()
untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard']).decode().splitlines()

forbidden_prefixes = ('data/', '.venv/', 'cpp/build', '.oracle_snapshots/', 'practice/outputs/')
forbidden_suffixes = ('.so', '.o', '.a', ':Zone.Identifier')

bad = []
for f in sorted(set(tracked + staged)):
  if f.startswith(forbidden_prefixes) or f.endswith(forbidden_suffixes):
    bad.append(f'PROHIBIDO_EN_GIT:{f}')
  elif os.path.exists(f) and os.path.getsize(f) > 50 * 1024 * 1024:
    bad.append(f'MAYOR_50MB:{f}')

for f in sorted(set(untracked)):
  if os.path.exists(f) and os.path.getsize(f) > 50 * 1024 * 1024:
    bad.append(f'UNTRACKED_MAYOR_50MB:{f}')

print('\n'.join(bad))
PYEOF
)"

if [[ -n "$BAD_GIT_FILES" ]]; then
  C6_OK=0
  record_fail "Detectados artefactos binarios, carpetas prohibidas o ficheros > 50 MB en Git:"
  printf "%s\n" "$BAD_GIT_FILES"
else
  record_pass "Repositorio limpio: sin .so/build/data/snapshots en Git y todos los archivos < 50 MB."
fi

DIRTY_FILES="$(git status --short 2>/dev/null || true)"
if [[ -n "$DIRTY_FILES" ]]; then
  record_warn "Hay cambios locales sin subir en el árbol de trabajo (es normal mientras desarrollas)."
fi
printf "\n"

# ------------------------------------------------------------------------------
# Resumen final
# ------------------------------------------------------------------------------
printf "${C_BOLD}========================================================================${C_RESET}\n"
printf "${C_BOLD}  RESUMEN: %d OK | %d FALLOS | %d OMITIDOS | %d AVISOS${C_RESET}\n" \
  "$PASS_COUNT" "$FAIL_COUNT" "$SKIP_COUNT" "$WARN_COUNT"
if [[ "$FAIL_COUNT" -eq 0 ]]; then
  printf "${C_GREEN}${C_BOLD}  VEREDICTO: TODO EN ORDEN PARA SEGUIR O SUBIR A GITHUB${C_RESET}\n"
  printf "${C_BOLD}========================================================================${C_RESET}\n"
  exit 0
else
  printf "${C_RED}${C_BOLD}  VEREDICTO: REVISAR LOS FALLOS ANTES DE CONTINUAR O SUBIR${C_RESET}\n"
  printf "${C_BOLD}========================================================================${C_RESET}\n"
  exit 1
fi
