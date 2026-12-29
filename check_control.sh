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

Panel de autoevaluación para el Reto Hipatia (8 controles: contrato, memoria C++, OpenMP B2, MPI+OpenMP B3 y corrector oficial):
  (sin opciones)  Modo estándar (~45 s): ejecuta los 8 controles con verificación OpenMP B2, MPI+OpenMP B3 y validación 19/19 en 'base' (iso + aniso).
  --quick         Modo rápido (~3 s): comprueba contrato, cero trampas, compilación, ASAN/UBSAN, auditoría estática/binaria OpenMP+MPI e higiene Git.
  --full          Modo completo (~4 min): añade paridad 1T en base/aniso, speedup OpenMP en 'large', MPI+OpenMP B3 y validación 19/19 en 'base', 'medium', 'large' + 'xlarge' (si RAM >= 14 GiB).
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
printf "${C_BOLD}  PANEL DE CONTROL HIPATIA (Contrato + Mem + OMP B2 + MPI B3 + 19/19)  ${C_RESET}\n"
printf "${C_BOLD}  Modo: %-10s | Entorno: %s${C_RESET}\n" "$MODE" "$(uname -s -m)"
printf "${C_BOLD}========================================================================${C_RESET}\n\n"

# ------------------------------------------------------------------------------
# Control 1/8: Frontera legal del profesor intacta (actual + historial Git)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 1/8] Frontera legal del profesor intacta (rutas prohibidas)${C_RESET}\n"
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
# Control 2/8: Cero trampas, cero tamaños fijos y paralelismo legal
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 2/8] Cero constantes literales, cero lecturas de referencias y paralelismo legal${C_RESET}\n"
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
# Control 3/8: Compilación estricta C++17 (Release y Sanitize con -Werror)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 3/8] Compilación C++17 estricta (-Wall -Wextra -Werror)${C_RESET}\n"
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
# Control 4/8: Detectores automáticos de memoria C++ (ASAN / UBSAN / LSAN)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 4/8] Auditoría automática de memoria (ASAN / UBSAN / LSAN)${C_RESET}\n"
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
# Control 5/8: Paralelización OpenMP (Bloque 2: enlace, determinismo, umbral y speedup)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 5/8] Control de paralelización OpenMP (Bloque 2)${C_RESET}\n"
LIB_SO="$SCRIPT_DIR/cpp/build/libhipatia_cpp.so"
C5_OMP_OK=1

if [[ ! -f "$LIB_SO" ]]; then
  C5_OMP_OK=0
  record_fail "B2.1: No existe $LIB_SO para auditar símbolos OpenMP."
else
  LDD_OUT="$(ldd "$LIB_SO" 2>&1 || true)"
  NM_OUT="$(nm -D "$LIB_SO" 2>&1 || true)"
  if ! grep -q 'libgomp' <<<"$LDD_OUT" || \
     ! grep -q 'GOMP_parallel' <<<"$NM_OUT" || \
     ! grep -q 'omp_get_max_threads' <<<"$NM_OUT"; then
    C5_OMP_OK=0
    record_fail "B2.1: libhipatia_cpp.so no enlaza libgomp o no exporta llamadas GOMP_parallel/omp_get_max_threads."
  fi
fi

if ! grep -q 'schedule(static' cpp/src/view/hipatia_view.cpp || \
   ! grep -q 'schedule(dynamic' cpp/src/view/hipatia_view.cpp || \
   ! grep -q 'schedule(guided' cpp/src/view/hipatia_view.cpp; then
  C5_OMP_OK=0
  record_fail "B2.1: Faltan las tres políticas schedule(static/dynamic/guided) en cpp/src/view/hipatia_view.cpp."
fi

if ! grep -q 'openblas_set_num_threads(1)' cpp/src/rad/hipatia_rad.cpp; then
  C5_OMP_OK=0
  record_fail "B2.1: Falta control explícito openblas_set_num_threads(1) en cpp/src/rad/hipatia_rad.cpp."
fi

if ! grep -q 'spatial_threshold' cpp/src/thermal/hipatia_thermal.cpp; then
  C5_OMP_OK=0
  record_fail "B2.1: Falta guarda spatial_threshold en cpp/src/thermal/hipatia_thermal.cpp."
fi

if [[ -n "$PYTHON_BIN" ]]; then
  if ! "$PYTHON_BIN" - "$SCRIPT_DIR/cpp/src/thermal/hipatia_thermal.cpp" <<'PYEOF'
import re, sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text(encoding='utf-8').splitlines()
step_lines = [i for i, l in enumerate(lines) if 'for (size_t step = 0; step < t_steps' in l]
if not step_lines:
  print('No se localizó el bucle temporal t_steps en hipatia_thermal.cpp.')
  sys.exit(1)

for idx in step_lines:
  ctx = [lines[j].strip() for j in range(max(0, idx - 5), idx) if lines[j].strip() and lines[j].strip() not in ('{', '}')]
  for prev in ctx[-3:]:
    if re.search(r'#\s*pragma\s+omp\b', prev):
      print(f'Bucle temporal en línea {idx + 1} precedido por pragma OpenMP ilegal: {prev}')
      sys.exit(1)
PYEOF
  then
    C5_OMP_OK=0
    record_fail "B2.1: Violación de dependencia temporal en Thermal (#pragma omp detectado sobre bucle step)."
  fi
fi

if [[ "$C5_OMP_OK" -eq 1 ]]; then
  printf "        - B2.1 Auditoría binaria y estática OpenMP: libgomp + GOMP_parallel + schedule(static/dynamic/guided) + OpenBLAS 1T + Thermal espacial [OK]\n"
fi

if [[ "$MODE" == "quick" ]]; then
  if [[ "$C5_OMP_OK" -eq 1 ]]; then
    record_pass "B2.1 verificado (B2.2–B2.4 omitidos en --quick; ejecuta './check_control.sh' para control multihilo completo)."
  fi
elif [[ -z "$PYTHON_BIN" ]]; then
  C5_OMP_OK=0
  record_fail "No se encontró intérprete Python para ejecutar las verificaciones dinámicas B2.2–B2.4."
elif [[ "$C5_OMP_OK" -eq 1 ]]; then
  B2_LOG="$TMP_DIR/b2_parallel_check.log"
  if OPENBLAS_NUM_THREADS=1 "$PYTHON_BIN" - "$SCRIPT_DIR" "$MODE" <<'PYEOF' >"$B2_LOG" 2>&1
import ctypes
from dataclasses import replace
import gc
from pathlib import Path
import statistics
import sys
import time

import numpy as np

root = Path(sys.argv[1])
mode = sys.argv[2]
sys.path.insert(0, str(root))

from practice.infrastructure.contracts import ThermalInput
from practice.infrastructure.data_io import load_coupling_inputs
from practice.infrastructure.input_loader import (
  DEFAULT_THERMAL_ROOT,
  PROBLEM_SIZES,
  _scale_thermal_inputs,
  load_practice_inputs,
)
from practice.student import geometry_model, radiation_model, thermal_model


def collect_cells(district):
  cells = []
  for surf in district.urban_surfaces:
    cells.extend(surf.cells or [])
  return cells


def clear_view(district, cells):
  district.patches_data = None
  district.urban_surfaces_view_factors = None
  if hasattr(district, '_hipatia_flat_view'):
    delattr(district, '_hipatia_flat_view')
  for c in cells:
    c.viewed_surfaces = None
    c.transmissivity_patches = None
    c.weights_sky_patches = None


def clear_rad(cells):
  for c in cells:
    c.beam_irradiance.clear()
    c.diffuse_irradiance.clear()
    c.reflected_irradiance.clear()
    c.global_irradiance.clear()
    c.unoccluded_beam_irradiance = None
    c.unoccluded_diffuse_irradiance = None
    c.unoccluded_reflected_irradiance = None
    c.radiation_metrics = {}


lib = ctypes.CDLL(str(root / 'cpp' / 'build' / 'libhipatia_cpp.so'))
lib.hipatia_omp_max_threads.argtypes = []
lib.hipatia_omp_max_threads.restype = ctypes.c_int
lib.hipatia_detect_physical_cores.argtypes = []
lib.hipatia_detect_physical_cores.restype = ctypes.c_int

nt = int(lib.hipatia_omp_max_threads())
phys = int(lib.hipatia_detect_physical_cores())
print(f'        - Topología OpenMP detectada: {nt} hilos lógicos | {phys} núcleos físicos | OPENBLAS_NUM_THREADS=1')
if nt < 2:
  print('ERROR: hipatia_omp_max_threads() devolvió < 2; OpenMP no activo.')
  sys.exit(1)

# ── B2.2: Invarianza 1T vs NT y repetibilidad exacta NT_A == NT_B ─────────────
inp_base = load_practice_inputs(sky_model='anisotropic', problem_size='base')
dist_b = inp_base.geometry_radiation.district
gcfg_b = replace(inp_base.geometry_radiation.geometry, verbose=False, save_outputs=False)
rcfg_b = replace(inp_base.geometry_radiation.radiation, verbose=False, save_outputs=False)
cells_b = collect_cells(dist_b)

geometry_model._run_geometry_native(dist_b, gcfg_b, num_threads=1, omp_schedule=1, omp_chunk_size=0)
fv1 = dist_b._hipatia_flat_view
v_ref = {
  'sw': fv1['is_shared_wall'].copy(),
  'lbl': fv1['viewed_labels'].copy(),
  'tau': fv1['transmissivity_patches'].copy(),
  'vf': fv1['view_factors'].copy(),
  'w': fv1['weights_sky_patches'].copy(),
}

for sname, sched_id, chunk in (('static', 1, 0), ('dynamic,16', 2, 16), ('guided,1', 3, 1)):
  clear_view(dist_b, cells_b)
  geometry_model._run_geometry_native(dist_b, gcfg_b, num_threads=nt, omp_schedule=sched_id, omp_chunk_size=chunk)
  fv_n = dist_b._hipatia_flat_view
  sw_diff = int(np.sum(fv_n['is_shared_wall'] != v_ref['sw']))
  lbl_diff = int(np.sum(fv_n['viewed_labels'] != v_ref['lbl']))
  tau_diff = float(np.max(np.abs(fv_n['transmissivity_patches'].astype(np.float64) - v_ref['tau'].astype(np.float64))))
  vf_diff = float(np.max(np.abs(fv_n['view_factors'].astype(np.float64) - v_ref['vf'].astype(np.float64))))
  w_diff = float(np.max(np.abs(fv_n['weights_sky_patches'] - v_ref['w'])))
  if sw_diff or lbl_diff or tau_diff > 0.0 or vf_diff > 0.0 or w_diff > 0.0:
    print(f'ERROR B2.2 View ({sname}): sw={sw_diff}, lbl={lbl_diff}, tau={tau_diff}, vf={vf_diff}, w={w_diff}')
    sys.exit(1)

# Leave dynamic,16 geometry output on dist_b for Rad B2.2
def snap_rad(district, cells):
  return {
    'beam': np.vstack([c.beam_irradiance['hour'] for c in cells]).copy(),
    'diff': np.vstack([c.diffuse_irradiance['hour'] for c in cells]).copy(),
    'refl': np.vstack([c.reflected_irradiance['hour'] for c in cells]).copy(),
    'glob': np.vstack([c.global_irradiance['hour'] for c in cells]).copy(),
    'eb': float(district.energy_balance),
  }

clear_rad(cells_b)
radiation_model._run_radiation_native(dist_b, rcfg_b, num_threads=1)
r_1t = snap_rad(dist_b, cells_b)

clear_rad(cells_b)
radiation_model._run_radiation_native(dist_b, rcfg_b, num_threads=nt)
r_nta = snap_rad(dist_b, cells_b)

clear_rad(cells_b)
radiation_model._run_radiation_native(dist_b, rcfg_b, num_threads=nt)
r_ntb = snap_rad(dist_b, cells_b)

rad_1t_nt_max = 0.0
rad_rep_max = 0.0
for k in ('beam', 'diff', 'refl', 'glob'):
  d1 = float(np.max(np.abs(r_1t[k].astype(np.float64) - r_nta[k].astype(np.float64))))
  dr = float(np.max(np.abs(r_nta[k].astype(np.float64) - r_ntb[k].astype(np.float64))))
  rad_1t_nt_max = max(rad_1t_nt_max, d1)
  rad_rep_max = max(rad_rep_max, dr)
eb_rep_diff = abs(r_nta['eb'] - r_ntb['eb'])
rad_rep_max = max(rad_rep_max, eb_rep_diff)
if rad_1t_nt_max > 1e-5 or rad_rep_max > 0.0:
  print(f'ERROR B2.2 Rad: max_1T_vs_NT={rad_1t_nt_max:.3e}, rep_diff={rad_rep_max:.3e}')
  sys.exit(1)

clear_view(dist_b, cells_b)
clear_rad(cells_b)
del inp_base, dist_b, cells_b, v_ref, r_1t, r_nta, r_ntb
gc.collect()

# Thermal B2.2 (medium, N_th >= 256)
arr_th_b, meta_th_b = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / 'isotropic' / 'input', verify=True)
arr_th_m, meta_th_m = _scale_thermal_inputs(arr_th_b, meta_th_b, PROBLEM_SIZES['medium']['thermal_factor'])
th_m = ThermalInput(arrays=arr_th_m, metadata=meta_th_m)

t_1t = thermal_model._run_thermal_native(th_m, num_threads=1).arrays
t_nta = thermal_model._run_thermal_native(th_m, num_threads=nt).arrays
t_ntb = thermal_model._run_thermal_native(th_m, num_threads=nt).arrays

th_1t_nt_max = 0.0
th_rep_max = 0.0
for k in (
  'surface_temperature_indoor',
  'surface_temperature_outdoor',
  'surface_heat_flux_indoor',
  'surface_heat_flux_outdoor',
  'surface_radiant_heat_flux',
  'surface_long_radiant_heat_flux',
  'surface_radiosity',
):
  d1 = float(np.max(np.abs(t_1t[k] - t_nta[k])))
  dr = float(np.max(np.abs(t_nta[k] - t_ntb[k])))
  th_1t_nt_max = max(th_1t_nt_max, d1)
  th_rep_max = max(th_rep_max, dr)
it_diff = int(np.max(np.abs(t_1t['number_iterations'] - t_nta['number_iterations'])))
ci_diff = int(np.sum(t_1t['convergence_indoor'] != t_nta['convergence_indoor']))
co_diff = int(np.sum(t_1t['convergence_outdoor'] != t_nta['convergence_outdoor']))
if th_1t_nt_max > 1e-11 or th_rep_max > 0.0 or it_diff > 0 or ci_diff > 0 or co_diff > 0:
  print(f'ERROR B2.2 Thermal: max_1T_vs_NT={th_1t_nt_max:.3e}, rep={th_rep_max:.3e}, it={it_diff}, conv={ci_diff}/{co_diff}')
  sys.exit(1)

del arr_th_m, th_m, t_1t, t_nta, t_ntb
gc.collect()
print(
  f'        - B2.2 Invarianza 1T vs {nt}T y repetibilidad {nt}T_A=={nt}T_B: '
  f'View(3 pol.) diff=0.0 | Rad(aniso) 1T-NT={rad_1t_nt_max:.2e}, rep={rad_rep_max:.1e} | '
  f'Thermal(medium) 1T-NT={th_1t_nt_max:.2e}, rep={th_rep_max:.1e}'
)

# ── B2.3: Control del umbral espacial condicional en Thermal ──────────────────
def bench_thermal_proc(th_in, req_threads):
  thermal_model._run_thermal_native(th_in, num_threads=req_threads)  # warmup
  vals = []
  for _ in range(3):
    thermal_model._run_thermal_native(th_in, num_threads=req_threads)
    vals.append(float(thermal_model.LAST_THERMAL_TIMINGS['T_proc_cpp_s']))
  return statistics.median(vals)

th_b = ThermalInput(arrays=arr_th_b, metadata=meta_th_b)
th_b_1t = bench_thermal_proc(th_b, 1)
th_b_auto = bench_thermal_proc(th_b, 0)
if th_b_auto > 1.35 * th_b_1t:
  print(f'ERROR B2.3 Thermal base degradado en AUTO: 1T={th_b_1t:.4f}s vs AUTO={th_b_auto:.4f}s')
  sys.exit(1)

arr_th_l, meta_th_l = _scale_thermal_inputs(arr_th_b, meta_th_b, PROBLEM_SIZES['large']['thermal_factor'])
th_l = ThermalInput(arrays=arr_th_l, metadata=meta_th_l)
th_l_1t = bench_thermal_proc(th_l, 1)
th_l_auto = bench_thermal_proc(th_l, 0)
s_th_auto = th_l_1t / th_l_auto if th_l_auto > 0 else 0.0
if phys >= 4 and s_th_auto < 1.30:
  print(f'ERROR B2.3 Thermal large AUTO sin aceleración esperada: S={s_th_auto:.2f}x (1T={th_l_1t:.4f}s, AUTO={th_l_auto:.4f}s)')
  sys.exit(1)

del arr_th_b, arr_th_l, th_b, th_l
gc.collect()
print(
  f'        - B2.3 Umbral espacial Thermal: base(AUTO/1T)={th_b_auto/th_b_1t:.2f} ({th_b_auto:.4f}s/{th_b_1t:.4f}s) | '
  f'large(1T/AUTO)={s_th_auto:.2f}x ({th_l_1t:.4f}s->{th_l_auto:.4f}s)'
)

# ── B2.4: Speedup paralelo real T_PROC sin sobresuscripción ───────────────────
if nt >= 4:
  sz_sp = 'large' if mode == 'full' else 'medium'
  inp_sp = load_practice_inputs(sky_model='anisotropic', problem_size=sz_sp)
  dist_sp = inp_sp.geometry_radiation.district
  gcfg_sp = replace(inp_sp.geometry_radiation.geometry, verbose=False, save_outputs=False)
  rcfg_sp = replace(inp_sp.geometry_radiation.radiation, verbose=False, save_outputs=False)
  cells_sp = collect_cells(dist_sp)

  def bench_view_proc(req_threads):
    clear_view(dist_sp, cells_sp)
    geometry_model._run_geometry_native(dist_sp, gcfg_sp, num_threads=req_threads, omp_schedule=2, omp_chunk_size=16)
    vals = []
    for _ in range(3):
      clear_view(dist_sp, cells_sp)
      geometry_model._run_geometry_native(dist_sp, gcfg_sp, num_threads=req_threads, omp_schedule=2, omp_chunk_size=16)
      vals.append(float(geometry_model.LAST_VIEW_TIMINGS['T_proc_cpp_s']))
    return statistics.median(vals)

  v_1t = bench_view_proc(1)
  v_nt = bench_view_proc(nt)
  s_view = v_1t / v_nt if v_nt > 0 else 0.0

  def bench_rad_proc(req_threads):
    clear_rad(cells_sp)
    radiation_model._run_radiation_native(dist_sp, rcfg_sp, num_threads=req_threads)
    vals = []
    for _ in range(3):
      clear_rad(cells_sp)
      radiation_model._run_radiation_native(dist_sp, rcfg_sp, num_threads=req_threads)
      vals.append(float(radiation_model.LAST_RAD_TIMINGS['T_proc_cpp_s']))
    return statistics.median(vals)

  rad_1t = bench_rad_proc(1)
  rad_nt = bench_rad_proc(nt)
  s_rad = rad_1t / rad_nt if rad_nt > 0 else 0.0

  clear_view(dist_sp, cells_sp)
  clear_rad(cells_sp)
  del inp_sp, dist_sp, cells_sp
  gc.collect()

  print(
    f'        - B2.4 Speedup T_PROC ({sz_sp}, 1T vs {nt}T): '
    f'View={s_view:.2f}x ({v_1t:.3f}s->{v_nt:.3f}s) | '
    f'Rad(aniso)={s_rad:.2f}x ({rad_1t:.3f}s->{rad_nt:.3f}s) | '
    f'Thermal(large AUTO)={s_th_auto:.2f}x'
  )
  if s_view < 2.0 or s_rad < 1.8 or (phys >= 4 and s_th_auto < 1.3):
    print(f'ERROR B2.4 Speedup insuficiente: View={s_view:.2f}x (>=2.0), Rad={s_rad:.2f}x (>=1.8), Thermal={s_th_auto:.2f}x (>=1.3)')
    sys.exit(1)
PYEOF
  then
    cat "$B2_LOG"
    record_pass "Control OpenMP B2 superado (enlace real, invarianza/repetibilidad sin data races, umbral y speedup)."
  else
    cat "$B2_LOG"
    record_fail "Fallo en la verificación dinámica de paralelización OpenMP B2."
  fi
fi
printf "\n"

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# Control 6/8: Orquestación híbrida MPI + OpenMP (Bloque 3)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 6/8] Control de orquestación híbrida MPI + OpenMP (Bloque 3)${C_RESET}\n"
C6_MPI_OK=1

if [[ ! -f "$LIB_SO" ]]; then
  C6_MPI_OK=0
  record_fail "B3.1: No existe $LIB_SO para auditar símbolos MPI."
else
  LDD_MPI="$(ldd "$LIB_SO" 2>&1 || true)"
  NM_MPI="$(nm -D "$LIB_SO" 2>&1 || true)"
  if ! grep -q 'libmpi' <<<"$LDD_MPI"; then
    C6_MPI_OK=0
    record_fail "B3.1: libhipatia_cpp.so no enlaza libmpi."
  fi
  for sym in hipatia_view_run_mpi hipatia_rad_run_mpi hipatia_thermal_sync_mpi hipatia_mpi_thread_budget hipatia_mpi_abort; do
    if ! grep -qw "$sym" <<<"$NM_MPI"; then
      C6_MPI_OK=0
      record_fail "B3.1: Falta símbolo exportado '$sym' en libhipatia_cpp.so."
    fi
  done
fi

for pat in RTLD_GLOBAL flock _configure_mpi_process_affinity; do
  if ! grep -q "$pat" practice/student/geometry_model.py; then
    C6_MPI_OK=0
    record_fail "B3.1: Falta '$pat' en practice/student/geometry_model.py."
  fi
done

for pat in LAST_MPI_TIMINGS hipatia_mpi_abort; do
  if ! grep -q "$pat" practice/student/execution.py; then
    C6_MPI_OK=0
    record_fail "B3.1: Falta '$pat' en practice/student/execution.py."
  fi
done

if [[ "$C6_MPI_OK" -eq 1 ]]; then
  printf "        - B3.1 Auditoría binaria y estática MPI+OpenMP: libmpi + 5 símbolos ABI + RTLD_GLOBAL/flock/afinidad + abort [OK]\n"
fi

if [[ "$MODE" == "quick" ]]; then
  if [[ "$C6_MPI_OK" -eq 1 ]]; then
    record_pass "B3.1 verificado (B3.2 omitido en --quick; ejecuta './check_control.sh' para control MPI dinámico)."
  fi
elif ! command -v mpirun >/dev/null 2>&1; then
  C6_MPI_OK=0
  record_fail "B3.2: No se encontró 'mpirun' en PATH."
elif [[ -z "$PYTHON_BIN" ]]; then
  C6_MPI_OK=0
  record_fail "B3.2: No se encontró intérprete Python para ejecutar pruebas MPI."
elif [[ "$C6_MPI_OK" -eq 1 ]]; then
  parse_mpi_report() {
    local rlabel="$1"
    "$PYTHON_BIN" - "$SCRIPT_DIR/practice/outputs/report.json" "$rlabel" <<'PYEOF'
import json, sys

def reject_nonfinite(tok):
  raise ValueError(f'Valor JSON no finito detectado: {tok}')

with open(sys.argv[1], 'r', encoding='utf-8') as f:
  data = json.load(f, parse_constant=reject_nonfinite)
checks = data.get('checks', [])
passed = bool(data.get('passed')) and len(checks) == 19 and all(c.get('passed') for c in checks)
if not passed:
  failed = [c['name'] for c in checks if not c.get('passed')]
  print(f'FAIL:{sys.argv[2]}:{len(checks)}:failed={failed}')
  sys.exit(1)
print(f'OK:{len(checks)}/19')
PYEOF
  }

  B3_PIPELINED_LOG="$TMP_DIR/b3_pipelined_np2.log"
  if timeout 60s env OPENBLAS_NUM_THREADS=1 mpirun -np 2 "$PYTHON_BIN" -m practice.run_practice --sky-model anisotropic --problem-size base >"$B3_PIPELINED_LOG" 2>&1; then
    P_SUM="$(parse_mpi_report "pipelined_np2" 2>&1 || true)"
    if [[ "$P_SUM" == OK:* ]]; then
      printf "        - B3.2a pipelined  (mpirun -np 2, base/anisotropic) -> %s\n" "$P_SUM"
    else
      C6_MPI_OK=0
      record_fail "B3.2a report.json inválido en pipelined (-np 2): $P_SUM"
    fi
  else
    C6_MPI_OK=0
    record_fail "B3.2a fallo o timeout en pipelined (mpirun -np 2). Últimas líneas:"
    tail -n 30 "$B3_PIPELINED_LOG" || true
  fi

  B3_DAG_LOG="$TMP_DIR/b3_dag_split_np3.log"
  if timeout 60s env HIPATIA_MPI_STRATEGY=dag_split OPENBLAS_NUM_THREADS=1 mpirun -np 3 "$PYTHON_BIN" -m practice.run_practice --sky-model anisotropic --problem-size base >"$B3_DAG_LOG" 2>&1; then
    D_SUM="$(parse_mpi_report "dag_split_np3" 2>&1 || true)"
    if [[ "$D_SUM" == OK:* ]]; then
      printf "        - B3.2b dag_split  (mpirun -np 3, base/anisotropic) -> %s\n" "$D_SUM"
    else
      C6_MPI_OK=0
      record_fail "B3.2b report.json inválido en dag_split (-np 3): $D_SUM"
    fi
  else
    C6_MPI_OK=0
    record_fail "B3.2b fallo o timeout en dag_split (mpirun -np 3). Últimas líneas:"
    tail -n 30 "$B3_DAG_LOG" || true
  fi

  B3_PAR_SCRIPT="$TMP_DIR/b3_parity_np3.py"
  cat >"$B3_PAR_SCRIPT" <<'PYEOF'
import os
from pathlib import Path
import sys
import traceback

import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root))

from practice.infrastructure.input_loader import load_practice_inputs
from practice.student import execution, geometry_model, radiation_model, thermal_model


def collect_cells(district):
  cells = []
  for surf in district.urban_surfaces:
    cells.extend(surf.cells or [])
  return cells


def snapshot_rad(district, cells):
  return {
    'beam': np.vstack([c.beam_irradiance['hour'] for c in cells]).copy(),
    'diff': np.vstack([c.diffuse_irradiance['hour'] for c in cells]).copy(),
    'refl': np.vstack([c.reflected_irradiance['hour'] for c in cells]).copy(),
    'glob': np.vstack([c.global_irradiance['hour'] for c in cells]).copy(),
    'eb': float(district.energy_balance),
  }


def clear_view_and_rad(district, cells):
  district.patches_data = None
  district.urban_surfaces_view_factors = None
  if hasattr(district, '_hipatia_flat_view'):
    delattr(district, '_hipatia_flat_view')
  for c in cells:
    c.viewed_surfaces = None
    c.transmissivity_patches = None
    c.weights_sky_patches = None
    c.beam_irradiance.clear()
    c.diffuse_irradiance.clear()
    c.reflected_irradiance.clear()
    c.global_irradiance.clear()
    c.unoccluded_beam_irradiance = None
    c.unoccluded_diffuse_irradiance = None
    c.unoccluded_reflected_irradiance = None
    c.radiation_metrics = {}


inputs = load_practice_inputs(sky_model='anisotropic', problem_size='base')
res_mpi = execution.execute_models(inputs)
tinfo = dict(execution.LAST_MPI_TIMINGS)

world_rank = int(tinfo.get('world_rank', -1))
local_size = int(tinfo.get('local_size', 1))
omp_thr = int(tinfo.get('omp_threads_per_rank', 1))
n_cpu = os.cpu_count() or 1

if local_size * omp_thr > n_cpu:
  print(f'ERROR B3.2c oversubscription: rank={world_rank}, local_size={local_size}, omp_threads={omp_thr}, cpu_count={n_cpu}')
  execution._MPI_ABORTED = True
  try:
    geometry_model._get_lib().hipatia_mpi_abort(1)
  except Exception:
    pass
  sys.exit(1)

if world_rank == 0:
  try:
    for mod_name in ('view', 'rad', 'thermal'):
      mt = tinfo.get(mod_name, {})
      t_proc = float(mt.get('T_proc_cpp_s', -1.0))
      t_comm = float(mt.get('T_comm_mpi_s', -1.0))
      if not (t_proc > 0.0 and t_comm >= 0.0):
        raise AssertionError(f'Invalid MPI timings for {mod_name}: T_proc={t_proc}, T_comm={t_comm}')

    fv_mpi = res_mpi.geometry.district._hipatia_flat_view
    v_mpi = {
      'sw': fv_mpi['is_shared_wall'].copy(),
      'lbl': fv_mpi['viewed_labels'].copy(),
      'tau': fv_mpi['transmissivity_patches'].copy(),
      'vf': fv_mpi['view_factors'].copy(),
      'w': fv_mpi['weights_sky_patches'].copy(),
    }
    cells_mpi = collect_cells(res_mpi.geometry.district)
    r_mpi = snapshot_rad(res_mpi.radiation.district, cells_mpi)
    th_mpi = {k: v.copy() for k, v in res_mpi.thermal.arrays.items()}

    # Run 1-process native baseline locally on rank 0 without calling MPI collectives
    inp_1p = load_practice_inputs(sky_model='anisotropic', problem_size='base')
    dist_1p = inp_1p.geometry_radiation.district
    cells_1p = collect_cells(dist_1p)
    clear_view_and_rad(dist_1p, cells_1p)
    geometry_model.run_geometry_model(dist_1p, inp_1p.geometry_radiation.geometry)
    radiation_model.run_radiation_model(dist_1p, inp_1p.geometry_radiation.radiation)
    th_1p = thermal_model.run_thermal_model(inp_1p.thermal).arrays

    fv_1p = dist_1p._hipatia_flat_view
    v_diff = max(
      float(np.sum(fv_1p['is_shared_wall'] != v_mpi['sw'])),
      float(np.sum(fv_1p['viewed_labels'] != v_mpi['lbl'])),
      float(np.max(np.abs(fv_1p['transmissivity_patches'].astype(np.float64) - v_mpi['tau'].astype(np.float64)))),
      float(np.max(np.abs(fv_1p['view_factors'].astype(np.float64) - v_mpi['vf'].astype(np.float64)))),
      float(np.max(np.abs(fv_1p['weights_sky_patches'] - v_mpi['w']))),
    )
    r_1p = snapshot_rad(dist_1p, cells_1p)
    r_diff = max(
      float(np.max(np.abs(r_1p[k].astype(np.float64) - r_mpi[k].astype(np.float64))))
      for k in ('beam', 'diff', 'refl', 'glob')
    )
    r_diff = max(r_diff, abs(r_1p['eb'] - r_mpi['eb']))

    f64_keys = (
      'surface_temperature_indoor',
      'surface_temperature_outdoor',
      'surface_heat_flux_indoor',
      'surface_heat_flux_outdoor',
      'surface_radiant_heat_flux',
      'surface_long_radiant_heat_flux',
      'surface_radiosity',
    )
    th_diff = max(float(np.max(np.abs(th_1p[k] - th_mpi[k]))) for k in f64_keys)
    iter_diff = int(np.max(np.abs(th_1p['number_iterations'] - th_mpi['number_iterations'])))
    conv_diff = int(np.sum(th_1p['convergence_indoor'] != th_mpi['convergence_indoor'])) + int(
      np.sum(th_1p['convergence_outdoor'] != th_mpi['convergence_outdoor'])
    )

    if v_diff >= 1e-6 or r_diff >= 1e-6 or th_diff >= 1e-6 or iter_diff != 0 or conv_diff != 0:
      raise AssertionError(
        f'Parity mismatch 1P vs 3MPI: view={v_diff:.3e}, rad={r_diff:.3e}, th={th_diff:.3e}, iter={iter_diff}, conv={conv_diff}'
      )

    print(
      f'        - B3.2c Presupuesto y paridad 1P vs 3MPI: '
      f'local_size={local_size}*{omp_thr}<={n_cpu} | '
      f'view={v_diff:.1e}, rad={r_diff:.1e}, th={th_diff:.1e}, iter={iter_diff}, conv={conv_diff} | '
      f'T_PROC/T_COM(s) view={tinfo["view"]["T_proc_cpp_s"]:.3f}/{tinfo["view"]["T_comm_mpi_s"]:.3f} '
      f'rad={tinfo["rad"]["T_proc_cpp_s"]:.3f}/{tinfo["rad"]["T_comm_mpi_s"]:.3f} '
      f'th={tinfo["thermal"]["T_proc_cpp_s"]:.3f}/{tinfo["thermal"]["T_comm_mpi_s"]:.3f}'
    )
  except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    execution._MPI_ABORTED = True
    try:
      geometry_model._get_lib().hipatia_mpi_abort(1)
    except Exception:
      pass
    sys.exit(1)
PYEOF
  B3_PAR_LOG="$TMP_DIR/b3_parity_np3.log"
  if timeout 60s env HIPATIA_MPI_BENCHMARK=1 OPENBLAS_NUM_THREADS=1 mpirun -np 3 "$PYTHON_BIN" "$B3_PAR_SCRIPT" "$SCRIPT_DIR" >"$B3_PAR_LOG" 2>&1; then
    cat "$B3_PAR_LOG"
  else
    C6_MPI_OK=0
    record_fail "B3.2c fallo en presupuesto/paridad 1P vs 3MPI:"
    tail -n 30 "$B3_PAR_LOG" || true
  fi

  if [[ "$C6_MPI_OK" -eq 1 ]]; then
    record_pass "Control MPI + OpenMP B3 superado (pipelined, dag_split, sin sobresuscripción, T_PROC/T_COM y paridad 1P vs 3MPI)."
  fi
fi
printf "\n"

# ------------------------------------------------------------------------------
# Control 7/8: Corrector oficial del profesor (19/19 checks y 0 NaN/Inf)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 7/8] Corrector oficial del profesor (practice.run_practice -> 19/19 checks)${C_RESET}\n"
if [[ "$MODE" == "quick" ]]; then
  record_skip "Validación anual 19/19 omitida en modo --quick (ejecuta './check_control.sh' para verificarla)."
elif [[ -z "$PYTHON_BIN" ]]; then
  record_fail "No se encontró intérprete Python (.venv/bin/python ni python3)."
else
  TOPO_INFO="$("$PYTHON_BIN" - "$SCRIPT_DIR/cpp/build/libhipatia_cpp.so" <<'PYEOF' 2>/dev/null || echo "N/A"
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
print(f"OMP max threads={lib.hipatia_omp_max_threads()} | físicos={lib.hipatia_detect_physical_cores()}")
PYEOF
)"
  printf "        - Configuración activa: %s | OPENBLAS_NUM_THREADS=%s\n" "$TOPO_INFO" "${OPENBLAS_NUM_THREADS:-1}"

  if [[ "$MODE" == "full" ]]; then
    SIZES_TO_RUN=(base medium large)
  else
    SIZES_TO_RUN=(base)
  fi

  C6_RUN_OK=1
  run_official_case() {
    local sz="$1"
    local sky="$2"
    local omp_override="${3:-}"
    local tag="${4:-}"
    local rlog="$TMP_DIR/run_${sz}_${sky}${tag}.log"
    local t0 t1 summary
    t0="$("$PYTHON_BIN" -c 'import time; print(time.perf_counter())')"
    if [[ -n "$omp_override" ]]; then
      OMP_NUM_THREADS="$omp_override" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" "$PYTHON_BIN" -m practice.run_practice --sky-model "$sky" --problem-size "$sz" >"$rlog" 2>&1
    else
      OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" "$PYTHON_BIN" -m practice.run_practice --sky-model "$sky" --problem-size "$sz" >"$rlog" 2>&1
    fi
    if [[ "$?" -eq 0 ]]; then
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
        printf "        - %-6s / %-11s%s -> %s\n" "$sz" "$sky" "${tag}" "$summary"
      else
        C6_RUN_OK=0
        record_fail "report.json inválido o incompleto en $sz/$sky$tag: $summary"
      fi
    else
      C6_RUN_OK=0
      record_fail "practice.run_practice falló en $sz/$sky$tag. Últimas líneas del log:"
      tail -n 30 "$rlog" || true
    fi
  }

  if [[ "$MODE" == "full" ]]; then
    run_official_case base anisotropic 1 " [1T]"
  fi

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
        C6_RUN_OK=0
        record_fail "Fallo en validación Thermal xlarge:"
        tail -n 30 "$XL_LOG" || true
      fi
    fi
  fi

  if [[ "$C6_RUN_OK" -eq 1 ]]; then
    record_pass "Validador oficial superado al 100 % (19/19 checks y 0 valores NaN/Inf)."
  fi
fi
printf "\n"

# ------------------------------------------------------------------------------
# Control 8/8: Higiene de entrega en Git y límites de GitHub (< 50 MB)
# ------------------------------------------------------------------------------
printf "${C_CYAN}[Control 8/8] Higiene de repositorio Git y exclusión de ficheros pesados${C_RESET}\n"
C7_OK=1

if ! (git check-ignore -q data/ 2>/dev/null || grep -qx 'data/' .gitignore 2>/dev/null); then
  C7_OK=0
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
  C7_OK=0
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
