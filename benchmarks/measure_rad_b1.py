"""Stage 3 micro-verification and Stage 4 B1 sequential C++17 benchmark for Hipatia Rad."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import helpers.constants as cte
from practice.infrastructure.input_loader import load_practice_inputs
from practice.infrastructure.output_reference import METRIC_NAMES
from practice.student import geometry_model, radiation_model

SNAPSHOT_DIR = PROJECT_ROOT / '.oracle_snapshots' / 'rad'
PYTHON_PROFILE_PATH = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_rad_profile_python.json'
OUTPUT_JSON_PATH = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_rad_cpp_seq.json'


def _detect_cpu_model() -> str:
  cpuinfo = Path('/proc/cpuinfo')
  if cpuinfo.exists():
    for line in cpuinfo.read_text(encoding='utf-8', errors='ignore').splitlines():
      if line.startswith('model name'):
        return line.split(':', 1)[1].strip()
  return platform.processor() or platform.machine()


def _collect_cells(district) -> list:
  cells = []
  for surf in district.urban_surfaces:
    cells.extend(surf.cells or [])
  return cells


def _compare_numeric_array(
  name: str,
  got: np.ndarray,
  ref: np.ndarray,
  atol: float,
  rtol: float,
) -> dict:
  if got.shape != ref.shape:
    raise AssertionError(f'{name}: shape mismatch {got.shape} vs {ref.shape}')

  got_f = np.asarray(got, dtype=np.float64)
  ref_f = np.asarray(ref, dtype=np.float64)

  nan_count = int(np.isnan(got_f).sum())
  inf_count = int(np.isinf(got_f).sum())

  abs_err = np.abs(got_f - ref_f)
  max_abs_idx = tuple(int(x) for x in np.unravel_index(int(np.argmax(abs_err)), abs_err.shape))
  max_abs_err = float(abs_err[max_abs_idx])

  nonzero = ref_f != 0.0
  rel_err = np.zeros_like(abs_err)
  rel_err[nonzero] = abs_err[nonzero] / np.abs(ref_f[nonzero])
  zero_nonzero_err = (~nonzero) & (abs_err != 0.0)
  if np.any(zero_nonzero_err):
    rel_err[zero_nonzero_err] = np.inf
  max_rel_idx = tuple(int(x) for x in np.unravel_index(int(np.argmax(rel_err)), rel_err.shape))
  max_rel_err = float(rel_err[max_rel_idx])

  tol_limit = atol + rtol * np.abs(ref_f)
  exceed_mask = (abs_err > tol_limit) | np.isnan(got_f) | np.isinf(got_f)
  exceed_count = int(np.sum(exceed_mask))
  first_diverging_index = None
  if exceed_count > 0:
    first_diverging_index = tuple(int(x) for x in np.argwhere(exceed_mask)[0])

  passed = (nan_count == 0) and (inf_count == 0) and (exceed_count == 0)
  return {
    'shape': list(got.shape),
    'dtype': str(got.dtype),
    'atol': atol,
    'rtol': rtol,
    'max_abs_err': max_abs_err,
    'max_abs_idx': list(max_abs_idx),
    'max_rel_err': max_rel_err,
    'max_rel_idx': list(max_rel_idx),
    'exceed_count': exceed_count,
    'first_diverging_index': list(first_diverging_index) if first_diverging_index is not None else None,
    'nan_count': nan_count,
    'inf_count': inf_count,
    'passed': passed,
  }


def verify_stage3_for_sky(sky_model: str) -> dict:
  """Stage 3: run_radiation_model on clean base District vs base_rad_<sky>_snapshot.npz."""
  snap_path = SNAPSHOT_DIR / f'base_rad_{sky_model}_snapshot.npz'
  if not snap_path.exists():
    raise FileNotFoundError(f'Missing snapshot: {snap_path}')

  inputs = load_practice_inputs(sky_model=sky_model, problem_size='base')
  district = inputs.geometry_radiation.district
  geom_cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
  rad_cfg = replace(inputs.geometry_radiation.radiation, verbose=False, save_outputs=False)

  geometry_model.run_geometry_model(district, geom_cfg)
  radiation_model.run_radiation_model(district, rad_cfg)
  cells = _collect_cells(district)
  n_cells = len(cells)

  with np.load(snap_path, allow_pickle=False) as snap:
    ref_beam = snap['beam_irradiance']
    ref_diff = snap['diffuse_irradiance']
    ref_refl = snap['reflected_irradiance']
    ref_glob = snap['global_irradiance']
    ref_ubeam = snap['unoccluded_beam_irradiance']
    ref_udiff = snap['unoccluded_diffuse_irradiance']
    ref_surf_urefl = snap['surf_unoccluded_reflected']
    ref_cell_surface = snap['cell_surface']
    ref_monthly = snap['monthly_metrics']
    ref_annual = snap['annual_metrics']
    ref_eb_j = snap['energy_balance_j']

  ref_urefl_cells = ref_surf_urefl[ref_cell_surface]

  got_beam = np.stack([np.asarray(c.beam_irradiance['hour']) for c in cells])
  got_diff = np.stack([np.asarray(c.diffuse_irradiance['hour']) for c in cells])
  got_refl = np.stack([np.asarray(c.reflected_irradiance['hour']) for c in cells])
  got_glob = np.stack([np.asarray(c.global_irradiance['hour']) for c in cells])
  got_ubeam = np.stack([np.asarray(c.unoccluded_beam_irradiance) for c in cells])
  got_udiff = np.stack([np.asarray(c.unoccluded_diffuse_irradiance) for c in cells])
  got_urefl = np.stack([np.asarray(c.unoccluded_reflected_irradiance) for c in cells])

  n_metrics = len(METRIC_NAMES)
  n_months = int(ref_monthly.shape[2])
  got_monthly = np.empty((n_cells, n_metrics, n_months), dtype=np.float32)
  got_annual = np.empty((n_cells, n_metrics), dtype=np.float64)
  for c_idx, cell in enumerate(cells):
    for m_idx, m_name in enumerate(METRIC_NAMES):
      got_monthly[c_idx, m_idx] = np.asarray(cell.radiation_metrics['monthly'][m_name], dtype=np.float32)
      got_annual[c_idx, m_idx] = float(cell.radiation_metrics['annual'][m_name])

  j_to_mwh = 1.0 / (1e6 * float(cte.HOUR_TO_SECONDS))
  got_eb_mwh = np.array([
    float(district.energy_input),
    float(district.energy_absorbed),
    float(district.energy_to_sky),
    float(district.energy_to_sink),
    float(district.uncomputed_energy),
    float(district.energy_balance),
  ], dtype=np.float64) * j_to_mwh
  ref_eb_mwh = np.asarray(ref_eb_j, dtype=np.float64) * j_to_mwh

  numeric_checks = {
    'beam_irradiance': _compare_numeric_array('beam_irradiance', got_beam, ref_beam, atol=1e-4, rtol=1e-6),
    'diffuse_irradiance': _compare_numeric_array('diffuse_irradiance', got_diff, ref_diff, atol=1e-4, rtol=1e-6),
    'reflected_irradiance': _compare_numeric_array('reflected_irradiance', got_refl, ref_refl, atol=1e-4, rtol=1e-6),
    'global_irradiance': _compare_numeric_array('global_irradiance', got_glob, ref_glob, atol=1e-4, rtol=1e-6),
    'unoccluded_beam_irradiance': _compare_numeric_array(
      'unoccluded_beam_irradiance', got_ubeam, ref_ubeam, atol=1e-4, rtol=1e-6
    ),
    'unoccluded_diffuse_irradiance': _compare_numeric_array(
      'unoccluded_diffuse_irradiance', got_udiff, ref_udiff, atol=1e-4, rtol=1e-6
    ),
    'unoccluded_reflected_irradiance': _compare_numeric_array(
      'unoccluded_reflected_irradiance', got_urefl, ref_urefl_cells, atol=1e-4, rtol=1e-6
    ),
    'monthly_irradiance_metrics': _compare_numeric_array(
      'monthly_irradiance_metrics', got_monthly[:, :4, :], ref_monthly[:, :4, :], atol=0.1, rtol=2e-6
    ),
    'monthly_ratio_metrics': _compare_numeric_array(
      'monthly_ratio_metrics', got_monthly[:, 4:9, :], ref_monthly[:, 4:9, :], atol=1e-5, rtol=2e-6
    ),
    'monthly_beam_sun_hours': _compare_numeric_array(
      'monthly_beam_sun_hours', got_monthly[:, 9, :], ref_monthly[:, 9, :], atol=0.0, rtol=0.0
    ),
    'annual_irradiance_metrics': _compare_numeric_array(
      'annual_irradiance_metrics', got_annual[:, :4], ref_annual[:, :4], atol=0.1, rtol=2e-6
    ),
    'annual_ratio_metrics': _compare_numeric_array(
      'annual_ratio_metrics', got_annual[:, 4:9], ref_annual[:, 4:9], atol=1e-5, rtol=2e-6
    ),
    'annual_beam_sun_hours': _compare_numeric_array(
      'annual_beam_sun_hours', got_annual[:, 9], ref_annual[:, 9], atol=0.0, rtol=0.0
    ),
    'energy_balance_mwh': _compare_numeric_array(
      'energy_balance_mwh', got_eb_mwh, ref_eb_mwh, atol=0.05, rtol=1e-6
    ),
  }

  total_nan = sum(v['nan_count'] for v in numeric_checks.values())
  total_inf = sum(v['inf_count'] for v in numeric_checks.values())
  all_passed = (total_nan == 0) and (total_inf == 0) and all(v['passed'] for v in numeric_checks.values())

  print(f'=== Stage 3: Rad Micro-Snapshot Verification ({sky_model}) ===')
  for name, res in numeric_checks.items():
    print(
      f"  {name:32s}: max_abs={res['max_abs_err']:.3e}, "
      f"max_rel={res['max_rel_err']:.3e}, exceed={res['exceed_count']}, "
      f"NaN={res['nan_count']}, Inf={res['inf_count']}, passed={res['passed']}"
    )
  print(f'  Stage 3 ({sky_model}) PASSED: {all_passed}')

  if not all_passed:
    raise SystemExit(f'Stage 3 Rad micro-snapshot verification FAILED for {sky_model}!')

  return {
    'snapshot_path': str(snap_path),
    'dimensions': {
      'n_cells': n_cells,
      'n_timesteps': int(got_beam.shape[1]),
      'n_months': n_months,
    },
    'numeric_checks': numeric_checks,
    'total_nan_count': total_nan,
    'total_inf_count': total_inf,
    'passed': all_passed,
  }


def verify_stage3_micro_snapshot() -> dict:
  return {
    sky: verify_stage3_for_sky(sky)
    for sky in ('isotropic', 'anisotropic')
  }


def _run_cpp_rad_once(district, rad_cfg) -> dict[str, float]:
  t0 = time.perf_counter()
  radiation_model.run_radiation_model(district, rad_cfg)
  wall_s = time.perf_counter() - t0

  timings = dict(radiation_model.LAST_RAD_TIMINGS)
  timings['T_pack_s'] = timings['T_pack_in_s'] + timings['T_unpack_out_s']
  timings['wall_total_s'] = wall_s
  return timings


def _summarize_runs(runs: list[dict[str, float]]) -> dict:
  keys = (
    'T_pack_in_s',
    'T_proc_cpp_s',
    'T_unpack_out_s',
    'T_pack_s',
    'T_total_s',
    'wall_total_s',
    'T_beam_cpp_s',
    'T_diffuse_cpp_s',
    'T_reflected_lu_cpp_s',
    'T_reflected_solve_cpp_s',
    'T_epilogue_cpp_s',
  )
  summary = {}
  for k in keys:
    vals = [r[k] for r in runs]
    summary[k] = {
      'median_s': round(statistics.median(vals), 6),
      'mean_s': round(statistics.mean(vals), 6),
      'min_s': round(min(vals), 6),
      'max_s': round(max(vals), 6),
    }
  return summary


def benchmark_cpp_rad() -> dict:
  """Stage 4.2: measure sequential C++17 Rad on base (1+5) and medium (1+3) for iso/aniso."""
  if not PYTHON_PROFILE_PATH.exists():
    raise FileNotFoundError(f'Missing Python baseline JSON: {PYTHON_PROFILE_PATH}')

  py_profile = json.loads(PYTHON_PROFILE_PATH.read_text(encoding='utf-8'))

  specs = [
    ('base', 1, 5),
    ('medium', 1, 3),
  ]

  sizes_out: dict[str, dict[str, dict]] = {}
  print('\n=== Stage 4.2: Sequential C++17 Rad Benchmark ===')
  for size, n_warmup, n_reps in specs:
    sizes_out[size] = {}
    for sky_model in ('isotropic', 'anisotropic'):
      inputs = load_practice_inputs(sky_model=sky_model, problem_size=size)
      district = inputs.geometry_radiation.district
      geom_cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
      rad_cfg = replace(inputs.geometry_radiation.radiation, verbose=False, save_outputs=False)
      geometry_model.run_geometry_model(district, geom_cfg)

      n_cells = len(_collect_cells(district))
      dims = {
        'n_surfaces': len(district.urban_surfaces),
        'n_cells': n_cells,
        'n_patches': int(district.patches_data['n_patches']),
        'n_timesteps': int(len(district.boundaries_weather_data['beam_horiz'])),
      }

      print(f'--- Problem size: {size} | sky={sky_model} ({n_warmup} warm-up + {n_reps} reps) ---')
      for _ in range(n_warmup):
        w_timings = _run_cpp_rad_once(district, rad_cfg)
        print(
          f'  warm-up (discarded): T_total={w_timings["T_total_s"]:.4f}s '
          f'(T_pack={w_timings["T_pack_s"]:.4f}s, T_proc={w_timings["T_proc_cpp_s"]:.4f}s)'
        )

      raw_runs: list[dict[str, float]] = []
      for rep in range(n_reps):
        timings = _run_cpp_rad_once(district, rad_cfg)
        raw_runs.append(timings)
        print(
          f'  rep {rep + 1}/{n_reps}: T_total={timings["T_total_s"]:.4f}s '
          f'(pack_in={timings["T_pack_in_s"]:.4f}s, '
          f'proc={timings["T_proc_cpp_s"]:.4f}s '
          f'[beam={timings["T_beam_cpp_s"]:.4f}s, diff={timings["T_diffuse_cpp_s"]:.4f}s, '
          f'lu={timings["T_reflected_lu_cpp_s"]:.4f}s, solve={timings["T_reflected_solve_cpp_s"]:.4f}s, '
          f'epi={timings["T_epilogue_cpp_s"]:.4f}s], '
          f'unpack={timings["T_unpack_out_s"]:.4f}s)'
        )

      summary = _summarize_runs(raw_runs)
      t_py_med = float(
        py_profile['sizes'][size][sky_model]['summary_verbose_false']['total']['median_s']
      )
      t_cpp_total_med = summary['T_total_s']['median_s']
      t_cpp_proc_med = summary['T_proc_cpp_s']['median_s']
      t_cpp_pack_med = summary['T_pack_s']['median_s']

      g_lang_total = t_py_med / t_cpp_total_med
      g_lang_proc = t_py_med / t_cpp_proc_med

      sizes_out[size][sky_model] = {
        'dimensions': dims,
        'warmup_runs': n_warmup,
        'n_repetitions': n_reps,
        'raw_runs_s': [{k: round(v, 6) for k, v in r.items()} for r in raw_runs],
        'summary': summary,
        'comparison_vs_python': {
          'T_Python_median_s': round(t_py_med, 6),
          'T_pack_median_s': round(t_cpp_pack_med, 6),
          'T_proc_cpp_median_s': round(t_cpp_proc_med, 6),
          'T_cpp_total_median_s': round(t_cpp_total_med, 6),
          'G_lang_total': round(g_lang_total, 4),
          'G_lang_proc': round(g_lang_proc, 4),
          'pack_pct_of_cpp_total': round(100.0 * t_cpp_pack_med / t_cpp_total_med, 2),
          'proc_pct_of_cpp_total': round(100.0 * t_cpp_proc_med / t_cpp_total_med, 2),
        },
      }

      print(
        f'  Summary ({size}, {sky_model}): T_Python={t_py_med:.6f}s | '
        f'T_pack={t_cpp_pack_med:.6f}s + T_PROC={t_cpp_proc_med:.6f}s = '
        f'T_C++(1)={t_cpp_total_med:.6f}s | '
        f'G_lang_total={g_lang_total:.2f}x | G_lang_proc={g_lang_proc:.2f}x'
      )

  return sizes_out


def main() -> None:
  parser = argparse.ArgumentParser(description='Verify Stage 3 micro-snapshot and benchmark B1 Rad C++17.')
  parser.add_argument('--stage3-only', action='store_true', help='Run only Stage 3 micro-snapshot verification.')
  args = parser.parse_args()

  stage3_report = verify_stage3_micro_snapshot()
  if args.stage3_only:
    return

  bench_sizes = benchmark_cpp_rad()
  payload = {
    'phase': 'B1_Hito_1_2_Rad_Cpp17_Sequential',
    'cpu_model': _detect_cpu_model(),
    'stage3_micro_verification': stage3_report,
    'sizes': bench_sizes,
  }
  OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'\nSaved B1 Rad C++17 benchmark results to {OUTPUT_JSON_PATH}')


if __name__ == '__main__':
  main()
