"""Stage 3 micro-verification, official validation (base..xlarge), and Stage 4 B1 C++17 benchmark for Hipatia Thermal."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from practice.infrastructure.contracts import ThermalInput
from practice.infrastructure.data_io import load_coupling_inputs
from practice.infrastructure.input_loader import (
  DEFAULT_THERMAL_ROOT,
  PROBLEM_SIZES,
  _scale_thermal_inputs,
)
from practice.infrastructure.validation import (
  DEFAULT_THERMAL_REFERENCE,
  THERMAL_ATOL,
  THERMAL_ITERATION_DIFFERENCE,
  THERMAL_RTOL,
  _validate_thermal,
)
from practice.student import thermal_model

SNAPSHOT_DIR = PROJECT_ROOT / '.oracle_snapshots' / 'thermal'
PYTHON_PROFILE_PATH = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_thermal_profile_python.json'
OUTPUT_JSON_PATH = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_thermal_cpp_seq.json'

FLOAT_OUTPUT_KEYS = (
  'surface_temperature_indoor',
  'surface_temperature_outdoor',
  'surface_heat_flux_indoor',
  'surface_heat_flux_outdoor',
  'surface_radiant_heat_flux',
  'surface_long_radiant_heat_flux',
  'surface_radiosity',
)


def _detect_cpu_model() -> str:
  cpuinfo = Path('/proc/cpuinfo')
  if cpuinfo.exists():
    for line in cpuinfo.read_text(encoding='utf-8', errors='ignore').splitlines():
      if line.startswith('model name'):
        return line.split(':', 1)[1].strip()
  return platform.processor() or platform.machine()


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
    first_diverging_index = [int(x) for x in np.argwhere(exceed_mask)[0]]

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
    'first_diverging_index': first_diverging_index,
    'nan_count': nan_count,
    'inf_count': inf_count,
    'passed': (nan_count == 0) and (inf_count == 0) and (exceed_count == 0),
  }


def verify_stage3_for_sky(sky_model: str) -> dict:
  """Stage 3: run_thermal_model on base inputs vs base_thermal_<sky>_snapshot.npz."""
  snap_path = SNAPSHOT_DIR / f'base_thermal_{sky_model}_snapshot.npz'
  if not snap_path.exists():
    raise FileNotFoundError(f'Missing snapshot: {snap_path}')

  arrays, meta = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / sky_model / 'input', verify=True)
  out = thermal_model.run_thermal_model(ThermalInput(arrays=arrays, metadata=meta)).arrays

  numeric_checks: dict[str, dict] = {}
  with np.load(snap_path, allow_pickle=False) as snap:
    for key in FLOAT_OUTPUT_KEYS:
      numeric_checks[key] = _compare_numeric_array(
        key, out[key], snap[key], atol=THERMAL_ATOL, rtol=THERMAL_RTOL
      )

    got_iters = np.asarray(out['number_iterations'], dtype=np.int32)
    ref_iters = np.asarray(snap['number_iterations'], dtype=np.int32)
    in_bounds = bool(np.all((got_iters >= 1) & (got_iters <= 100)))
    iter_diff = np.abs(got_iters - ref_iters)
    iter_max_diff = int(np.max(iter_diff))
    iter_exceed = int(np.sum(iter_diff > THERMAL_ITERATION_DIFFERENCE))
    numeric_checks['number_iterations'] = {
      'shape': list(got_iters.shape),
      'dtype': str(got_iters.dtype),
      'atol': THERMAL_ITERATION_DIFFERENCE,
      'rtol': 0.0,
      'max_abs_err': float(iter_max_diff),
      'max_abs_idx': [int(np.argmax(iter_diff))],
      'max_rel_err': 0.0,
      'max_rel_idx': [0],
      'exceed_count': iter_exceed + (0 if in_bounds else 1),
      'first_diverging_index': [int(np.argwhere(iter_diff > THERMAL_ITERATION_DIFFERENCE)[0, 0])]
      if iter_exceed > 0
      else None,
      'nan_count': 0,
      'inf_count': 0,
      'passed': in_bounds and (iter_exceed == 0),
    }

    for conv_key in ('convergence_indoor', 'convergence_outdoor'):
      got_c = np.asarray(out[conv_key], dtype=bool)
      ref_c = np.asarray(snap[conv_key], dtype=bool)
      mismatches = int(np.sum(got_c != ref_c))
      numeric_checks[conv_key] = {
        'shape': list(got_c.shape),
        'dtype': str(got_c.dtype),
        'atol': 0.0,
        'rtol': 0.0,
        'max_abs_err': float(mismatches > 0),
        'max_abs_idx': [int(np.argwhere(got_c != ref_c)[0, 0])] if mismatches > 0 else [0],
        'max_rel_err': 0.0,
        'max_rel_idx': [0],
        'exceed_count': mismatches,
        'first_diverging_index': [int(np.argwhere(got_c != ref_c)[0, 0])] if mismatches > 0 else None,
        'nan_count': 0,
        'inf_count': 0,
        'passed': mismatches == 0,
      }

  total_nan = sum(v['nan_count'] for v in numeric_checks.values())
  total_inf = sum(v['inf_count'] for v in numeric_checks.values())
  all_passed = (total_nan == 0) and (total_inf == 0) and all(v['passed'] for v in numeric_checks.values())

  print(f'=== Stage 3: Thermal Micro-Snapshot Verification ({sky_model}) ===')
  for name, res in numeric_checks.items():
    print(
      f"  {name:32s}: max_abs={res['max_abs_err']:.3e}, "
      f"max_rel={res['max_rel_err']:.3e}, exceed={res['exceed_count']}, "
      f"NaN={res['nan_count']}, Inf={res['inf_count']}, passed={res['passed']}"
    )
  print(f'  Stage 3 ({sky_model}) PASSED: {all_passed}')

  if not all_passed:
    raise SystemExit(f'Stage 3 Thermal micro-snapshot verification FAILED for {sky_model}!')

  return {
    'snapshot_path': str(snap_path),
    'dimensions': {
      'n_steps': int(out['number_iterations'].shape[0]),
      'n_cells': int(out['surface_temperature_outdoor'].shape[1]),
    },
    'numeric_checks': numeric_checks,
    'total_nan_count': total_nan,
    'total_inf_count': total_inf,
    'passed': all_passed,
  }


def verify_stage3_micro_snapshot() -> dict:
  return {sky: verify_stage3_for_sky(sky) for sky in ('isotropic', 'anisotropic')}


def _load_thermal_case(sky_model: str, size: str) -> ThermalInput:
  arrays, meta = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / sky_model / 'input', verify=True)
  factor = PROBLEM_SIZES[size]['thermal_factor']
  if factor > 1:
    arrays, meta = _scale_thermal_inputs(arrays, meta, factor)
  return ThermalInput(arrays=arrays, metadata=meta)


def _run_cpp_thermal_once(
  thermal_input: ThermalInput, *, collect_stage_timings: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
  t0 = time.perf_counter()
  if collect_stage_timings:
    out = thermal_model._run_thermal_native(
      thermal_input, num_threads=1, collect_stage_timings=True
    )
  else:
    out = thermal_model.run_thermal_model(thermal_input)
  wall_s = time.perf_counter() - t0
  timings = dict(thermal_model.LAST_THERMAL_TIMINGS)
  timings['T_pack_s'] = timings['T_pack_in_s'] + timings['T_unpack_out_s']
  timings['wall_total_s'] = wall_s
  return out.arrays, timings


def _summarize_runs(runs: list[dict[str, float]]) -> dict:
  keys = (
    'T_pack_in_s',
    'T_proc_cpp_s',
    'T_unpack_out_s',
    'T_pack_s',
    'T_total_s',
    'wall_total_s',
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


def benchmark_cpp_thermal() -> dict:
  """Measure sequential C++17 Thermal across base..xlarge and validate 10/10 official thermal checks."""
  if not PYTHON_PROFILE_PATH.exists():
    raise FileNotFoundError(f'Missing Python baseline JSON: {PYTHON_PROFILE_PATH}')

  py_profile = json.loads(PYTHON_PROFILE_PATH.read_text(encoding='utf-8'))

  specs = [
    ('base', 1, 5),
    ('medium', 1, 3),
    ('large', 1, 3),
    ('xlarge', 1, 3),
  ]

  sizes_out: dict[str, dict[str, dict]] = {}
  print('\n=== Stage 4.2: Sequential C++17 Thermal Benchmark + Official Thermal Validation ===')
  for size, n_warmup, n_reps in specs:
    sizes_out[size] = {}
    for sky_model in ('isotropic', 'anisotropic'):
      thermal_input = _load_thermal_case(sky_model, size)
      n_cells = int(len(thermal_input.arrays['emissivity']))
      n_steps = int(len(thermal_input.arrays['outdoor_air_temperature']))
      dims = {'n_cells': n_cells, 'n_steps': n_steps}

      print(
        f'--- Problem size: {size} (N_th={n_cells}) | sky={sky_model} '
        f'({n_warmup} warm-up + {n_reps} reps) ---'
      )
      for _ in range(n_warmup):
        _, w_t = _run_cpp_thermal_once(thermal_input, collect_stage_timings=False)
        print(
          f'  warm-up (discarded): T_total={w_t["T_total_s"]:.4f}s '
          f'(T_pack={w_t["T_pack_s"]:.4f}s, T_proc={w_t["T_proc_cpp_s"]:.4f}s)'
        )

      raw_runs: list[dict[str, float]] = []
      last_arrays = None
      for rep in range(n_reps):
        last_arrays, timings = _run_cpp_thermal_once(thermal_input, collect_stage_timings=False)
        raw_runs.append(timings)
        print(
          f'  rep {rep + 1}/{n_reps}: T_total={timings["T_total_s"]:.4f}s '
          f'(pack_in={timings["T_pack_in_s"]:.4f}s, proc={timings["T_proc_cpp_s"]:.4f}s, '
          f'unpack={timings["T_unpack_out_s"]:.4f}s)'
        )

      # One instrumented C++ pass for sub-stage breakdown (excluded from main median timings)
      _, stage_t = _run_cpp_thermal_once(thermal_input, collect_stage_timings=True)

      # Official 10/10 thermal validation against data/thermal/<sky>/expected across base..xlarge
      assert last_arrays is not None
      val_checks = _validate_thermal(
        last_arrays,
        Path(DEFAULT_THERMAL_REFERENCE) / sky_model / 'expected',
        problem_size=size,
      )
      val_passed = len(val_checks) == 10 and all(c.passed for c in val_checks)
      val_summary = {
        c.name: {
          'passed': c.passed,
          'max_abs_error': c.maximum_absolute_error,
          'details': c.details,
        }
        for c in val_checks
      }
      if not val_passed:
        raise SystemExit(f'Official _validate_thermal FAILED on {size} / {sky_model}: {val_summary}')

      summary = _summarize_runs(raw_runs)
      t_py_med = float(py_profile['sizes'][size][sky_model]['total']['median_s'])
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
        'cpp_stage_breakdown_instrumented': {
          'T_proc_cpp_s': round(stage_t['T_proc_cpp_s'], 6),
          'T_precompute_cpp_s': round(stage_t['T_precompute_cpp_s'], 6),
          'T_convolution_cpp_s': round(stage_t['T_convolution_cpp_s'], 6),
          'T_longwave_cpp_s': round(stage_t['T_longwave_cpp_s'], 6),
          'T_surface_balance_cpp_s': round(stage_t['T_surface_balance_cpp_s'], 6),
          'T_convergence_cpp_s': round(stage_t['T_convergence_cpp_s'], 6),
        },
        'official_thermal_validation_10_10': {
          'passed': val_passed,
          'checks': val_summary,
        },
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
        f'  Summary ({size}, {sky_model}): T_Python={t_py_med:.4f}s | '
        f'T_pack={t_cpp_pack_med:.4f}s + T_PROC={t_cpp_proc_med:.4f}s = '
        f'T_C++(1)={t_cpp_total_med:.4f}s | '
        f'G_lang_total={g_lang_total:.2f}x | G_lang_proc={g_lang_proc:.2f}x | '
        f'official_10_10={val_passed}'
      )

  return sizes_out


def main() -> None:
  parser = argparse.ArgumentParser(description='Verify Stage 3 micro-snapshot and benchmark B1 Thermal C++17.')
  parser.add_argument('--stage3-only', action='store_true', help='Run only Stage 3 micro-snapshot verification.')
  args = parser.parse_args()

  stage3_report = verify_stage3_micro_snapshot()
  if args.stage3_only:
    return

  bench_sizes = benchmark_cpp_thermal()
  payload = {
    'phase': 'B1_Hito_1_3_Thermal_Cpp17_Sequential',
    'cpu_model': _detect_cpu_model(),
    'openblas_num_threads': os.environ.get('OPENBLAS_NUM_THREADS', ''),
    'stage3_micro_verification': stage3_report,
    'sizes': bench_sizes,
  }
  OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'\nSaved B1 Thermal C++17 benchmark results to {OUTPUT_JSON_PATH}')


if __name__ == '__main__':
  main()
