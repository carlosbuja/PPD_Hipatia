"""Stage 3 micro-verification and Stage 4 B1 sequential C++17 benchmark for Hipatia View."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from practice.infrastructure.input_loader import load_practice_inputs
from practice.student import geometry_model

SNAPSHOT_NPZ_PATH = PROJECT_ROOT / '.oracle_snapshots' / 'view' / 'base_view_snapshot.npz'
PYTHON_PROFILE_PATH = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_view_profile_python.json'
OUTPUT_JSON_PATH = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_view_cpp_seq.json'

DECODE_LABEL = {
  -1: 'self',
  -2: 'sky',
  -3: 'sink',
  -4: None,
}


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


def verify_stage3_micro_snapshot() -> dict:
  """Stage 3: run_geometry_model on clean base District vs base_view_snapshot.npz."""
  if not SNAPSHOT_NPZ_PATH.exists():
    raise FileNotFoundError(f'Missing snapshot: {SNAPSHOT_NPZ_PATH}')

  inputs = load_practice_inputs(sky_model='isotropic', problem_size='base')
  district = inputs.geometry_radiation.district
  config = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)

  geometry_model.run_geometry_model(district, config)
  cells = _collect_cells(district)
  n_cells = len(cells)

  with np.load(SNAPSHOT_NPZ_PATH, allow_pickle=False) as snap:
    ref_patch_data = snap['patch_data']
    ref_a_all = snap['a_all']
    ref_cos_zenith = snap['cosine_zenith_patches']
    ref_is_shared_wall = snap['is_shared_wall']
    ref_viewed_labels = snap['viewed_labels']
    ref_transmissivity = snap['transmissivity_patches']
    ref_weights = snap['weights_sky_patches']
    ref_vf = snap['view_factors']

  n_patches = int(ref_patch_data.shape[0])
  n_sky_patches = n_patches // 2

  # 1. Exact check: is_shared_wall (N = 1416)
  shared_mismatches = 0
  first_shared_mismatch = None
  for i, cell in enumerate(cells):
    got_val = bool(cell.is_shared_wall)
    ref_val = bool(ref_is_shared_wall[i])
    if got_val != ref_val:
      shared_mismatches += 1
      if first_shared_mismatch is None:
        first_shared_mismatch = {'index': i, 'got': got_val, 'ref': ref_val}

  # 2. Exact check: viewed_surfaces decoded (-1:'self', -2:'sky', -3:'sink', -4:None, 0..N-1 int)
  viewed_mismatches = 0
  first_viewed_mismatch = None
  total_viewed_entries = n_cells * n_patches
  for i, cell in enumerate(cells):
    got_row = cell.viewed_surfaces
    if len(got_row) != n_patches:
      raise AssertionError(f'cell[{i}].viewed_surfaces length {len(got_row)} != {n_patches}')
    ref_row = ref_viewed_labels[i]
    for p_idx in range(n_patches):
      ref_code = int(ref_row[p_idx])
      ref_decoded = DECODE_LABEL[ref_code] if ref_code < 0 else ref_code
      got_val = got_row[p_idx]
      if isinstance(got_val, np.integer):
        got_cmp = int(got_val)
      else:
        got_cmp = got_val
      if type(got_cmp) is not type(ref_decoded) or got_cmp != ref_decoded:
        viewed_mismatches += 1
        if first_viewed_mismatch is None:
          first_viewed_mismatch = {
            'index': [i, p_idx],
            'got': repr(got_val),
            'ref': repr(ref_decoded),
          }

  # 3. Numeric array checks from District and reconstructed Cell attributes
  got_patch_data = np.asarray(district.patches_data['patch_data'])
  got_a_all = np.asarray(district.patches_data['a_all'])
  got_cos_zenith = np.asarray(district.patches_data['cosine_zenith_patches'])
  got_weights_district = np.asarray(district.patches_data['weights_sky_patches'])
  got_weights_cells = np.column_stack([np.asarray(c.weights_sky_patches) for c in cells])
  got_transmissivity = np.vstack([np.asarray(c.transmissivity_patches) for c in cells])
  got_vf = np.asarray(district.urban_surfaces_view_factors.values)

  # Check metadata & surface_index consistency
  assert int(district.patches_data['n_patches']) == n_patches
  assert int(district.patches_data['n_sky_patches']) == n_sky_patches
  assert district.patches_data['resolution'] == config.resolution
  surf_idx_map = district.urban_surfaces_view_factors.surface_index
  assert surf_idx_map['Sink'] == n_cells
  assert surf_idx_map['Sky'] == n_cells + 1
  for i, cell in enumerate(cells):
    assert surf_idx_map[str(cell.id)] == i
  assert np.array_equal(got_weights_district, got_weights_cells)

  numeric_checks = {
    'patch_data': _compare_numeric_array('patch_data', got_patch_data, ref_patch_data, atol=1e-8, rtol=1e-9),
    'a_all': _compare_numeric_array('a_all', got_a_all, ref_a_all, atol=1e-8, rtol=1e-9),
    'cosine_zenith_patches': _compare_numeric_array(
      'cosine_zenith_patches', got_cos_zenith, ref_cos_zenith, atol=1e-8, rtol=1e-9
    ),
    'weights_sky_patches': _compare_numeric_array(
      'weights_sky_patches', got_weights_district, ref_weights, atol=1e-8, rtol=1e-9
    ),
    'transmissivity_patches': _compare_numeric_array(
      'transmissivity_patches', got_transmissivity, ref_transmissivity, atol=1e-6, rtol=1e-6
    ),
    'view_factors': _compare_numeric_array('view_factors', got_vf, ref_vf, atol=1e-4, rtol=1e-6),
  }

  total_nan = sum(v['nan_count'] for v in numeric_checks.values())
  total_inf = sum(v['inf_count'] for v in numeric_checks.values())
  all_passed = (
    shared_mismatches == 0
    and viewed_mismatches == 0
    and total_nan == 0
    and total_inf == 0
    and all(v['passed'] for v in numeric_checks.values())
  )

  report = {
    'snapshot_path': str(SNAPSHOT_NPZ_PATH),
    'dimensions': {
      'n_cells': n_cells,
      'n_patches': n_patches,
      'n_sky_patches': n_sky_patches,
      'viewed_entries': total_viewed_entries,
    },
    'exact_checks': {
      'is_shared_wall': {
        'total': n_cells,
        'mismatches': shared_mismatches,
        'first_mismatch': first_shared_mismatch,
        'passed': shared_mismatches == 0,
      },
      'viewed_surfaces': {
        'total': total_viewed_entries,
        'mismatches': viewed_mismatches,
        'first_mismatch': first_viewed_mismatch,
        'passed': viewed_mismatches == 0,
      },
    },
    'numeric_checks': numeric_checks,
    'total_nan_count': total_nan,
    'total_inf_count': total_inf,
    'passed': all_passed,
  }

  print('=== Stage 3: Micro-Snapshot Verification (base_view_snapshot.npz) ===')
  print(f"  is_shared_wall mismatches:  {shared_mismatches} / {n_cells}")
  print(f"  viewed_surfaces mismatches: {viewed_mismatches} / {total_viewed_entries}")
  for name, res in numeric_checks.items():
    print(
      f"  {name:24s}: max_abs={res['max_abs_err']:.3e}, "
      f"max_rel={res['max_rel_err']:.3e}, exceed={res['exceed_count']}, "
      f"NaN={res['nan_count']}, Inf={res['inf_count']}, passed={res['passed']}"
    )
  print(f'  Stage 3 PASSED: {all_passed}')

  if not all_passed:
    raise SystemExit('Stage 3 micro-snapshot verification FAILED!')
  return report


def _run_cpp_view_once(problem_size: str) -> tuple[dict[str, float], dict[str, int]]:
  inputs = load_practice_inputs(sky_model='isotropic', problem_size=problem_size)
  district = inputs.geometry_radiation.district
  config = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)

  t0 = time.perf_counter()
  geometry_model.run_geometry_model(district, config)
  wall_s = time.perf_counter() - t0

  timings = dict(geometry_model.LAST_VIEW_TIMINGS)
  timings['T_pack_s'] = timings['T_pack_in_s'] + timings['T_unpack_out_s']
  timings['wall_total_s'] = wall_s

  n_cells = sum(len(s.cells or []) for s in district.urban_surfaces)
  dims = {
    'n_surfaces': len(district.urban_surfaces),
    'n_cells': n_cells,
    'n_patches': int(district.patches_data['n_patches']),
  }
  return timings, dims


def _summarize_runs(runs: list[dict[str, float]]) -> dict:
  keys = ('T_pack_in_s', 'T_proc_cpp_s', 'T_unpack_out_s', 'T_pack_s', 'T_total_s', 'wall_total_s')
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


def benchmark_cpp_view() -> dict:
  """Stage 4.2: measure sequential C++17 View on base (1+5) and medium (1+3)."""
  if not PYTHON_PROFILE_PATH.exists():
    raise FileNotFoundError(f'Missing Python baseline JSON: {PYTHON_PROFILE_PATH}')

  py_profile = json.loads(PYTHON_PROFILE_PATH.read_text(encoding='utf-8'))

  specs = [
    ('base', 1, 5),
    ('medium', 1, 3),
  ]

  sizes_out: dict[str, dict] = {}
  print('\n=== Stage 4.2: Sequential C++17 View Benchmark ===')
  for size, n_warmup, n_reps in specs:
    print(f'--- Problem size: {size} ({n_warmup} warm-up + {n_reps} reps, verbose=False) ---')
    for _ in range(n_warmup):
      w_timings, dims = _run_cpp_view_once(size)
      print(
        f'  warm-up (discarded): T_total={w_timings["T_total_s"]:.4f}s '
        f'(T_pack={w_timings["T_pack_s"]:.4f}s, T_proc={w_timings["T_proc_cpp_s"]:.4f}s)'
      )

    raw_runs: list[dict[str, float]] = []
    for rep in range(n_reps):
      timings, dims = _run_cpp_view_once(size)
      raw_runs.append(timings)
      print(
        f'  rep {rep + 1}/{n_reps}: T_total={timings["T_total_s"]:.4f}s '
        f'(T_pack_in={timings["T_pack_in_s"]:.4f}s, '
        f'T_proc={timings["T_proc_cpp_s"]:.4f}s, '
        f'T_unpack={timings["T_unpack_out_s"]:.4f}s, '
        f'T_pack={timings["T_pack_s"]:.4f}s)'
      )

    summary = _summarize_runs(raw_runs)
    t_py_med = float(py_profile['sizes'][size]['summary_verbose_false']['total']['median_s'])
    t_cpp_total_med = summary['T_total_s']['median_s']
    t_cpp_proc_med = summary['T_proc_cpp_s']['median_s']
    t_cpp_pack_med = summary['T_pack_s']['median_s']

    g_lang_total = t_py_med / t_cpp_total_med
    g_lang_proc = t_py_med / t_cpp_proc_med

    sizes_out[size] = {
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
      f'  Summary ({size}): T_Python={t_py_med:.6f}s | '
      f'T_pack={t_cpp_pack_med:.6f}s + T_PROC={t_cpp_proc_med:.6f}s = '
      f'T_C++(1)={t_cpp_total_med:.6f}s | '
      f'G_lang_total={g_lang_total:.2f}x | G_lang_proc={g_lang_proc:.2f}x'
    )

  return sizes_out


def main() -> None:
  parser = argparse.ArgumentParser(description='Verify Stage 3 micro-snapshot and benchmark B1 View C++17.')
  parser.add_argument('--stage3-only', action='store_true', help='Run only Stage 3 micro-snapshot verification.')
  args = parser.parse_args()

  stage3_report = verify_stage3_micro_snapshot()
  if args.stage3_only:
    return

  bench_sizes = benchmark_cpp_view()
  payload = {
    'phase': 'B1_Hito_1_1_View_Cpp17_Sequential',
    'sky_model': 'isotropic',
    'stage3_micro_verification': stage3_report,
    'sizes': bench_sizes,
  }
  OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'\nSaved B1 View C++17 benchmark results to {OUTPUT_JSON_PATH}')


if __name__ == '__main__':
  main()
