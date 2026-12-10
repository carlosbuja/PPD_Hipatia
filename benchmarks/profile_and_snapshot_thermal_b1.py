"""Profile Hipatia Thermal stages (T_Python) and capture deterministic base snapshots.

Block 1 - Milestone 1.3:
1. Profiles uninstrumented Hipatia Thermal sequentially across 'base', 'medium',
   'large', and 'xlarge' for both 'isotropic' and 'anisotropic' sky models without
   modifying modules/, plus 1 stage-instrumented pass on 'base' and 'medium', saving
   results to benchmarks/results/b1_thermal_profile_python.json.
2. Captures deterministic input/output micro-snapshots on 'base' into
   .oracle_snapshots/thermal/base_thermal_<sky>_snapshot.npz (allow_pickle=False)
   and .oracle_snapshots/thermal/base_thermal_<sky>_flat.bin (little-endian C binary),
   verifying shapes, dtypes, byte sizes, and zero NaN/Inf on reload.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import struct
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import helpers.constants as cte
import modules.hipatia_thermal.hipatia_thermal as ht_mod
import modules.hipatia_thermal.long_wave_radiation as lwr_mod
import modules.hipatia_thermal.surface_balance as sb_mod
from practice.infrastructure.contracts import ThermalInput
from practice.infrastructure.data_io import load_coupling_inputs
from practice.infrastructure.input_loader import (
  DEFAULT_THERMAL_ROOT,
  PROBLEM_SIZES,
  _scale_thermal_inputs,
)

STAGE_NAMES = (
  'precompute_lu',
  'convolution',
  'longwave_rad_heat_flux',
  'surface_temperatures',
  'loop_and_convergence_overhead',
)

BIN_MAGIC = 0x4854484D  # 'HTHM'
BIN_VERSION = 1
HEADER_STRUCT = struct.Struct('<2I6Q4d')


def _detect_cpu_model() -> str:
  cpuinfo = Path('/proc/cpuinfo')
  if cpuinfo.exists():
    for line in cpuinfo.read_text(encoding='utf-8', errors='ignore').splitlines():
      if line.startswith('model name'):
        return line.split(':', 1)[1].strip()
  return platform.processor() or platform.machine()


def _sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
      h.update(chunk)
  return h.hexdigest()


def _load_thermal_case(sky_model: str, size: str) -> ThermalInput:
  arrays, meta = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / sky_model / 'input', verify=True)
  factor = PROBLEM_SIZES[size]['thermal_factor']
  if factor > 1:
    arrays, meta = _scale_thermal_inputs(arrays, meta, factor)
  return ThermalInput(arrays=arrays, metadata=meta)


def _run_clean_thermal_once(thermal_input: ThermalInput) -> tuple[dict[str, np.ndarray], float]:
  t0 = time.perf_counter()
  out = ht_mod.run_hipatia_thermal(thermal_input)
  dt = time.perf_counter() - t0
  return out.arrays, dt


def _run_instrumented_stages_once(thermal_input: ThermalInput) -> dict[str, float]:
  """Temporarily instrument LongWaveRadiation and SurfaceBalance without editing modules/."""
  stage_acc = {
    'precompute_lu': 0.0,
    'convolution': 0.0,
    'longwave_rad_heat_flux': 0.0,
    'surface_temperatures': 0.0,
  }

  orig_lwr_init = lwr_mod.LongWaveRadiation.__init__
  orig_lwr_rad = lwr_mod.LongWaveRadiation.rad_heat_flux
  orig_sb_conv = sb_mod.SurfaceBalance.convolution
  orig_sb_temp = sb_mod.SurfaceBalance.surface_temperatures
  orig_ht_sp = ht_mod.sp

  class _TimedSparseShim:
    def __init__(self, real_sp):
      self._real = real_sp

    def csc_matrix(self, *args, **kwargs):
      t0 = time.perf_counter()
      res = self._real.csc_matrix(*args, **kwargs)
      stage_acc['precompute_lu'] += time.perf_counter() - t0
      return res

    def __getattr__(self, name):
      return getattr(self._real, name)

  def timed_lwr_init(self, NumSurf, FF, eps):
    t0 = time.perf_counter()
    try:
      return orig_lwr_init(self, NumSurf, FF, eps)
    finally:
      stage_acc['precompute_lu'] += time.perf_counter() - t0

  def timed_lwr_rad(self, Ts_o, sky_heat_flux, ground_heat_flux):
    t0 = time.perf_counter()
    try:
      return orig_lwr_rad(self, Ts_o, sky_heat_flux, ground_heat_flux)
    finally:
      stage_acc['longwave_rad_heat_flux'] += time.perf_counter() - t0

  def timed_sb_conv(self, Ts_i, Ts_o, qs_i, qs_o, p):
    t0 = time.perf_counter()
    try:
      return orig_sb_conv(self, Ts_i, Ts_o, qs_i, qs_o, p)
    finally:
      stage_acc['convolution'] += time.perf_counter() - t0

  def timed_sb_temp(self, Tinf_i, Tinf_o, hc_i, hc_o, qrd_o, h_i, h_o):
    t0 = time.perf_counter()
    try:
      return orig_sb_temp(self, Tinf_i, Tinf_o, hc_i, hc_o, qrd_o, h_i, h_o)
    finally:
      stage_acc['surface_temperatures'] += time.perf_counter() - t0

  try:
    if orig_ht_sp is not None:
      ht_mod.sp = _TimedSparseShim(orig_ht_sp)
    lwr_mod.LongWaveRadiation.__init__ = timed_lwr_init
    lwr_mod.LongWaveRadiation.rad_heat_flux = timed_lwr_rad
    sb_mod.SurfaceBalance.convolution = timed_sb_conv
    sb_mod.SurfaceBalance.surface_temperatures = timed_sb_temp

    t_tot0 = time.perf_counter()
    out = ht_mod.run_hipatia_thermal(thermal_input)
    total_s = time.perf_counter() - t_tot0
  finally:
    ht_mod.sp = orig_ht_sp
    lwr_mod.LongWaveRadiation.__init__ = orig_lwr_init
    lwr_mod.LongWaveRadiation.rad_heat_flux = orig_lwr_rad
    sb_mod.SurfaceBalance.convolution = orig_sb_conv
    sb_mod.SurfaceBalance.surface_temperatures = orig_sb_temp

  sub_sum = sum(stage_acc.values())
  overhead = max(0.0, total_s - sub_sum)
  niters = out.arrays['number_iterations']
  res = {
    'precompute_lu_s': round(stage_acc['precompute_lu'], 6),
    'convolution_s': round(stage_acc['convolution'], 6),
    'longwave_rad_heat_flux_s': round(stage_acc['longwave_rad_heat_flux'], 6),
    'surface_temperatures_s': round(stage_acc['surface_temperatures'], 6),
    'loop_and_convergence_overhead_s': round(overhead, 6),
    'instrumented_total_s': round(total_s, 6),
    'total_fixed_point_iterations': int(np.sum(niters)),
    'mean_iterations_per_step': round(float(np.mean(niters)), 4),
    'min_iterations_per_step': int(np.min(niters)),
    'max_iterations_per_step': int(np.max(niters)),
  }
  for st in STAGE_NAMES:
    res[f'{st}_pct'] = round(100.0 * res[f'{st}_s'] / total_s, 2) if total_s > 0.0 else 0.0
  return res


def _summarize_totals(times_s: list[float]) -> dict[str, float]:
  return {
    'median_s': round(statistics.median(times_s), 6),
    'mean_s': round(statistics.mean(times_s), 6),
    'min_s': round(min(times_s), 6),
    'max_s': round(max(times_s), 6),
  }


def profile_thermal() -> dict:
  """Profile clean uninstrumented Hipatia Thermal across base..xlarge + stages on base/medium."""
  specs = [
    ('base', 5, True),
    ('medium', 3, True),
    ('large', 3, False),
    ('xlarge', 2, False),
  ]
  results: dict[str, dict[str, dict]] = {}

  for size, n_reps, include_stages in specs:
    results[size] = {}
    for sky_model in ('isotropic', 'anisotropic'):
      thermal_input = _load_thermal_case(sky_model, size)
      arrays = thermal_input.arrays
      dims = {
        'n_cells': int(len(arrays['emissivity'])),
        'n_steps': int(len(arrays['outdoor_air_temperature'])),
        'n_coeff_rows': int(arrays['coefficient_a_ctf_flip'].shape[0]),
        'n_coeff': int(arrays['number_coefficients_ctf'].item()),
        'n_roots': int(arrays['number_roots_maximum'].item()),
        'ff_nnz': int(np.count_nonzero(arrays['view_factor_matrix'])),
      }

      print(
        f'=== Profiling Hipatia Thermal ({size}, {sky_model}, N_th={dims["n_cells"]}): '
        f'1 warm-up + {n_reps} reps ==='
      )
      _, w_dt = _run_clean_thermal_once(thermal_input)
      print(f'  warm-up (discarded): {w_dt:.4f}s')

      rep_times: list[float] = []
      last_out = None
      for rep in range(n_reps):
        last_out, dt = _run_clean_thermal_once(thermal_input)
        rep_times.append(dt)
        print(f'  rep {rep + 1}/{n_reps}: {dt:.4f}s')

      assert last_out is not None
      niters = last_out['number_iterations']
      entry: dict = {
        'dimensions': dims,
        'warmup_runs': 1,
        'n_repetitions': n_reps,
        'raw_runs_s': [round(t, 6) for t in rep_times],
        'total': _summarize_totals(rep_times),
        'iterations': {
          'total_fixed_point_iterations': int(np.sum(niters)),
          'mean_per_step': round(float(np.mean(niters)), 4),
          'min_per_step': int(np.min(niters)),
          'max_per_step': int(np.max(niters)),
          'all_converged_indoor': bool(np.all(last_out['convergence_indoor'])),
          'all_converged_outdoor': bool(np.all(last_out['convergence_outdoor'])),
        },
      }
      if include_stages:
        stage_info = _run_instrumented_stages_once(thermal_input)
        entry['stage_breakdown'] = stage_info
        print(
          f'  stages ({size}, {sky_model}): '
          f'lu={stage_info["precompute_lu_s"]:.4f}s ({stage_info["precompute_lu_pct"]:.1f}%), '
          f'conv={stage_info["convolution_s"]:.4f}s ({stage_info["convolution_pct"]:.1f}%), '
          f'rad={stage_info["longwave_rad_heat_flux_s"]:.4f}s ({stage_info["longwave_rad_heat_flux_pct"]:.1f}%), '
          f'surf={stage_info["surface_temperatures_s"]:.4f}s ({stage_info["surface_temperatures_pct"]:.1f}%), '
          f'loop={stage_info["loop_and_convergence_overhead_s"]:.4f}s ({stage_info["loop_and_convergence_overhead_pct"]:.1f}%)'
        )

      results[size][sky_model] = entry

  out_path = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_thermal_profile_python.json'
  out_path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    'phase': 'B1_Hito_1_3_Thermal_Python_Profile',
    'cpu_model': _detect_cpu_model(),
    'openblas_num_threads': os.environ.get('OPENBLAS_NUM_THREADS', ''),
    'sizes': results,
  }
  out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'Saved Thermal profile JSON to {out_path}')
  return payload


def capture_and_verify_base_snapshot(sky_model: str) -> dict:
  """Capture base Thermal inputs and Python reference outputs into .npz and flat .bin."""
  thermal_input = _load_thermal_case(sky_model, 'base')
  out_arrays, _ = _run_clean_thermal_once(thermal_input)

  in_arrays = thermal_input.arrays
  n_cells = int(len(in_arrays['emissivity']))
  n_steps = int(len(in_arrays['outdoor_air_temperature']))
  n_coeff_rows = int(in_arrays['coefficient_a_ctf_flip'].shape[0])
  n_coeff = int(in_arrays['number_coefficients_ctf'].item())
  n_roots = int(in_arrays['number_roots_maximum'].item())
  max_iterations = 100
  hc_indoor = float(in_arrays['indoor_convective_coefficient'].item())
  hc_outdoor = float(in_arrays['outdoor_convective_coefficient'].item())
  sigma = float(cte.SIGMA)
  rel_tol_pct = 0.05

  npz_dict = {
    'sigma': np.float64(sigma),
    'rel_tol_pct': np.float64(rel_tol_pct),
    'max_iterations': np.int64(max_iterations),
    'number_roots_maximum': np.float64(n_roots),
    'number_coefficients_ctf': np.int64(n_coeff),
    'indoor_convective_coefficient': np.float64(hc_indoor),
    'outdoor_convective_coefficient': np.float64(hc_outdoor),
    'coefficient_a_ctf_flip': np.ascontiguousarray(in_arrays['coefficient_a_ctf_flip'], dtype=np.float64),
    'coefficient_b_ctf_flip': np.ascontiguousarray(in_arrays['coefficient_b_ctf_flip'], dtype=np.float64),
    'coefficient_c_ctf_flip': np.ascontiguousarray(in_arrays['coefficient_c_ctf_flip'], dtype=np.float64),
    'coefficient_d_ctf_flip': np.ascontiguousarray(in_arrays['coefficient_d_ctf_flip'], dtype=np.float64),
    'coefficient_a0': np.ascontiguousarray(in_arrays['coefficient_a0'], dtype=np.float64),
    'coefficient_b0': np.ascontiguousarray(in_arrays['coefficient_b0'], dtype=np.float64),
    'coefficient_c0': np.ascontiguousarray(in_arrays['coefficient_c0'], dtype=np.float64),
    'emissivity': np.ascontiguousarray(in_arrays['emissivity'], dtype=np.float64),
    'view_factor_matrix': np.ascontiguousarray(in_arrays['view_factor_matrix'], dtype=np.float64),
    'indoor_air_temperature': np.ascontiguousarray(in_arrays['indoor_air_temperature'], dtype=np.float64),
    'outdoor_air_temperature': np.ascontiguousarray(in_arrays['outdoor_air_temperature'], dtype=np.float64),
    'solar_global_irradiance': np.ascontiguousarray(in_arrays['solar_global_irradiance'], dtype=np.float64),
    'sky_irradiance_eps': np.ascontiguousarray(in_arrays['sky_irradiance_eps'], dtype=np.float64),
    'ground_irradiance_eps': np.ascontiguousarray(in_arrays['ground_irradiance_eps'], dtype=np.float64),
    'surface_temperature_indoor': np.ascontiguousarray(out_arrays['surface_temperature_indoor'], dtype=np.float64),
    'surface_temperature_outdoor': np.ascontiguousarray(out_arrays['surface_temperature_outdoor'], dtype=np.float64),
    'surface_heat_flux_indoor': np.ascontiguousarray(out_arrays['surface_heat_flux_indoor'], dtype=np.float64),
    'surface_heat_flux_outdoor': np.ascontiguousarray(out_arrays['surface_heat_flux_outdoor'], dtype=np.float64),
    'surface_radiant_heat_flux': np.ascontiguousarray(out_arrays['surface_radiant_heat_flux'], dtype=np.float64),
    'surface_long_radiant_heat_flux': np.ascontiguousarray(out_arrays['surface_long_radiant_heat_flux'], dtype=np.float64),
    'surface_radiosity': np.ascontiguousarray(out_arrays['surface_radiosity'], dtype=np.float64),
    'number_iterations': np.ascontiguousarray(out_arrays['number_iterations'], dtype=np.int32),
    'convergence_indoor': np.ascontiguousarray(out_arrays['convergence_indoor'], dtype=bool),
    'convergence_outdoor': np.ascontiguousarray(out_arrays['convergence_outdoor'], dtype=bool),
  }

  snap_dir = PROJECT_ROOT / '.oracle_snapshots' / 'thermal'
  snap_dir.mkdir(parents=True, exist_ok=True)
  npz_path = snap_dir / f'base_thermal_{sky_model}_snapshot.npz'
  bin_path = snap_dir / f'base_thermal_{sky_model}_flat.bin'

  np.savez(npz_path, allow_pickle=False, **npz_dict)

  expected_specs = {
    'sigma': ((), np.float64),
    'rel_tol_pct': ((), np.float64),
    'max_iterations': ((), np.int64),
    'number_roots_maximum': ((), np.float64),
    'number_coefficients_ctf': ((), np.int64),
    'indoor_convective_coefficient': ((), np.float64),
    'outdoor_convective_coefficient': ((), np.float64),
    'coefficient_a_ctf_flip': ((n_coeff_rows, n_cells), np.float64),
    'coefficient_b_ctf_flip': ((n_coeff_rows, n_cells), np.float64),
    'coefficient_c_ctf_flip': ((n_coeff_rows, n_cells), np.float64),
    'coefficient_d_ctf_flip': ((n_coeff_rows, n_cells), np.float64),
    'coefficient_a0': ((n_cells,), np.float64),
    'coefficient_b0': ((n_cells,), np.float64),
    'coefficient_c0': ((n_cells,), np.float64),
    'emissivity': ((n_cells,), np.float64),
    'view_factor_matrix': ((n_cells, n_cells), np.float64),
    'indoor_air_temperature': ((n_steps,), np.float64),
    'outdoor_air_temperature': ((n_steps,), np.float64),
    'solar_global_irradiance': ((n_steps, n_cells), np.float64),
    'sky_irradiance_eps': ((n_steps, n_cells), np.float64),
    'ground_irradiance_eps': ((n_steps, n_cells), np.float64),
    'surface_temperature_indoor': ((n_steps, n_cells), np.float64),
    'surface_temperature_outdoor': ((n_steps, n_cells), np.float64),
    'surface_heat_flux_indoor': ((n_steps, n_cells), np.float64),
    'surface_heat_flux_outdoor': ((n_steps, n_cells), np.float64),
    'surface_radiant_heat_flux': ((n_steps, n_cells), np.float64),
    'surface_long_radiant_heat_flux': ((n_steps, n_cells), np.float64),
    'surface_radiosity': ((n_steps, n_cells), np.float64),
    'number_iterations': ((n_steps,), np.int32),
    'convergence_indoor': ((n_steps,), bool),
    'convergence_outdoor': ((n_steps,), bool),
  }

  nan_count = 0
  inf_count = 0
  with np.load(npz_path, allow_pickle=False) as loaded:
    if set(loaded.files) != set(expected_specs.keys()):
      raise RuntimeError(f'Key mismatch in reloaded npz: {loaded.files}')
    for key, (exp_shape, exp_dtype) in expected_specs.items():
      arr = loaded[key]
      if arr.shape != exp_shape:
        raise RuntimeError(f'Shape mismatch for {key}: got {arr.shape}, expected {exp_shape}')
      if arr.dtype != exp_dtype:
        raise RuntimeError(f'Dtype mismatch for {key}: got {arr.dtype}, expected {exp_dtype}')
      if np.issubdtype(arr.dtype, np.floating):
        nan_count += int(np.isnan(arr).sum())
        inf_count += int(np.isinf(arr).sum())

  if nan_count != 0 or inf_count != 0:
    raise RuntimeError(f'Invalid values in snapshot {sky_model}: NaN={nan_count}, Inf={inf_count}')

  body_order = [
    ('coefficient_a_ctf_flip', '<f8'),
    ('coefficient_b_ctf_flip', '<f8'),
    ('coefficient_c_ctf_flip', '<f8'),
    ('coefficient_d_ctf_flip', '<f8'),
    ('coefficient_a0', '<f8'),
    ('coefficient_b0', '<f8'),
    ('coefficient_c0', '<f8'),
    ('emissivity', '<f8'),
    ('view_factor_matrix', '<f8'),
    ('indoor_air_temperature', '<f8'),
    ('outdoor_air_temperature', '<f8'),
    ('solar_global_irradiance', '<f8'),
    ('sky_irradiance_eps', '<f8'),
    ('ground_irradiance_eps', '<f8'),
    ('surface_temperature_indoor', '<f8'),
    ('surface_temperature_outdoor', '<f8'),
    ('surface_heat_flux_indoor', '<f8'),
    ('surface_heat_flux_outdoor', '<f8'),
    ('surface_radiant_heat_flux', '<f8'),
    ('surface_long_radiant_heat_flux', '<f8'),
    ('surface_radiosity', '<f8'),
    ('number_iterations', '<i4'),
    ('convergence_indoor', '|u1'),
    ('convergence_outdoor', '|u1'),
  ]

  header_bytes = HEADER_STRUCT.pack(
    BIN_MAGIC,
    BIN_VERSION,
    n_cells,
    n_steps,
    n_coeff_rows,
    n_coeff,
    n_roots,
    max_iterations,
    hc_indoor,
    hc_outdoor,
    sigma,
    rel_tol_pct,
  )

  expected_bin_bytes = len(header_bytes)
  with bin_path.open('wb') as bf:
    bf.write(header_bytes)
    for name, le_dtype in body_order:
      arr = npz_dict[name]
      if le_dtype == '|u1':
        arr_le = np.ascontiguousarray(arr.astype(np.uint8), dtype='|u1')
      else:
        arr_le = np.ascontiguousarray(arr, dtype=le_dtype)
      raw = arr_le.tobytes(order='C')
      bf.write(raw)
      expected_bin_bytes += len(raw)

  actual_bin_bytes = bin_path.stat().st_size
  if actual_bin_bytes != expected_bin_bytes:
    raise RuntimeError(f'Binary size mismatch: got {actual_bin_bytes}, expected {expected_bin_bytes}')

  with bin_path.open('rb') as bf:
    unpacked = HEADER_STRUCT.unpack(bf.read(HEADER_STRUCT.size))
    assert unpacked[0] == BIN_MAGIC and unpacked[1] == BIN_VERSION
    assert unpacked[2:8] == (n_cells, n_steps, n_coeff_rows, n_coeff, n_roots, max_iterations)

  meta = {
    'sky_model': sky_model,
    'dimensions': {
      'n_cells': n_cells,
      'n_steps': n_steps,
      'n_coeff_rows': n_coeff_rows,
      'n_coeff': n_coeff,
      'n_roots': n_roots,
    },
    'verification': {
      'allow_pickle': False,
      'nan_count': nan_count,
      'inf_count': inf_count,
      'all_shapes_and_dtypes_verified': True,
    },
    'files': {
      'npz_path': str(npz_path),
      'npz_bytes': npz_path.stat().st_size,
      'npz_sha256': _sha256_file(npz_path),
      'bin_path': str(bin_path),
      'bin_bytes': actual_bin_bytes,
      'bin_sha256': _sha256_file(bin_path),
    },
  }
  print(f'Saved and verified NPZ ({sky_model}): {npz_path} ({meta["files"]["npz_bytes"]} bytes)')
  print(f'Saved and verified BIN ({sky_model}): {bin_path} ({meta["files"]["bin_bytes"]} bytes)')
  return meta


def main() -> None:
  profile_thermal()
  for sky_model in ('isotropic', 'anisotropic'):
    capture_and_verify_base_snapshot(sky_model)


if __name__ == '__main__':
  main()
