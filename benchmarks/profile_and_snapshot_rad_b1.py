"""Profile Hipatia Rad stages (T_Python) and capture deterministic base snapshots.

Block 1 - Milestone 1.2:
1. Profiles all 6 stages of Hipatia Rad sequentially on 'base' and 'medium'
   across 'isotropic' and 'anisotropic' sky models without modifying modules/,
   saving results to benchmarks/results/b1_rad_profile_python.json.
2. Captures deterministic input/output micro-snapshots on 'base' into
   .oracle_snapshots/rad/base_rad_<sky>_snapshot.npz (allow_pickle=False) and
   .oracle_snapshots/rad/base_rad_<sky>_flat.bin (little-endian flat C binary),
   verifying shapes, dtypes, byte sizes, and zero NaN/Inf on reload.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import platform
import statistics
import struct
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import helpers.constants as cte
from modules.hipatia_rad.annual_cell_shading_metrics import calculate_annual_cell_shading_metrics
from modules.hipatia_rad.beam_irradiance import calculate_beam_irradiance
from modules.hipatia_rad.diffuse_irradiance import (
  calculate_diffuse_irradiance_anisotropic_perez,
  calculate_diffuse_irradiance_isotropic,
)
from modules.hipatia_rad.energy_balance import calculate_energy_balance
from modules.hipatia_rad.global_irradiance import calculate_global_irradiance
from modules.hipatia_rad.hipatia_rad import run_hipatia_rad
from modules.hipatia_rad.reflected_irradiance import calculate_reflected_irradiance
from practice.infrastructure.input_loader import load_practice_inputs
from practice.infrastructure.output_reference import METRIC_NAMES
from practice.student.geometry_model import run_geometry_model

STAGE_NAMES = (
  'calculate_beam_irradiance',
  'calculate_diffuse_irradiance',
  'calculate_reflected_irradiance',
  'calculate_global_irradiance',
  'calculate_annual_cell_shading_metrics',
  'calculate_energy_balance',
)

BEAM_MODE_MAP = {
  'euclidean': 0,
  'angular': 1,
  'average': 2,
}

SKY_MODEL_MAP = {
  'isotropic': 0,
  'anisotropic-perez': 1,
}

DAYS_PER_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
HOURS_PER_DAY = 24

BIN_MAGIC = 0x48524144  # 'HRAD'
BIN_VERSION = 1


def _detect_cpu_model() -> str:
  cpuinfo = Path('/proc/cpuinfo')
  if cpuinfo.exists():
    for line in cpuinfo.read_text(encoding='utf-8', errors='ignore').splitlines():
      if line.startswith('model name'):
        return line.split(':', 1)[1].strip()
  return platform.processor() or platform.machine()


def _prepare_geometry_district(sky_model: str, problem_size: str):
  inputs = load_practice_inputs(sky_model=sky_model, problem_size=problem_size)
  district = inputs.geometry_radiation.district
  geom_cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
  rad_cfg = replace(inputs.geometry_radiation.radiation, save_outputs=False)
  run_geometry_model(district, geom_cfg)
  return district, rad_cfg


def _run_instrumented_rad_once(district, rad_cfg, verbose: bool) -> tuple[dict[str, float], str]:
  """Execute the 6 Hipatia Rad stages on a geometry-ready District with per-stage timing."""
  weather = district.boundaries_weather_data
  solar_az = weather['solar_az']
  solar_elev = weather['solar_elev']
  beam_horiz = weather['beam_horiz']
  diffuse_horiz = weather['diffuse_horiz']
  patches = district.patches_data['patch_data']

  timings: dict[str, float] = {}
  stdout_buf = io.StringIO()

  with contextlib.redirect_stdout(stdout_buf) if verbose else contextlib.nullcontext():
    t_total_0 = time.perf_counter()

    t0 = time.perf_counter()
    calculate_beam_irradiance(
      rad_cfg.beam_rad_mode,
      district,
      patches,
      solar_az,
      solar_elev,
      beam_horiz,
      rad_cfg.min_solar_elevation,
    )
    timings['calculate_beam_irradiance'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if rad_cfg.sky_model == 'anisotropic-perez':
      calculate_diffuse_irradiance_anisotropic_perez(
        district,
        patches,
        diffuse_horiz,
        beam_horiz,
        solar_az,
        solar_elev,
        rad_cfg.min_solar_elevation,
        block_size=None,
        store_luminance=False,
      )
    else:
      calculate_diffuse_irradiance_isotropic(
        district,
        diffuse_horiz,
        solar_elev,
        rad_cfg.min_solar_elevation,
      )
    timings['calculate_diffuse_irradiance'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    calculate_reflected_irradiance(district)
    timings['calculate_reflected_irradiance'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    calculate_global_irradiance(district)
    timings['calculate_global_irradiance'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    calculate_annual_cell_shading_metrics(district)
    timings['calculate_annual_cell_shading_metrics'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    calculate_energy_balance(district, rad_cfg.min_solar_elevation, verbose)
    timings['calculate_energy_balance'] = time.perf_counter() - t0

    timings['total_s'] = time.perf_counter() - t_total_0

  return timings, stdout_buf.getvalue()


def _summarize_runs(runs: list[dict[str, float]]) -> dict:
  """Compute median, mean, min, max, and stage percentage breakdown across repetitions."""
  totals = [r['total_s'] for r in runs]
  total_median = statistics.median(totals)
  total_mean = statistics.mean(totals)

  stages_summary = {}
  for stage in STAGE_NAMES:
    vals = [r[stage] for r in runs]
    med = statistics.median(vals)
    avg = statistics.mean(vals)
    stages_summary[stage] = {
      'median_s': round(med, 6),
      'mean_s': round(avg, 6),
      'min_s': round(min(vals), 6),
      'max_s': round(max(vals), 6),
      'pct_of_total_median': round(100.0 * med / total_median, 2),
      'pct_of_total_mean': round(100.0 * avg / total_mean, 2),
    }

  total_summary = {
    'median_s': round(total_median, 6),
    'mean_s': round(total_mean, 6),
    'min_s': round(min(totals), 6),
    'max_s': round(max(totals), 6),
  }

  return {
    'n_repetitions': len(runs),
    'raw_runs_s': [{k: round(v, 6) for k, v in r.items()} for r in runs],
    'total': total_summary,
    'stages': stages_summary,
  }


def profile_rad_stages() -> dict:
  """Profile Hipatia Rad on base (1+3 + 1 verbose) and medium (1+2) for iso/aniso."""
  specs = [
    ('base', 3, True),
    ('medium', 2, False),
  ]
  results: dict[str, dict[str, dict]] = {}

  for size, n_reps, include_verbose in specs:
    results[size] = {}
    for sky_model in ('isotropic', 'anisotropic'):
      district, rad_cfg = _prepare_geometry_district(sky_model, size)
      cells = [c for s in district.urban_surfaces for c in (s.cells or [])]
      dims = {
        'n_surfaces': len(district.urban_surfaces),
        'n_cells': len(cells),
        'n_patches': int(district.patches_data['n_patches']),
        'n_timesteps': int(len(district.boundaries_weather_data['beam_horiz'])),
      }

      print(
        f'=== Profiling Hipatia Rad ({size}, {sky_model}): '
        f'1 warm-up + {n_reps} reps (verbose=False) ==='
      )
      _run_instrumented_rad_once(district, rad_cfg, verbose=False)  # discarded warm-up

      rep_runs: list[dict[str, float]] = []
      for rep in range(n_reps):
        timings, _ = _run_instrumented_rad_once(district, rad_cfg, verbose=False)
        rep_runs.append(timings)
        print(
          f'  rep {rep + 1}/{n_reps}: total={timings["total_s"]:.4f}s | '
          + ' '.join(f'{s.replace("calculate_", "")}={timings[s]:.4f}s' for s in STAGE_NAMES)
        )

      summary = _summarize_runs(rep_runs)
      entry: dict = {
        'dimensions': dims,
        'beam_rad_mode': rad_cfg.beam_rad_mode,
        'sky_model_cfg': rad_cfg.sky_model,
        'min_solar_elevation': float(rad_cfg.min_solar_elevation),
        'warmup_runs': 1,
        'summary_verbose_false': summary,
      }

      if include_verbose:
        print(f'=== Profiling Hipatia Rad ({size}, {sky_model}): 1 run (verbose=True) ===')
        v_timings, v_stdout = _run_instrumented_rad_once(district, rad_cfg, verbose=True)
        base_med = summary['total']['median_s']
        base_mean = summary['total']['mean_s']
        entry['verbose_true_run'] = {
          'timings_s': {k: round(v, 6) for k, v in v_timings.items()},
          'overhead_vs_median_s': round(v_timings['total_s'] - base_med, 6),
          'overhead_vs_median_pct': round(100.0 * (v_timings['total_s'] - base_med) / base_med, 2),
          'overhead_vs_mean_s': round(v_timings['total_s'] - base_mean, 6),
          'overhead_vs_mean_pct': round(100.0 * (v_timings['total_s'] - base_mean) / base_mean, 2),
          'captured_stdout': v_stdout,
        }
        print(
          f'  verbose=True: total={v_timings["total_s"]:.4f}s '
          f'(overhead vs median={entry["verbose_true_run"]["overhead_vs_median_s"]:+.4f}s / '
          f'{entry["verbose_true_run"]["overhead_vs_median_pct"]:+.2f}%)'
        )

      results[size][sky_model] = entry

  out_path = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_rad_profile_python.json'
  out_path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    'phase': 'B1_Hito_1_2_Rad_Python_Profile',
    'cpu_model': _detect_cpu_model(),
    'sizes': results,
  }
  out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'Saved Rad profile JSON to {out_path}')
  return payload


def _sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
      h.update(chunk)
  return h.hexdigest()


def capture_and_verify_base_snapshot(sky_model: str) -> dict:
  """Extract geometry-ready Rad inputs and official Rad outputs on base into .npz and .bin."""
  district, rad_cfg = _prepare_geometry_district(sky_model, 'base')
  run_hipatia_rad(
    district,
    rad_cfg.beam_rad_mode,
    rad_cfg.sky_model,
    rad_cfg.min_solar_elevation,
    False,
    rad_cfg.output_path,
    False,
    store_luminance=False,
  )

  urban_surfaces = district.urban_surfaces
  n_surfaces = len(urban_surfaces)
  cells = []
  cell_surface_list = []
  terrain_first_cell_idx = -1
  terrain_reflectivities = []
  for s_idx, surf in enumerate(urban_surfaces):
    surf_cells = surf.cells or []
    if getattr(surf, 'type', None) == 'Terrain' and terrain_first_cell_idx < 0 and surf_cells:
      terrain_first_cell_idx = len(cells)
      terrain_reflectivities = [float(c.short_wave_reflectivity) for c in surf_cells]
    for cell in surf_cells:
      cells.append(cell)
      cell_surface_list.append(s_idx)

  n_cells = len(cells)
  n_patches = int(district.patches_data['n_patches'])
  weather = district.boundaries_weather_data
  solar_az_deg = np.ascontiguousarray(weather['solar_az'], dtype=np.float64)
  solar_elev_deg = np.ascontiguousarray(weather['solar_elev'], dtype=np.float64)
  beam_horiz = np.ascontiguousarray(weather['beam_horiz'], dtype=np.float64)
  diffuse_horiz = np.ascontiguousarray(weather['diffuse_horiz'], dtype=np.float64)
  n_timesteps = int(beam_horiz.shape[0])

  std_offsets = np.zeros(len(DAYS_PER_MONTH) + 1, dtype=np.uint64)
  np.cumsum([d * HOURS_PER_DAY for d in DAYS_PER_MONTH], out=std_offsets[1:])
  if n_timesteps == int(std_offsets[-1]):
    n_months = len(DAYS_PER_MONTH)
    hours_per_day = HOURS_PER_DAY
    month_hour_offsets = std_offsets
  else:
    n_months = 0
    hours_per_day = 0
    month_hour_offsets = np.empty((0,), dtype=np.uint64)

  surf_zenith = np.ascontiguousarray([float(s.normal_zenith_angle) for s in urban_surfaces], dtype=np.float64)
  cell_surface = np.ascontiguousarray(cell_surface_list, dtype=np.int32)
  cell_normals = np.ascontiguousarray([c.perimeter_polygon.normal for c in cells], dtype=np.float64)
  cell_areas = np.ascontiguousarray([float(c.perimeter_polygon.area) for c in cells], dtype=np.float64)
  cell_rho = np.ascontiguousarray([float(c.short_wave_reflectivity) for c in cells], dtype=np.float64)
  cell_tau = np.ascontiguousarray([float(c.short_wave_transmissivity) for c in cells], dtype=np.float64)
  patch_data = np.ascontiguousarray(district.patches_data['patch_data'], dtype=np.float64)
  a_all = np.ascontiguousarray(district.patches_data['a_all'], dtype=np.float64)
  transmissivity_patches = np.ascontiguousarray(
    np.vstack([np.asarray(c.transmissivity_patches, dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )

  vf_obj = district.urban_surfaces_view_factors
  surf_idx = vf_obj.surface_index
  row_order = [surf_idx[str(c.id)] for c in cells]
  col_order = row_order + [surf_idx['Sink'], surf_idx['Sky']]
  view_factors = np.ascontiguousarray(vf_obj.values[np.ix_(row_order, col_order)], dtype=np.float32)

  terrain_reflectivity = float(np.mean(terrain_reflectivities)) if terrain_reflectivities else 0.0
  aperture_area = float(district.terrain.perimeter_surface.perimeter_area)
  hour_to_seconds = float(cte.HOUR_TO_SECONDS)
  hourly_tol_pct = 10.0

  beam_irradiance = np.ascontiguousarray(
    np.stack([np.asarray(c.beam_irradiance['hour'], dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )
  diffuse_irradiance = np.ascontiguousarray(
    np.stack([np.asarray(c.diffuse_irradiance['hour'], dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )
  reflected_irradiance = np.ascontiguousarray(
    np.stack([np.asarray(c.reflected_irradiance['hour'], dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )
  global_irradiance = np.ascontiguousarray(
    np.stack([np.asarray(c.global_irradiance['hour'], dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )
  unoccluded_beam_irradiance = np.ascontiguousarray(
    np.stack([np.asarray(c.unoccluded_beam_irradiance, dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )
  unoccluded_diffuse_irradiance = np.ascontiguousarray(
    np.stack([np.asarray(c.unoccluded_diffuse_irradiance, dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )

  surf_unoccluded_reflected = np.zeros((n_surfaces, n_timesteps), dtype=np.float32)
  for s_idx, surf in enumerate(urban_surfaces):
    surf_cells = surf.cells or []
    if not surf_cells:
      continue
    ref_arr = np.asarray(surf_cells[0].unoccluded_reflected_irradiance, dtype=np.float32)
    for c in surf_cells[1:]:
      if not np.array_equal(np.asarray(c.unoccluded_reflected_irradiance, dtype=np.float32), ref_arr):
        raise RuntimeError(f'Surface {s_idx} cells have differing unoccluded_reflected_irradiance')
    surf_unoccluded_reflected[s_idx] = ref_arr

  n_metrics = len(METRIC_NAMES)
  monthly_metrics = np.empty((n_cells, n_metrics, n_months), dtype=np.float32)
  annual_metrics = np.empty((n_cells, n_metrics), dtype=np.float64)
  for c_idx, cell in enumerate(cells):
    for m_idx, m_name in enumerate(METRIC_NAMES):
      if n_months > 0:
        monthly_metrics[c_idx, m_idx] = np.asarray(
          cell.radiation_metrics['monthly'][m_name], dtype=np.float32
        )
      annual_metrics[c_idx, m_idx] = float(cell.radiation_metrics['annual'][m_name])

  energy_balance_j = np.ascontiguousarray([
    float(district.energy_input),
    float(district.energy_absorbed),
    float(district.energy_to_sky),
    float(district.energy_to_sink),
    float(district.uncomputed_energy),
    float(district.energy_balance),
  ], dtype=np.float64)

  beam_mode_int = BEAM_MODE_MAP[rad_cfg.beam_rad_mode]
  sky_model_int = SKY_MODEL_MAP[rad_cfg.sky_model]

  arrays = {
    'beam_mode': np.int32(beam_mode_int),
    'sky_model': np.int32(sky_model_int),
    'terrain_first_cell_idx': np.int32(terrain_first_cell_idx),
    'terrain_reflectivity': np.float64(terrain_reflectivity),
    'min_solar_elevation': np.float64(rad_cfg.min_solar_elevation),
    'aperture_area': np.float64(aperture_area),
    'hour_to_seconds': np.float64(hour_to_seconds),
    'hourly_tol_pct': np.float64(hourly_tol_pct),
    'hours_per_day': np.int64(hours_per_day),
    'month_hour_offsets': month_hour_offsets,
    'surf_zenith': surf_zenith,
    'cell_surface': cell_surface,
    'cell_normals': cell_normals,
    'cell_areas': cell_areas,
    'cell_rho': cell_rho,
    'cell_tau': cell_tau,
    'patch_data': patch_data,
    'a_all': a_all,
    'transmissivity_patches': transmissivity_patches,
    'view_factors': view_factors,
    'solar_az_deg': solar_az_deg,
    'solar_elev_deg': solar_elev_deg,
    'beam_horiz': beam_horiz,
    'diffuse_horiz': diffuse_horiz,
    'beam_irradiance': beam_irradiance,
    'diffuse_irradiance': diffuse_irradiance,
    'reflected_irradiance': reflected_irradiance,
    'global_irradiance': global_irradiance,
    'unoccluded_beam_irradiance': unoccluded_beam_irradiance,
    'unoccluded_diffuse_irradiance': unoccluded_diffuse_irradiance,
    'surf_unoccluded_reflected': surf_unoccluded_reflected,
    'monthly_metrics': monthly_metrics,
    'annual_metrics': annual_metrics,
    'energy_balance_j': energy_balance_j,
  }

  snap_dir = PROJECT_ROOT / '.oracle_snapshots' / 'rad'
  snap_dir.mkdir(parents=True, exist_ok=True)
  npz_path = snap_dir / f'base_rad_{sky_model}_snapshot.npz'
  bin_path = snap_dir / f'base_rad_{sky_model}_flat.bin'

  np.savez(npz_path, allow_pickle=False, **arrays)

  expected_specs = {
    'beam_mode': ((), np.int32),
    'sky_model': ((), np.int32),
    'terrain_first_cell_idx': ((), np.int32),
    'terrain_reflectivity': ((), np.float64),
    'min_solar_elevation': ((), np.float64),
    'aperture_area': ((), np.float64),
    'hour_to_seconds': ((), np.float64),
    'hourly_tol_pct': ((), np.float64),
    'hours_per_day': ((), np.int64),
    'month_hour_offsets': ((n_months + 1,) if n_months > 0 else (0,), np.uint64),
    'surf_zenith': ((n_surfaces,), np.float64),
    'cell_surface': ((n_cells,), np.int32),
    'cell_normals': ((n_cells, 3), np.float64),
    'cell_areas': ((n_cells,), np.float64),
    'cell_rho': ((n_cells,), np.float64),
    'cell_tau': ((n_cells,), np.float64),
    'patch_data': ((n_patches, 4), np.float64),
    'a_all': ((n_patches, 3), np.float64),
    'transmissivity_patches': ((n_cells, n_patches), np.float32),
    'view_factors': ((n_cells, n_cells + 2), np.float32),
    'solar_az_deg': ((n_timesteps,), np.float64),
    'solar_elev_deg': ((n_timesteps,), np.float64),
    'beam_horiz': ((n_timesteps,), np.float64),
    'diffuse_horiz': ((n_timesteps,), np.float64),
    'beam_irradiance': ((n_cells, n_timesteps), np.float32),
    'diffuse_irradiance': ((n_cells, n_timesteps), np.float32),
    'reflected_irradiance': ((n_cells, n_timesteps), np.float32),
    'global_irradiance': ((n_cells, n_timesteps), np.float32),
    'unoccluded_beam_irradiance': ((n_cells, n_timesteps), np.float32),
    'unoccluded_diffuse_irradiance': ((n_cells, n_timesteps), np.float32),
    'surf_unoccluded_reflected': ((n_surfaces, n_timesteps), np.float32),
    'monthly_metrics': ((n_cells, n_metrics, n_months), np.float32),
    'annual_metrics': ((n_cells, n_metrics), np.float64),
    'energy_balance_j': ((6,), np.float64),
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
    ('month_hour_offsets', '<u8'),
    ('surf_zenith', '<f8'),
    ('cell_surface', '<i4'),
    ('cell_normals', '<f8'),
    ('cell_areas', '<f8'),
    ('cell_rho', '<f8'),
    ('cell_tau', '<f8'),
    ('patch_data', '<f8'),
    ('a_all', '<f8'),
    ('transmissivity_patches', '<f4'),
    ('view_factors', '<f4'),
    ('solar_az_deg', '<f8'),
    ('solar_elev_deg', '<f8'),
    ('beam_horiz', '<f8'),
    ('diffuse_horiz', '<f8'),
    ('beam_irradiance', '<f4'),
    ('diffuse_irradiance', '<f4'),
    ('reflected_irradiance', '<f4'),
    ('global_irradiance', '<f4'),
    ('unoccluded_beam_irradiance', '<f4'),
    ('unoccluded_diffuse_irradiance', '<f4'),
    ('surf_unoccluded_reflected', '<f4'),
    ('monthly_metrics', '<f4'),
    ('annual_metrics', '<f8'),
    ('energy_balance_j', '<f8'),
  ]

  header_bytes = struct.pack(
    '<2I6Q4i5d',
    BIN_MAGIC,
    BIN_VERSION,
    n_surfaces,
    n_cells,
    n_patches,
    n_timesteps,
    n_months,
    hours_per_day,
    beam_mode_int,
    sky_model_int,
    terrain_first_cell_idx,
    0,
    terrain_reflectivity,
    float(rad_cfg.min_solar_elevation),
    aperture_area,
    hour_to_seconds,
    hourly_tol_pct,
  )

  expected_bin_bytes = len(header_bytes)
  with bin_path.open('wb') as bf:
    bf.write(header_bytes)
    for name, le_dtype in body_order:
      arr_le = np.ascontiguousarray(arrays[name], dtype=le_dtype)
      raw = arr_le.tobytes(order='C')
      bf.write(raw)
      expected_bin_bytes += len(raw)

  actual_bin_bytes = bin_path.stat().st_size
  if actual_bin_bytes != expected_bin_bytes:
    raise RuntimeError(f'Binary size mismatch: got {actual_bin_bytes}, expected {expected_bin_bytes}')

  with bin_path.open('rb') as bf:
    magic, version, *rest = struct.unpack('<2I6Q4i5d', bf.read(len(header_bytes)))
    assert magic == BIN_MAGIC and version == BIN_VERSION
    assert tuple(rest[:6]) == (
      n_surfaces,
      n_cells,
      n_patches,
      n_timesteps,
      n_months,
      hours_per_day,
    )

  meta = {
    'sky_model': sky_model,
    'dimensions': {
      'S': n_surfaces,
      'N': n_cells,
      'P': n_patches,
      'T': n_timesteps,
      'n_months': n_months,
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
  profile_rad_stages()
  for sky_model in ('isotropic', 'anisotropic'):
    capture_and_verify_base_snapshot(sky_model)


if __name__ == '__main__':
  main()
