"""Profile Hipatia View stages (T_Python) and capture deterministic base snapshots.

Block 1 - Milestone 1.1:
1. Profiles all 6 stages of Hipatia View sequentially on 'base' and 'medium'
   without modifying modules/, saving results to
   benchmarks/results/b1_view_profile_python.json.
2. Captures deterministic input/output micro-snapshots on 'base' into
   .oracle_snapshots/view/base_view_snapshot.npz (allow_pickle=False) and
   .oracle_snapshots/view/base_view_flat.bin (little-endian flat C binary),
   verifying shapes, dtypes, byte sizes, and zero NaN/Inf on reload.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import statistics
import struct
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from modules.hipatia_view.calculate_view_factors import calculate_view_factors
from modules.hipatia_view.calculate_weights_sky_patches import calculate_weights_sky_patches
from modules.hipatia_view.create_patches import RESOLUTIONS, create_patches
from modules.hipatia_view.hipatia_view import run_hipatia_view
from modules.hipatia_view.obstacles_precalculation import obstacles_precalculation
from modules.hipatia_view.prepare_cells import prepare_cells
from modules.hipatia_view.ray_tracing import ray_tracing
from practice.infrastructure.input_loader import load_practice_inputs

STAGE_NAMES = (
  'create_patches',
  'prepare_cells',
  'obstacles_precalculation',
  'ray_tracing',
  'calculate_weights_sky_patches',
  'calculate_view_factors',
)

LABEL_ENCODING = {
  'self': -1,
  'sky': -2,
  'sink': -3,
  None: -4,
}

BIN_MAGIC = 0x48565731  # 'HVW1'
BIN_VERSION = 1


def _run_instrumented_view_once(problem_size: str, verbose: bool) -> tuple[dict[str, float], dict[str, int], str]:
  """Load a clean District and execute the 6 Hipatia View stages with per-stage timing."""
  inputs = load_practice_inputs(sky_model='isotropic', problem_size=problem_size)
  district = inputs.geometry_radiation.district
  config = inputs.geometry_radiation.geometry

  timings: dict[str, float] = {}
  stdout_buf = io.StringIO()

  with contextlib.redirect_stdout(stdout_buf) if verbose else contextlib.nullcontext():
    t_total_0 = time.perf_counter()

    t0 = time.perf_counter()
    create_patches(district, config.resolution)
    timings['create_patches'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cells, cell_surface = prepare_cells(district)
    timings['prepare_cells'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    candidates, shared_wall_cells, contact_cell = obstacles_precalculation(
      district,
      cells,
      cell_surface,
      config.max_distance,
      config.dist_tol,
      config.vf_limit,
      verbose,
    )
    timings['obstacles_precalculation'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ray_tracing(district, cells, cell_surface, candidates, shared_wall_cells, contact_cell, verbose)
    del candidates
    timings['ray_tracing'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    calculate_weights_sky_patches(district, cells)
    timings['calculate_weights_sky_patches'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    calculate_view_factors(district, cells)
    timings['calculate_view_factors'] = time.perf_counter() - t0

    timings['total_s'] = time.perf_counter() - t_total_0

  dims = {
    'n_surfaces': len(district.urban_surfaces),
    'n_cells': len(cells),
    'n_patches': int(district.patches_data['n_patches']),
  }
  return timings, dims, stdout_buf.getvalue()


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


def profile_view_stages() -> dict:
  """Profile Hipatia View on base (1 warm-up + 3 reps + 1 verbose) and medium (1 warm-up + 2 reps)."""
  specs = [
    ('base', 3, True),
    ('medium', 2, False),
  ]
  results: dict[str, dict] = {}

  for size, n_reps, include_verbose in specs:
    print(f'=== Profiling Hipatia View ({size}): 1 warm-up + {n_reps} reps (verbose=False) ===')
    _run_instrumented_view_once(size, verbose=False)  # discarded warm-up

    rep_runs: list[dict[str, float]] = []
    dims: dict[str, int] = {}
    for rep in range(n_reps):
      timings, dims, _ = _run_instrumented_view_once(size, verbose=False)
      rep_runs.append(timings)
      print(f'  rep {rep + 1}/{n_reps}: total={timings["total_s"]:.4f}s | '
            + ' '.join(f'{s}={timings[s]:.4f}s' for s in STAGE_NAMES))

    summary = _summarize_runs(rep_runs)
    entry: dict = {
      'dimensions': dims,
      'warmup_runs': 1,
      'summary_verbose_false': summary,
    }

    if include_verbose:
      print(f'=== Profiling Hipatia View ({size}): 1 run (verbose=True) ===')
      v_timings, _, v_stdout = _run_instrumented_view_once(size, verbose=True)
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
      print(f'  verbose=True: total={v_timings["total_s"]:.4f}s '
            f'(overhead vs median={entry["verbose_true_run"]["overhead_vs_median_s"]:+.4f}s / '
            f'{entry["verbose_true_run"]["overhead_vs_median_pct"]:+.2f}%)')

    results[size] = entry

  out_path = PROJECT_ROOT / 'benchmarks' / 'results' / 'b1_view_profile_python.json'
  out_path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    'phase': 'B1_Hito_1_1_View_Python_Profile',
    'sky_model': 'isotropic',
    'sizes': results,
  }
  out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'Saved View profile JSON to {out_path}')
  return payload


def _encode_viewed_labels(cells: list, n_cells: int, n_patches: int) -> np.ndarray:
  """Encode cell.viewed_surfaces object arrays into (N, P) int32."""
  viewed_labels = np.empty((n_cells, n_patches), dtype=np.int32)
  for i, cell in enumerate(cells):
    row = viewed_labels[i]
    for p_idx, val in enumerate(cell.viewed_surfaces):
      if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv < 0 or iv >= n_cells:
          raise ValueError(f'Cell index out of bounds in viewed_surfaces[{i}, {p_idx}]: {iv}')
        row[p_idx] = iv
      elif val in LABEL_ENCODING:
        row[p_idx] = LABEL_ENCODING[val]
      else:
        raise ValueError(f'Unexpected label in viewed_surfaces[{i}, {p_idx}]: {val!r}')
  return viewed_labels


def _sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
      h.update(chunk)
  return h.hexdigest()


def capture_and_verify_base_snapshot() -> dict:
  """Extract pre-view inputs and post-view reference outputs on base into .npz and .bin."""
  inputs = load_practice_inputs(sky_model='isotropic', problem_size='base')
  district = inputs.geometry_radiation.district
  config = inputs.geometry_radiation.geometry

  res_spec = RESOLUTIONS[config.resolution]
  n_bands = np.int64(res_spec['n_bands'])
  band_growth = np.int64(res_spec['band_growth'])
  max_distance = np.float64(config.max_distance)
  dist_tol = np.float64(config.dist_tol)
  vf_limit = np.float64(config.vf_limit)

  urban_surfaces = district.urban_surfaces
  n_surfaces = len(urban_surfaces)

  surf_centroids = np.asarray([s.centroid for s in urban_surfaces], dtype=np.float64)
  surf_normals = np.asarray([s.normal for s in urban_surfaces], dtype=np.float64)
  surf_azimuth = np.asarray([s.azimuth for s in urban_surfaces], dtype=np.float64)
  surf_zenith = np.asarray([s.normal_zenith_angle for s in urban_surfaces], dtype=np.float64)

  surf_vert_offsets = np.zeros(n_surfaces + 1, dtype=np.uint64)
  surf_verts_list = []
  for s_idx, surf in enumerate(urban_surfaces):
    verts = np.asarray(surf.vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
      raise ValueError(f'Unexpected surface vertices shape for surface {s_idx}: {verts.shape}')
    surf_verts_list.append(verts)
    surf_vert_offsets[s_idx + 1] = surf_vert_offsets[s_idx] + verts.shape[0]
  surf_verts = np.ascontiguousarray(np.vstack(surf_verts_list), dtype=np.float64)

  cells = []
  cell_surface_list = []
  for s_idx, surf in enumerate(urban_surfaces):
    for cell in (surf.cells or []):
      cells.append(cell)
      cell_surface_list.append(s_idx)

  n_cells = len(cells)
  cell_surface = np.asarray(cell_surface_list, dtype=np.int32)
  cell_centroids = np.asarray([c.perimeter_polygon.center_of_gravity for c in cells], dtype=np.float64)
  cell_normals = np.asarray([c.perimeter_polygon.normal for c in cells], dtype=np.float64)
  cell_tau = np.asarray([c.short_wave_transmissivity for c in cells], dtype=np.float64)

  cell_vert_offsets = np.zeros(n_cells + 1, dtype=np.uint64)
  cell_verts_list = []
  cell_tri_offsets = np.zeros(n_cells + 1, dtype=np.uint64)
  cell_tris_list = []

  for c_idx, cell in enumerate(cells):
    # Use .coordinates (sequential perimeter order), NOT .vertices
    coords = np.asarray(cell.perimeter_polygon.coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
      raise ValueError(f'Unexpected cell coordinates shape for cell {c_idx}: {coords.shape}')
    cell_verts_list.append(coords)
    cell_vert_offsets[c_idx + 1] = cell_vert_offsets[c_idx] + coords.shape[0]

    tris = np.asarray([t.coordinates for t in cell.perimeter_polygon.triangles], dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
      raise ValueError(f'Unexpected cell triangles shape for cell {c_idx}: {tris.shape}')
    cell_tris_list.append(tris)
    cell_tri_offsets[c_idx + 1] = cell_tri_offsets[c_idx] + tris.shape[0]

  cell_verts = np.ascontiguousarray(np.vstack(cell_verts_list), dtype=np.float64)
  cell_tris = np.ascontiguousarray(np.vstack(cell_tris_list), dtype=np.float64)

  # Execute official Hipatia View
  run_hipatia_view(
    district,
    config.resolution,
    config.max_distance,
    config.dist_tol,
    config.vf_limit,
    False,
    config.output_path,
    False,
  )

  # Extract outputs
  patch_data = np.ascontiguousarray(district.patches_data['patch_data'], dtype=np.float64)
  a_all = np.ascontiguousarray(district.patches_data['a_all'], dtype=np.float64)
  cosine_zenith_patches = np.ascontiguousarray(district.patches_data['cosine_zenith_patches'], dtype=np.float64)
  n_patches = int(patch_data.shape[0])

  is_shared_wall = np.asarray([1 if c.is_shared_wall else 0 for c in cells], dtype=np.uint8)
  viewed_labels = np.ascontiguousarray(_encode_viewed_labels(cells, n_cells, n_patches), dtype=np.int32)
  transmissivity_patches = np.ascontiguousarray(
    np.vstack([np.asarray(c.transmissivity_patches, dtype=np.float32) for c in cells]),
    dtype=np.float32,
  )
  weights_sky_patches = np.ascontiguousarray(district.patches_data['weights_sky_patches'], dtype=np.float64)
  view_factors = np.ascontiguousarray(district.urban_surfaces_view_factors.values, dtype=np.float32)

  arrays = {
    'n_bands': n_bands,
    'band_growth': band_growth,
    'max_distance': max_distance,
    'dist_tol': dist_tol,
    'vf_limit': vf_limit,
    'surf_centroids': np.ascontiguousarray(surf_centroids, dtype=np.float64),
    'surf_normals': np.ascontiguousarray(surf_normals, dtype=np.float64),
    'surf_azimuth': np.ascontiguousarray(surf_azimuth, dtype=np.float64),
    'surf_zenith': np.ascontiguousarray(surf_zenith, dtype=np.float64),
    'surf_vert_offsets': np.ascontiguousarray(surf_vert_offsets, dtype=np.uint64),
    'surf_verts': surf_verts,
    'cell_surface': np.ascontiguousarray(cell_surface, dtype=np.int32),
    'cell_centroids': np.ascontiguousarray(cell_centroids, dtype=np.float64),
    'cell_normals': np.ascontiguousarray(cell_normals, dtype=np.float64),
    'cell_tau': np.ascontiguousarray(cell_tau, dtype=np.float64),
    'cell_vert_offsets': np.ascontiguousarray(cell_vert_offsets, dtype=np.uint64),
    'cell_verts': cell_verts,
    'cell_tri_offsets': np.ascontiguousarray(cell_tri_offsets, dtype=np.uint64),
    'cell_tris': cell_tris,
    'patch_data': patch_data,
    'a_all': a_all,
    'cosine_zenith_patches': cosine_zenith_patches,
    'is_shared_wall': is_shared_wall,
    'viewed_labels': viewed_labels,
    'transmissivity_patches': transmissivity_patches,
    'weights_sky_patches': weights_sky_patches,
    'view_factors': view_factors,
  }

  snap_dir = PROJECT_ROOT / '.oracle_snapshots' / 'view'
  snap_dir.mkdir(parents=True, exist_ok=True)
  npz_path = snap_dir / 'base_view_snapshot.npz'
  bin_path = snap_dir / 'base_view_flat.bin'

  np.savez(npz_path, allow_pickle=False, **arrays)

  # Reload and verify .npz integrity
  total_surf_verts = int(surf_verts.shape[0])
  total_cell_verts = int(cell_verts.shape[0])
  total_cell_tris = int(cell_tris.shape[0])

  expected_specs = {
    'n_bands': ((), np.int64),
    'band_growth': ((), np.int64),
    'max_distance': ((), np.float64),
    'dist_tol': ((), np.float64),
    'vf_limit': ((), np.float64),
    'surf_centroids': ((n_surfaces, 3), np.float64),
    'surf_normals': ((n_surfaces, 3), np.float64),
    'surf_azimuth': ((n_surfaces,), np.float64),
    'surf_zenith': ((n_surfaces,), np.float64),
    'surf_vert_offsets': ((n_surfaces + 1,), np.uint64),
    'surf_verts': ((total_surf_verts, 3), np.float64),
    'cell_surface': ((n_cells,), np.int32),
    'cell_centroids': ((n_cells, 3), np.float64),
    'cell_normals': ((n_cells, 3), np.float64),
    'cell_tau': ((n_cells,), np.float64),
    'cell_vert_offsets': ((n_cells + 1,), np.uint64),
    'cell_verts': ((total_cell_verts, 3), np.float64),
    'cell_tri_offsets': ((n_cells + 1,), np.uint64),
    'cell_tris': ((total_cell_tris, 3, 3), np.float64),
    'patch_data': ((n_patches, 4), np.float64),
    'a_all': ((n_patches, 3), np.float64),
    'cosine_zenith_patches': ((n_patches,), np.float64),
    'is_shared_wall': ((n_cells,), np.uint8),
    'viewed_labels': ((n_cells, n_patches), np.int32),
    'transmissivity_patches': ((n_cells, n_patches), np.float32),
    'weights_sky_patches': ((n_patches // 2, n_cells), np.float64),
    'view_factors': ((n_cells, n_cells + 2), np.float32),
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
    raise RuntimeError(f'Found invalid values in snapshot: NaN={nan_count}, Inf={inf_count}')

  # Write little-endian flat binary
  body_order = [
    ('surf_centroids', '<f8'),
    ('surf_normals', '<f8'),
    ('surf_azimuth', '<f8'),
    ('surf_zenith', '<f8'),
    ('surf_vert_offsets', '<u8'),
    ('surf_verts', '<f8'),
    ('cell_surface', '<i4'),
    ('cell_centroids', '<f8'),
    ('cell_normals', '<f8'),
    ('cell_tau', '<f8'),
    ('cell_vert_offsets', '<u8'),
    ('cell_verts', '<f8'),
    ('cell_tri_offsets', '<u8'),
    ('cell_tris', '<f8'),
    ('patch_data', '<f8'),
    ('a_all', '<f8'),
    ('cosine_zenith_patches', '<f8'),
    ('is_shared_wall', '<u1'),
    ('viewed_labels', '<i4'),
    ('transmissivity_patches', '<f4'),
    ('weights_sky_patches', '<f8'),
    ('view_factors', '<f4'),
  ]

  header_bytes = struct.pack(
    '<2I8Q3d',
    BIN_MAGIC,
    BIN_VERSION,
    n_surfaces,
    n_cells,
    int(n_bands),
    int(band_growth),
    total_surf_verts,
    total_cell_verts,
    total_cell_tris,
    n_patches,
    float(max_distance),
    float(dist_tol),
    float(vf_limit),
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

  # Verify header read-back from .bin
  with bin_path.open('rb') as bf:
    magic, version, *u64_vals = struct.unpack('<2I8Q3d', bf.read(len(header_bytes)))
    assert magic == BIN_MAGIC and version == BIN_VERSION
    assert tuple(u64_vals[:8]) == (
      n_surfaces,
      n_cells,
      int(n_bands),
      int(band_growth),
      total_surf_verts,
      total_cell_verts,
      total_cell_tris,
      n_patches,
    )

  meta = {
    'dimensions': {
      'S': n_surfaces,
      'N': n_cells,
      'P': n_patches,
      'n_bands': int(n_bands),
      'band_growth': int(band_growth),
      'total_surf_verts': total_surf_verts,
      'total_cell_verts': total_cell_verts,
      'total_cell_tris': total_cell_tris,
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
  print(f'Saved and verified NPZ: {npz_path} ({meta["files"]["npz_bytes"]} bytes)')
  print(f'Saved and verified BIN: {bin_path} ({meta["files"]["bin_bytes"]} bytes)')
  print(f'Dimensions: {meta["dimensions"]}')
  return meta


def main() -> None:
  profile_view_stages()
  capture_and_verify_base_snapshot()


if __name__ == '__main__':
  main()
