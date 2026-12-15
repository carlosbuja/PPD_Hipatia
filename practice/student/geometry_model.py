"""Editable boundary of the geometric model (C++17 flat 1D bridge via ctypes)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

from central_data_model.urban_radiation.view_factors import ViewFactors
from exports_and_plots import view_outputs
from modules.hipatia_view.create_patches import RESOLUTIONS
from practice.infrastructure.contracts import GeometryConfiguration, GeometryOutput

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CPP_DIR = _PROJECT_ROOT / 'cpp'
_BUILD_DIR = _CPP_DIR / 'build'
_LIB_PATH = _BUILD_DIR / 'libhipatia_cpp.so'

LAST_VIEW_TIMINGS: dict[str, float] = {}
_LIB: ctypes.CDLL | None = None


class _HipatiaViewInput(ctypes.Structure):
  _fields_ = [
    ('n_surfaces', ctypes.c_size_t),
    ('n_cells', ctypes.c_size_t),
    ('n_bands', ctypes.c_size_t),
    ('band_growth', ctypes.c_size_t),
    ('max_distance', ctypes.c_double),
    ('dist_tol', ctypes.c_double),
    ('vf_limit', ctypes.c_double),
    ('verbose', ctypes.c_int),
    ('num_threads', ctypes.c_int),
    ('omp_schedule', ctypes.c_int),
    ('omp_chunk_size', ctypes.c_int),
    ('surf_centroids', ctypes.POINTER(ctypes.c_double)),
    ('surf_normals', ctypes.POINTER(ctypes.c_double)),
    ('surf_azimuth', ctypes.POINTER(ctypes.c_double)),
    ('surf_zenith', ctypes.POINTER(ctypes.c_double)),
    ('surf_vert_offsets', ctypes.POINTER(ctypes.c_size_t)),
    ('surf_verts', ctypes.POINTER(ctypes.c_double)),
    ('cell_surface', ctypes.POINTER(ctypes.c_int32)),
    ('cell_centroids', ctypes.POINTER(ctypes.c_double)),
    ('cell_normals', ctypes.POINTER(ctypes.c_double)),
    ('cell_tau', ctypes.POINTER(ctypes.c_double)),
    ('cell_vert_offsets', ctypes.POINTER(ctypes.c_size_t)),
    ('cell_verts', ctypes.POINTER(ctypes.c_double)),
    ('cell_tri_offsets', ctypes.POINTER(ctypes.c_size_t)),
    ('cell_tris', ctypes.POINTER(ctypes.c_double)),
  ]


class _HipatiaViewOutput(ctypes.Structure):
  _fields_ = [
    ('patch_data', ctypes.POINTER(ctypes.c_double)),
    ('a_all', ctypes.POINTER(ctypes.c_double)),
    ('cosine_zenith_patches', ctypes.POINTER(ctypes.c_double)),
    ('is_shared_wall', ctypes.POINTER(ctypes.c_uint8)),
    ('viewed_labels', ctypes.POINTER(ctypes.c_int32)),
    ('transmissivity_patches', ctypes.POINTER(ctypes.c_float)),
    ('weights_sky_patches', ctypes.POINTER(ctypes.c_double)),
    ('view_factors', ctypes.POINTER(ctypes.c_float)),
    ('proc_time_seconds', ctypes.c_double),
    ('patches_prepare_time_seconds', ctypes.c_double),
    ('obstacles_time_seconds', ctypes.c_double),
    ('ray_tracing_time_seconds', ctypes.c_double),
    ('view_factors_weights_time_seconds', ctypes.c_double),
  ]


def _lib_needs_rebuild() -> bool:
  if not _LIB_PATH.exists():
    return True
  lib_mtime = _LIB_PATH.stat().st_mtime
  cmake_file = _CPP_DIR / 'CMakeLists.txt'
  if cmake_file.exists() and cmake_file.stat().st_mtime > lib_mtime:
    return True
  include_dir = _CPP_DIR / 'include'
  if include_dir.exists() and any(p.stat().st_mtime > lib_mtime for p in include_dir.rglob('*.h')):
    return True
  src_dir = _CPP_DIR / 'src'
  if src_dir.exists() and (
      any(p.stat().st_mtime > lib_mtime for p in src_dir.rglob('*.cpp'))
      or any(p.stat().st_mtime > lib_mtime for p in src_dir.rglob('*.h'))
  ):
    return True
  return False


def _get_lib() -> ctypes.CDLL:
  global _LIB
  if _LIB is not None:
    return _LIB

  if _lib_needs_rebuild():
    subprocess.run(
      ['cmake', '-S', str(_CPP_DIR), '-B', str(_BUILD_DIR), '-DCMAKE_BUILD_TYPE=Release'],
      check=True,
    )
    subprocess.run(
      ['cmake', '--build', str(_BUILD_DIR), '--parallel'],
      check=True,
    )

  lib = ctypes.CDLL(str(_LIB_PATH))
  lib.hipatia_view_patch_count.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
  lib.hipatia_view_patch_count.restype = ctypes.c_size_t
  lib.hipatia_view_run.argtypes = [
    ctypes.POINTER(_HipatiaViewInput),
    ctypes.POINTER(_HipatiaViewOutput),
  ]
  lib.hipatia_view_run.restype = ctypes.c_int
  _LIB = lib
  return lib


def _preload_lib() -> None:
  try:
    _get_lib()
  except Exception:
    # Defer error reporting until run_geometry_model is explicitly called.
    pass


_preload_lib()


def _run_geometry_native(
    district,
    config: GeometryConfiguration,
    *,
    num_threads: int = 0,
    omp_schedule: int = 0,
    omp_chunk_size: int = 0,
) -> GeometryOutput:
  """Compute the geometry state consumed by the radiation model via native C++17 + OpenMP."""
  if config.resolution not in RESOLUTIONS:
    raise ValueError(
      f"Unknown resolution '{config.resolution}': expected one of {tuple(RESOLUTIONS)}."
    )

  lib = _get_lib()
  res_spec = RESOLUTIONS[config.resolution]
  n_bands = int(res_spec['n_bands'])
  band_growth = int(res_spec['band_growth'])

  t_total_0 = time.perf_counter()

  # ── Pack inputs (T_pack_in_s) ───────────────────────────────────────────
  t_pack_0 = time.perf_counter()
  urban_surfaces = district.urban_surfaces
  n_surfaces = len(urban_surfaces)

  surf_centroids = np.ascontiguousarray(
    [s.centroid for s in urban_surfaces], dtype=np.float64
  )
  surf_normals = np.ascontiguousarray(
    [s.normal for s in urban_surfaces], dtype=np.float64
  )
  surf_azimuth = np.ascontiguousarray(
    [s.azimuth for s in urban_surfaces], dtype=np.float64
  )
  surf_zenith = np.ascontiguousarray(
    [s.normal_zenith_angle for s in urban_surfaces], dtype=np.float64
  )

  surf_verts_list = [np.asarray(s.vertices, dtype=np.float64) for s in urban_surfaces]
  surf_vert_offsets = np.empty(n_surfaces + 1, dtype=np.uintp)
  surf_vert_offsets[0] = 0
  if n_surfaces > 0:
    np.cumsum([v.shape[0] for v in surf_verts_list], out=surf_vert_offsets[1:])
    surf_verts = np.ascontiguousarray(np.vstack(surf_verts_list), dtype=np.float64)
  else:
    surf_verts = np.empty((0, 3), dtype=np.float64)

  cells = []
  cell_surface_list = []
  for s_idx, surf in enumerate(urban_surfaces):
    surf_cells = surf.cells or []
    cells.extend(surf_cells)
    cell_surface_list.extend([s_idx] * len(surf_cells))

  n_cells = len(cells)
  cell_surface = np.asarray(cell_surface_list, dtype=np.int32)
  cell_centroids = np.ascontiguousarray(
    [c.perimeter_polygon.center_of_gravity for c in cells], dtype=np.float64
  )
  cell_normals = np.ascontiguousarray(
    [c.perimeter_polygon.normal for c in cells], dtype=np.float64
  )
  cell_tau = np.ascontiguousarray(
    [c.short_wave_transmissivity for c in cells], dtype=np.float64
  )

  cell_verts_list = [np.asarray(c.perimeter_polygon.coordinates, dtype=np.float64) for c in cells]
  cell_vert_offsets = np.empty(n_cells + 1, dtype=np.uintp)
  cell_vert_offsets[0] = 0
  if n_cells > 0:
    np.cumsum([v.shape[0] for v in cell_verts_list], out=cell_vert_offsets[1:])
    cell_verts = np.ascontiguousarray(np.vstack(cell_verts_list), dtype=np.float64)
  else:
    cell_verts = np.empty((0, 3), dtype=np.float64)

  cell_tri_counts = [len(c.perimeter_polygon.triangles) for c in cells]
  cell_tri_offsets = np.empty(n_cells + 1, dtype=np.uintp)
  cell_tri_offsets[0] = 0
  if n_cells > 0:
    np.cumsum(cell_tri_counts, out=cell_tri_offsets[1:])
  all_tris = [t.coordinates for c in cells for t in c.perimeter_polygon.triangles]
  if all_tris:
    cell_tris = np.ascontiguousarray(all_tris, dtype=np.float64)
  else:
    cell_tris = np.empty((0, 3, 3), dtype=np.float64)

  n_patches = int(lib.hipatia_view_patch_count(n_bands, band_growth))
  n_sky_patches = n_patches // 2

  # Pre-allocate zero-copy outputs
  patch_data = np.empty((n_patches, 4), dtype=np.float64)
  a_all = np.empty((n_patches, 3), dtype=np.float64)
  cosine_zenith_patches = np.empty((n_patches,), dtype=np.float64)
  is_shared_wall = np.empty((n_cells,), dtype=np.uint8)
  viewed_labels = np.empty((n_cells, n_patches), dtype=np.int32)
  transmissivity_patches = np.empty((n_cells, n_patches), dtype=np.float32)
  weights_sky_patches = np.empty((n_sky_patches, n_cells), dtype=np.float64)
  view_factors = np.empty((n_cells, n_cells + 2), dtype=np.float32)

  c_in = _HipatiaViewInput(
    n_surfaces=n_surfaces,
    n_cells=n_cells,
    n_bands=n_bands,
    band_growth=band_growth,
    max_distance=float(config.max_distance),
    dist_tol=float(config.dist_tol),
    vf_limit=float(config.vf_limit),
    verbose=1 if config.verbose else 0,
    num_threads=int(num_threads),
    omp_schedule=int(omp_schedule),
    omp_chunk_size=int(omp_chunk_size),
    surf_centroids=surf_centroids.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    surf_normals=surf_normals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    surf_azimuth=surf_azimuth.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    surf_zenith=surf_zenith.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    surf_vert_offsets=surf_vert_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
    surf_verts=surf_verts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_surface=cell_surface.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    cell_centroids=cell_centroids.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_normals=cell_normals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_tau=cell_tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_vert_offsets=cell_vert_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
    cell_verts=cell_verts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_tri_offsets=cell_tri_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
    cell_tris=cell_tris.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
  )

  c_out = _HipatiaViewOutput(
    patch_data=patch_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    a_all=a_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cosine_zenith_patches=cosine_zenith_patches.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    is_shared_wall=is_shared_wall.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    viewed_labels=viewed_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    transmissivity_patches=transmissivity_patches.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    weights_sky_patches=weights_sky_patches.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    view_factors=view_factors.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    proc_time_seconds=0.0,
  )
  t_pack_1 = time.perf_counter()

  # ── Execute native C++ kernel (T_proc_cpp_s) ────────────────────────────
  rc = lib.hipatia_view_run(ctypes.byref(c_in), ctypes.byref(c_out))
  if rc != 0:
    raise RuntimeError(f'hipatia_view_run failed with error code {rc}')
  t_proc_cpp = float(c_out.proc_time_seconds)

  # ── Unpack outputs back onto District and Cells (T_unpack_out_s) ────────
  t_unpack_0 = time.perf_counter()
  district.patches_data = {
    'patch_data': patch_data,
    'a_all': a_all,
    'cosine_zenith_patches': cosine_zenith_patches,
    'n_patches': n_patches,
    'n_sky_patches': n_sky_patches,
    'resolution': config.resolution,
    'weights_sky_patches': weights_sky_patches,
  }

  lut = np.empty(n_cells + 4, dtype=object)
  lut[0] = None
  lut[1] = 'sink'
  lut[2] = 'sky'
  lut[3] = 'self'
  lut[4:] = list(range(n_cells))

  chunk_rows = 256
  for s in range(0, n_cells, chunk_rows):
    e = min(s + chunk_rows, n_cells)
    chunk_obj = lut[viewed_labels[s:e] + 4]
    for offset, cell in enumerate(cells[s:e]):
      cell_idx = s + offset
      cell.is_shared_wall = bool(is_shared_wall[cell_idx])
      cell.viewed_surfaces = chunk_obj[offset]
      cell.transmissivity_patches = transmissivity_patches[cell_idx]
      cell.weights_sky_patches = weights_sky_patches[:, cell_idx]

  surface_index: dict[str, int] = {str(cell.id): idx for idx, cell in enumerate(cells)}
  surface_index['Sink'] = n_cells
  surface_index['Sky'] = n_cells + 1
  district.urban_surfaces_view_factors = ViewFactors(surface_index, view_factors)
  district._hipatia_flat_view = {
    'is_shared_wall': is_shared_wall,
    'viewed_labels': viewed_labels,
    'transmissivity_patches': transmissivity_patches,
    'weights_sky_patches': weights_sky_patches,
    'view_factors': view_factors,
    'cells': cells,
    'cell_surface': cell_surface,
    'cell_normals': cell_normals,
    'cell_tau': cell_tau,
    'surf_zenith': surf_zenith,
  }
  t_unpack_1 = time.perf_counter()

  LAST_VIEW_TIMINGS.clear()
  LAST_VIEW_TIMINGS.update({
    'T_pack_in_s': t_pack_1 - t_pack_0,
    'T_proc_cpp_s': t_proc_cpp,
    'T_unpack_out_s': t_unpack_1 - t_unpack_0,
    'T_total_s': time.perf_counter() - t_total_0,
    'T_patches_prepare_cpp_s': float(c_out.patches_prepare_time_seconds),
    'T_obstacles_cpp_s': float(c_out.obstacles_time_seconds),
    'T_ray_tracing_cpp_s': float(c_out.ray_tracing_time_seconds),
    'T_view_factors_weights_cpp_s': float(c_out.view_factors_weights_time_seconds),
  })

  if config.save_outputs:
    view_outputs.save_view_outputs(district, config.output_path)

  return GeometryOutput(district=district)


def run_geometry_model(district, config: GeometryConfiguration) -> GeometryOutput:
  """Compute the geometry state consumed by the radiation model via native C++17 + OpenMP."""
  return _run_geometry_native(district, config, num_threads=0, omp_schedule=0, omp_chunk_size=0)


__all__ = ['run_geometry_model']
