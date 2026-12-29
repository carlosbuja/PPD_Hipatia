"""Editable boundary of the geometric model (C++17 flat 1D bridge via ctypes)."""

from __future__ import annotations

import ctypes
import fcntl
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
_BUILD_LOCK_PATH = _BUILD_DIR / '.hipatia_build.lock'
_LIB_PATH = _BUILD_DIR / 'libhipatia_cpp.so'

LAST_VIEW_TIMINGS: dict[str, float] = {}
_LIB: ctypes.CDLL | None = None
_AFFINITY_CONFIGURED = False


def _read_first_int_env(names: tuple[str, ...]) -> int | None:
  for name in names:
    raw = os.environ.get(name)
    if raw:
      try:
        return int(raw)
      except ValueError:
        continue
  return None


def _discover_physical_core_groups() -> list[list[int]]:
  groups: dict[tuple[int, int], list[int]] = {}
  cpu_root = Path('/sys/devices/system/cpu')
  if not cpu_root.exists():
    return []
  for entry in cpu_root.iterdir():
    name = entry.name
    if not name.startswith('cpu') or not name[3:].isdigit():
      continue
    cpu_id = int(name[3:])
    pkg_file = entry / 'topology' / 'physical_package_id'
    core_file = entry / 'topology' / 'core_id'
    try:
      pkg_id = int(pkg_file.read_text(encoding='utf-8').strip())
      core_id = int(core_file.read_text(encoding='utf-8').strip())
    except OSError:
      continue
    except ValueError:
      continue
    groups.setdefault((pkg_id, core_id), []).append(cpu_id)
  ordered: list[list[int]] = []
  for key in sorted(groups):
    ordered.append(sorted(groups[key]))
  return ordered


def _configure_mpi_process_affinity() -> None:
  """Partition CPU affinity across local MPI ranks BEFORE dlopen freezes libgomp.

  OpenMPI 5 defaults to ``--bind-to core`` (one physical core per rank), and
  libgomp caches ``sched_getaffinity(0)`` inside its ELF constructor at ``dlopen``
  time. Expanding each rank's mask to a disjoint slice of physical cores lets
  OpenMP use the full non-oversubscribed node budget.
  """
  global _AFFINITY_CONFIGURED
  if _AFFINITY_CONFIGURED:
    return
  _AFFINITY_CONFIGURED = True

  if not (hasattr(os, 'sched_getaffinity') and hasattr(os, 'sched_setaffinity')):
    return

  in_mpi = any(
    bool(os.environ.get(k))
    for k in ('OMPI_COMM_WORLD_SIZE', 'PMIX_RANK', 'PMI_SIZE', 'PMI_RANK', 'SLURM_NTASKS', 'MV2_COMM_WORLD_SIZE')
  )
  if not in_mpi:
    return

  local_rank = _read_first_int_env(('OMPI_COMM_WORLD_LOCAL_RANK', 'MPI_LOCALRANKID', 'SLURM_LOCALID'))
  local_size = _read_first_int_env(('OMPI_COMM_WORLD_LOCAL_SIZE', 'MPI_LOCALNRANKS', 'SLURM_NTASKS_PER_NODE'))
  if local_rank is None or local_size is None or local_size <= 1:
    return
  if local_rank < 0 or local_rank >= local_size:
    return

  try:
    cur_aff = os.sched_getaffinity(0)
  except OSError:
    return

  core_groups = _discover_physical_core_groups()
  all_cpus = sorted(c for grp in core_groups for c in grp)
  total_cpus = len(all_cpus) if all_cpus else (os.cpu_count() or 0)
  if total_cpus <= 0:
    return

  # Respect explicit multi-core bindings (e.g. --map-by slot:PE=N) and only
  # widen when OpenMPI narrowed this rank below its fair disjoint share.
  if len(cur_aff) * local_size >= total_cpus and len(cur_aff) != total_cpus:
    return
  if len(cur_aff) >= (total_cpus // local_size) and len(cur_aff) != total_cpus:
    return

  target_cpus: list[int]
  if len(core_groups) >= local_size:
    g0 = (len(core_groups) * local_rank) // local_size
    g1 = (len(core_groups) * (local_rank + 1)) // local_size
    target_cpus = [c for grp in core_groups[g0:g1] for c in grp]
  elif all_cpus and len(all_cpus) >= local_size:
    c0 = (len(all_cpus) * local_rank) // local_size
    c1 = (len(all_cpus) * (local_rank + 1)) // local_size
    target_cpus = all_cpus[c0:c1]
  else:
    c0 = (total_cpus * local_rank) // local_size
    c1 = (total_cpus * (local_rank + 1)) // local_size
    target_cpus = list(range(c0, max(c0 + 1, c1)))

  if target_cpus:
    try:
      os.sched_setaffinity(0, set(target_cpus))
    except OSError:
      pass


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

  _configure_mpi_process_affinity()

  _BUILD_DIR.mkdir(parents=True, exist_ok=True)
  with open(_BUILD_LOCK_PATH, 'a+', encoding='utf-8') as lock_file:
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
    try:
      if _lib_needs_rebuild():
        subprocess.run(
          ['cmake', '-S', str(_CPP_DIR), '-B', str(_BUILD_DIR), '-DCMAKE_BUILD_TYPE=Release'],
          check=True,
        )
        subprocess.run(
          ['cmake', '--build', str(_BUILD_DIR), '--parallel'],
          check=True,
        )
    finally:
      fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

  # RTLD_GLOBAL lets OpenMPI 5 MCA plugins resolve libmpi symbols.
  lib = ctypes.CDLL(str(_LIB_PATH), mode=ctypes.RTLD_GLOBAL)
  lib.hipatia_view_patch_count.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
  lib.hipatia_view_patch_count.restype = ctypes.c_size_t
  lib.hipatia_view_run.argtypes = [
    ctypes.POINTER(_HipatiaViewInput),
    ctypes.POINTER(_HipatiaViewOutput),
  ]
  lib.hipatia_view_run.restype = ctypes.c_int

  lib.hipatia_mpi_env_detected.argtypes = []
  lib.hipatia_mpi_env_detected.restype = ctypes.c_int
  lib.hipatia_mpi_init_if_needed.argtypes = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
  ]
  lib.hipatia_mpi_init_if_needed.restype = ctypes.c_int
  lib.hipatia_mpi_finalize_if_needed.argtypes = []
  lib.hipatia_mpi_finalize_if_needed.restype = ctypes.c_int
  lib.hipatia_mpi_abort.argtypes = [ctypes.c_int]
  lib.hipatia_mpi_abort.restype = ctypes.c_int
  lib.hipatia_mpi_barrier.argtypes = []
  lib.hipatia_mpi_barrier.restype = ctypes.c_int
  lib.hipatia_mpi_prepare_strategy.argtypes = [ctypes.c_int]
  lib.hipatia_mpi_prepare_strategy.restype = ctypes.c_int
  lib.hipatia_mpi_thread_budget.argtypes = [
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
  ]
  lib.hipatia_mpi_thread_budget.restype = ctypes.c_int
  lib.hipatia_mpi_clear_cache.argtypes = []
  lib.hipatia_mpi_clear_cache.restype = None
  lib.hipatia_view_run_mpi.argtypes = [
    ctypes.POINTER(_HipatiaViewInput),
    ctypes.POINTER(_HipatiaViewOutput),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
  ]
  lib.hipatia_view_run_mpi.restype = ctypes.c_int

  _LIB = lib
  return lib


def _preload_lib() -> None:
  try:
    _get_lib()
  except Exception:
    # Defer error reporting until run_geometry_model is explicitly called.
    pass


_preload_lib()


def _pack_view_inputs(district, config: GeometryConfiguration, res_spec, lib, num_threads: int, omp_schedule: int, omp_chunk_size: int):
  n_bands = int(res_spec['n_bands'])
  band_growth = int(res_spec['band_growth'])

  urban_surfaces = district.urban_surfaces
  n_surfaces = len(urban_surfaces)

  surf_centroids = np.ascontiguousarray([s.centroid for s in urban_surfaces], dtype=np.float64)
  surf_normals = np.ascontiguousarray([s.normal for s in urban_surfaces], dtype=np.float64)
  surf_azimuth = np.ascontiguousarray([s.azimuth for s in urban_surfaces], dtype=np.float64)
  surf_zenith = np.ascontiguousarray([s.normal_zenith_angle for s in urban_surfaces], dtype=np.float64)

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
  cell_centroids = np.ascontiguousarray([c.perimeter_polygon.center_of_gravity for c in cells], dtype=np.float64)
  cell_normals = np.ascontiguousarray([c.perimeter_polygon.normal for c in cells], dtype=np.float64)
  cell_tau = np.ascontiguousarray([c.short_wave_transmissivity for c in cells], dtype=np.float64)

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
  keepalive = (
    surf_centroids, surf_normals, surf_azimuth, surf_zenith, surf_vert_offsets, surf_verts,
    cell_surface, cell_centroids, cell_normals, cell_tau, cell_vert_offsets, cell_verts,
    cell_tri_offsets, cell_tris,
  )
  return c_in, keepalive, cells, n_cells, n_patches, n_sky_patches, cell_surface, cell_normals, cell_tau, surf_zenith


def _alloc_view_outputs(n_cells: int, n_patches: int, n_sky_patches: int):
  patch_data = np.empty((n_patches, 4), dtype=np.float64)
  a_all = np.empty((n_patches, 3), dtype=np.float64)
  cosine_zenith_patches = np.empty((n_patches,), dtype=np.float64)
  is_shared_wall = np.empty((n_cells,), dtype=np.uint8)
  viewed_labels = np.empty((n_cells, n_patches), dtype=np.int32)
  transmissivity_patches = np.empty((n_cells, n_patches), dtype=np.float32)
  weights_sky_patches = np.empty((n_sky_patches, n_cells), dtype=np.float64)
  view_factors = np.empty((n_cells, n_cells + 2), dtype=np.float32)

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
  out_arrays = (
    patch_data, a_all, cosine_zenith_patches, is_shared_wall,
    viewed_labels, transmissivity_patches, weights_sky_patches, view_factors,
  )
  return c_out, out_arrays


def _build_view_unpack_fn(
    district,
    config: GeometryConfiguration,
    cells,
    n_cells: int,
    n_patches: int,
    n_sky_patches: int,
    out_arrays,
    cell_surface,
    cell_normals,
    cell_tau,
    surf_zenith,
    c_out: _HipatiaViewOutput,
    t_pack_s: float,
    t_proc_cpp: float,
    t_comm_mpi: float,
    t_total_0: float,
    save_outputs_allowed: bool,
):
  (
    patch_data, a_all, cosine_zenith_patches, is_shared_wall,
    viewed_labels, transmissivity_patches, weights_sky_patches, view_factors,
  ) = out_arrays

  def _unpack() -> GeometryOutput:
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
      'T_pack_in_s': t_pack_s,
      'T_proc_cpp_s': t_proc_cpp,
      'T_comm_mpi_s': t_comm_mpi,
      'T_unpack_out_s': t_unpack_1 - t_unpack_0,
      'T_total_s': time.perf_counter() - t_total_0,
      'T_patches_prepare_cpp_s': float(c_out.patches_prepare_time_seconds),
      'T_obstacles_cpp_s': float(c_out.obstacles_time_seconds),
      'T_ray_tracing_cpp_s': float(c_out.ray_tracing_time_seconds),
      'T_view_factors_weights_cpp_s': float(c_out.view_factors_weights_time_seconds),
    })

    if config.save_outputs and save_outputs_allowed:
      view_outputs.save_view_outputs(district, config.output_path)

    return GeometryOutput(district=district)

  return _unpack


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
  t_total_0 = time.perf_counter()
  t_pack_0 = time.perf_counter()
  c_in, _keepalive, cells, n_cells, n_patches, n_sky_patches, cell_surface, cell_normals, cell_tau, surf_zenith = (
    _pack_view_inputs(district, config, res_spec, lib, num_threads, omp_schedule, omp_chunk_size)
  )
  c_out, out_arrays = _alloc_view_outputs(n_cells, n_patches, n_sky_patches)
  t_pack_s = time.perf_counter() - t_pack_0

  rc = lib.hipatia_view_run(ctypes.byref(c_in), ctypes.byref(c_out))
  if rc != 0:
    raise RuntimeError(f'hipatia_view_run failed with error code {rc}')

  unpack_fn = _build_view_unpack_fn(
    district, config, cells, n_cells, n_patches, n_sky_patches, out_arrays,
    cell_surface, cell_normals, cell_tau, surf_zenith, c_out,
    t_pack_s, float(c_out.proc_time_seconds), 0.0, t_total_0, save_outputs_allowed=True,
  )
  return unpack_fn()


def _run_geometry_mpi(
    district,
    config: GeometryConfiguration,
    *,
    strategy: int,
    is_root_receiver: bool,
    gather_to_all: bool,
    is_active_in_vr: bool,
    world_rank: int = 0,
    defer_unpack: bool = False,
):
  """Compute geometry across MPI ranks + OpenMP intra-node."""
  if config.resolution not in RESOLUTIONS:
    raise ValueError(
      f"Unknown resolution '{config.resolution}': expected one of {tuple(RESOLUTIONS)}."
    )

  lib = _get_lib()
  comm_s = ctypes.c_double(0.0)

  if not is_active_in_vr and not gather_to_all:
    t0 = time.perf_counter()
    rc = lib.hipatia_view_run_mpi(None, None, int(strategy), 0, ctypes.byref(comm_s))
    if rc != 0:
      raise RuntimeError(f'hipatia_view_run_mpi (skip) failed with error code {rc}')
    LAST_VIEW_TIMINGS.clear()
    LAST_VIEW_TIMINGS.update({
      'T_pack_in_s': 0.0,
      'T_proc_cpp_s': 0.0,
      'T_comm_mpi_s': float(comm_s.value),
      'T_unpack_out_s': 0.0,
      'T_total_s': time.perf_counter() - t0,
    })
    return (None, None) if defer_unpack else None

  res_spec = RESOLUTIONS[config.resolution]
  n_bands = int(res_spec['n_bands'])
  band_growth = int(res_spec['band_growth'])
  t_total_0 = time.perf_counter()
  t_pack_0 = time.perf_counter()

  if not is_active_in_vr and gather_to_all:
    urban_surfaces = district.urban_surfaces
    cells = []
    cell_surface_list = []
    for s_idx, surf in enumerate(urban_surfaces):
      surf_cells = surf.cells or []
      cells.extend(surf_cells)
      cell_surface_list.extend([s_idx] * len(surf_cells))
    n_cells = len(cells)
    cell_surface = np.asarray(cell_surface_list, dtype=np.int32)
    cell_normals = np.ascontiguousarray([c.perimeter_polygon.normal for c in cells], dtype=np.float64)
    cell_tau = np.ascontiguousarray([c.short_wave_transmissivity for c in cells], dtype=np.float64)
    surf_zenith = np.ascontiguousarray([s.normal_zenith_angle for s in urban_surfaces], dtype=np.float64)
    n_patches = int(lib.hipatia_view_patch_count(n_bands, band_growth))
    n_sky_patches = n_patches // 2
    c_in = _HipatiaViewInput(
      n_surfaces=len(urban_surfaces),
      n_cells=n_cells,
      n_bands=n_bands,
      band_growth=band_growth,
    )
    c_out, out_arrays = _alloc_view_outputs(n_cells, n_patches, n_sky_patches)
    t_pack_s = time.perf_counter() - t_pack_0
    rc = lib.hipatia_view_run_mpi(ctypes.byref(c_in), ctypes.byref(c_out), int(strategy), 1, ctypes.byref(comm_s))
    if rc != 0:
      raise RuntimeError(f'hipatia_view_run_mpi (bcast recv) failed with error code {rc}')
    unpack_fn = _build_view_unpack_fn(
      district, config, cells, n_cells, n_patches, n_sky_patches, out_arrays,
      cell_surface, cell_normals, cell_tau, surf_zenith, c_out,
      t_pack_s, float(c_out.proc_time_seconds), float(comm_s.value), t_total_0,
      save_outputs_allowed=(world_rank == 0),
    )
    if defer_unpack:
      return None, unpack_fn
    return unpack_fn()

  need_outputs = is_root_receiver or gather_to_all
  c_in, _keepalive, cells, n_cells, n_patches, n_sky_patches, cell_surface, cell_normals, cell_tau, surf_zenith = (
    _pack_view_inputs(district, config, res_spec, lib, 0, 0, 0)
  )
  if need_outputs:
    c_out, out_arrays = _alloc_view_outputs(n_cells, n_patches, n_sky_patches)
  else:
    c_out = _HipatiaViewOutput()
    out_arrays = None
  t_pack_s = time.perf_counter() - t_pack_0

  rc = lib.hipatia_view_run_mpi(
    ctypes.byref(c_in),
    ctypes.byref(c_out),
    int(strategy),
    1 if gather_to_all else 0,
    ctypes.byref(comm_s),
  )
  if rc != 0:
    raise RuntimeError(f'hipatia_view_run_mpi failed with error code {rc}')

  t_proc_cpp = float(c_out.proc_time_seconds)
  t_comm_mpi = float(comm_s.value)

  if not need_outputs:
    LAST_VIEW_TIMINGS.clear()
    LAST_VIEW_TIMINGS.update({
      'T_pack_in_s': t_pack_s,
      'T_proc_cpp_s': t_proc_cpp,
      'T_comm_mpi_s': t_comm_mpi,
      'T_unpack_out_s': 0.0,
      'T_total_s': time.perf_counter() - t_total_0,
    })
    return (None, None) if defer_unpack else None

  unpack_fn = _build_view_unpack_fn(
    district, config, cells, n_cells, n_patches, n_sky_patches, out_arrays,
    cell_surface, cell_normals, cell_tau, surf_zenith, c_out,
    t_pack_s, t_proc_cpp, t_comm_mpi, t_total_0,
    save_outputs_allowed=(world_rank == 0),
  )
  if defer_unpack:
    return None, unpack_fn
  return unpack_fn()


def run_geometry_model(district, config: GeometryConfiguration) -> GeometryOutput:
  """Compute the geometry state consumed by the radiation model via native C++17 + OpenMP."""
  return _run_geometry_native(district, config, num_threads=0, omp_schedule=0, omp_chunk_size=0)


__all__ = ['run_geometry_model']
