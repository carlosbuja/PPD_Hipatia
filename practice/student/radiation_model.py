"""Editable boundary of the short-wave radiation model (C++17 flat 1D bridge via ctypes)."""

from __future__ import annotations

import ctypes
import os
import time
import warnings

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

from exports_and_plots.rad_outputs import save_global_irradiance_to_csv
import helpers.constants as cte
from practice.infrastructure.contracts import RadiationConfiguration, RadiationOutput
from practice.student.geometry_model import _get_lib as _get_base_lib

_BEAM_MODE_MAP = {
  'euclidean': 0,
  'angular': 1,
  'average': 2,
}

_SKY_MODEL_MAP = {
  'isotropic': 0,
  'anisotropic-perez': 1,
}

_METRIC_NAMES = (
  'beam_irradiance',
  'diffuse_irradiance',
  'reflected_irradiance',
  'global_irradiance',
  'BSR',
  'DSR',
  'GSR',
  'RR',
  'SSR',
  'beam_sun_hours',
)
_N_METRICS = len(_METRIC_NAMES)

_DAYS_PER_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_HOURS_PER_DAY = 24
_STD_MONTH_OFFSETS = np.zeros(len(_DAYS_PER_MONTH) + 1, dtype=np.uintp)
np.cumsum([d * _HOURS_PER_DAY for d in _DAYS_PER_MONTH], out=_STD_MONTH_OFFSETS[1:])

_ANNUAL_TOL_PCT = 2.0
_HOURLY_TOL_PCT = 10.0
_MAX_HOURS_OVER_TOL = 400
_MAX_SINK_SHARE_PCT = 1.0
_MAX_MESH_GAP_PCT = 0.01

LAST_RAD_TIMINGS: dict[str, float] = {}
_RAD_LIB: ctypes.CDLL | None = None


class _HipatiaRadInput(ctypes.Structure):
  _fields_ = [
    ('n_surfaces', ctypes.c_size_t),
    ('n_cells', ctypes.c_size_t),
    ('n_patches', ctypes.c_size_t),
    ('n_timesteps', ctypes.c_size_t),
    ('n_months', ctypes.c_size_t),
    ('hours_per_day', ctypes.c_size_t),
    ('beam_mode', ctypes.c_int),
    ('sky_model', ctypes.c_int),
    ('num_threads', ctypes.c_int),
    ('terrain_first_cell_idx', ctypes.c_int32),
    ('terrain_reflectivity', ctypes.c_double),
    ('min_solar_elevation', ctypes.c_double),
    ('aperture_area', ctypes.c_double),
    ('hour_to_seconds', ctypes.c_double),
    ('hourly_tol_pct', ctypes.c_double),
    ('month_hour_offsets', ctypes.POINTER(ctypes.c_size_t)),
    ('surf_zenith', ctypes.POINTER(ctypes.c_double)),
    ('cell_surface', ctypes.POINTER(ctypes.c_int32)),
    ('cell_normals', ctypes.POINTER(ctypes.c_double)),
    ('cell_areas', ctypes.POINTER(ctypes.c_double)),
    ('cell_rho', ctypes.POINTER(ctypes.c_double)),
    ('cell_tau', ctypes.POINTER(ctypes.c_double)),
    ('patch_data', ctypes.POINTER(ctypes.c_double)),
    ('a_all', ctypes.POINTER(ctypes.c_double)),
    ('transmissivity_patches', ctypes.POINTER(ctypes.c_float)),
    ('view_factors', ctypes.POINTER(ctypes.c_float)),
    ('solar_az_deg', ctypes.POINTER(ctypes.c_double)),
    ('solar_elev_deg', ctypes.POINTER(ctypes.c_double)),
    ('beam_horiz', ctypes.POINTER(ctypes.c_double)),
    ('diffuse_horiz', ctypes.POINTER(ctypes.c_double)),
  ]


class _HipatiaRadOutput(ctypes.Structure):
  _fields_ = [
    ('beam_irradiance', ctypes.POINTER(ctypes.c_float)),
    ('diffuse_irradiance', ctypes.POINTER(ctypes.c_float)),
    ('reflected_irradiance', ctypes.POINTER(ctypes.c_float)),
    ('global_irradiance', ctypes.POINTER(ctypes.c_float)),
    ('unoccluded_beam_irradiance', ctypes.POINTER(ctypes.c_float)),
    ('unoccluded_diffuse_irradiance', ctypes.POINTER(ctypes.c_float)),
    ('surf_unoccluded_reflected', ctypes.POINTER(ctypes.c_float)),
    ('monthly_metrics', ctypes.POINTER(ctypes.c_float)),
    ('annual_metrics', ctypes.POINTER(ctypes.c_double)),
    ('energy_input', ctypes.c_double),
    ('energy_absorbed', ctypes.c_double),
    ('energy_to_sky', ctypes.c_double),
    ('energy_to_sink', ctypes.c_double),
    ('uncomputed_energy', ctypes.c_double),
    ('energy_balance', ctypes.c_double),
    ('eta_annual_pct', ctypes.c_double),
    ('eta_hourly_mean_abs_pct', ctypes.c_double),
    ('eta_hourly_worst_pct', ctypes.c_double),
    ('worst_solar_elev_deg', ctypes.c_double),
    ('n_hours_over_tol', ctypes.c_size_t),
    ('proc_time_seconds', ctypes.c_double),
    ('beam_time_seconds', ctypes.c_double),
    ('diffuse_time_seconds', ctypes.c_double),
    ('reflected_lu_time_seconds', ctypes.c_double),
    ('reflected_solve_time_seconds', ctypes.c_double),
    ('epilogue_time_seconds', ctypes.c_double),
  ]


def _get_rad_lib() -> ctypes.CDLL:
  global _RAD_LIB
  if _RAD_LIB is not None:
    return _RAD_LIB

  lib = _get_base_lib()
  lib.hipatia_rad_run.argtypes = [
    ctypes.POINTER(_HipatiaRadInput),
    ctypes.POINTER(_HipatiaRadOutput),
  ]
  lib.hipatia_rad_run.restype = ctypes.c_int
  lib.hipatia_rad_run_mpi.argtypes = [
    ctypes.POINTER(_HipatiaRadInput),
    ctypes.POINTER(_HipatiaRadOutput),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
  ]
  lib.hipatia_rad_run_mpi.restype = ctypes.c_int
  _RAD_LIB = lib
  return lib


def _preload_rad_lib() -> None:
  try:
    _get_rad_lib()
  except Exception:
    pass


_preload_rad_lib()


def _extract_canonical_view_factors(district, cells: list) -> np.ndarray:
  vf_obj = district.urban_surfaces_view_factors
  surf_idx = vf_obj.surface_index
  n_cells = len(cells)
  is_canonical = (
    surf_idx.get('Sink') == n_cells
    and surf_idx.get('Sky') == n_cells + 1
    and len(surf_idx) == n_cells + 2
    and all(surf_idx.get(str(c.id)) == i for i, c in enumerate(cells))
  )
  if is_canonical:
    return np.ascontiguousarray(vf_obj.values, dtype=np.float32)

  row_order = [surf_idx[str(c.id)] for c in cells]
  col_order = row_order + [surf_idx['Sink'], surf_idx['Sky']]
  return np.ascontiguousarray(vf_obj.values[np.ix_(row_order, col_order)], dtype=np.float32)


def _run_radiation_native(
    district,
    config: RadiationConfiguration,
    *,
    num_threads: int = 0,
) -> RadiationOutput:
  """Compute short-wave radiation over the geometry-ready District via C++17 + OpenMP."""
  if config.beam_rad_mode not in _BEAM_MODE_MAP:
    raise ValueError(
      f"Unknown beam_rad_mode '{config.beam_rad_mode}': expected one of {tuple(_BEAM_MODE_MAP)}."
    )
  if config.sky_model not in _SKY_MODEL_MAP:
    raise ValueError(
      f"Unknown sky_model '{config.sky_model}': expected one of {tuple(_SKY_MODEL_MAP)}."
    )

  lib = _get_rad_lib()
  beam_mode = _BEAM_MODE_MAP[config.beam_rad_mode]
  sky_model = _SKY_MODEL_MAP[config.sky_model]

  t_total_0 = time.perf_counter()

  # ── Pack inputs (T_pack_in_s) ───────────────────────────────────────────
  t_pack_0 = time.perf_counter()
  urban_surfaces = district.urban_surfaces
  n_surfaces = len(urban_surfaces)

  flat_view = getattr(district, '_hipatia_flat_view', None)
  has_flat_cache = (
    flat_view is not None
    and 'cells' in flat_view
    and 'surf_zenith' in flat_view
    and 'cell_surface' in flat_view
    and 'cell_normals' in flat_view
    and 'cell_tau' in flat_view
  )

  if has_flat_cache:
    cells = flat_view['cells']
    cell_surface = np.ascontiguousarray(flat_view['cell_surface'], dtype=np.int32)
    cell_normals = np.ascontiguousarray(flat_view['cell_normals'], dtype=np.float64)
    cell_tau = np.ascontiguousarray(flat_view['cell_tau'], dtype=np.float64)
    surf_zenith = np.ascontiguousarray(flat_view['surf_zenith'], dtype=np.float64)
    transmissivity_patches = np.ascontiguousarray(flat_view['transmissivity_patches'], dtype=np.float32)
    view_factors = np.ascontiguousarray(flat_view['view_factors'], dtype=np.float32)
  else:
    cells = []
    cell_surface_list = []
    for s_idx, surf in enumerate(urban_surfaces):
      surf_cells = surf.cells or []
      cells.extend(surf_cells)
      cell_surface_list.extend([s_idx] * len(surf_cells))
    cell_surface = np.asarray(cell_surface_list, dtype=np.int32)
    cell_normals = np.ascontiguousarray(
      [c.perimeter_polygon.normal for c in cells], dtype=np.float64
    )
    cell_tau = np.ascontiguousarray(
      [c.short_wave_transmissivity for c in cells], dtype=np.float64
    )
    surf_zenith = np.ascontiguousarray(
      [s.normal_zenith_angle for s in urban_surfaces], dtype=np.float64
    )
    transmissivity_patches = np.ascontiguousarray(
      np.vstack([np.asarray(c.transmissivity_patches, dtype=np.float32) for c in cells]),
      dtype=np.float32,
    )
    view_factors = _extract_canonical_view_factors(district, cells)

  n_cells = len(cells)
  cell_areas = np.ascontiguousarray([c.perimeter_polygon.area for c in cells], dtype=np.float64)
  cell_rho = np.ascontiguousarray([c.short_wave_reflectivity for c in cells], dtype=np.float64)

  terrain_first_cell_idx = -1
  terrain_reflectivity = 0.0
  cell_offset = 0
  for surf in urban_surfaces:
    surf_cells = surf.cells or []
    if getattr(surf, 'type', None) == 'Terrain' and terrain_first_cell_idx < 0:
      if surf_cells:
        terrain_first_cell_idx = cell_offset
        terrain_reflectivity = float(
          np.mean([float(c.short_wave_reflectivity) for c in surf_cells])
        )
      break
    cell_offset += len(surf_cells)

  patches_dict = district.patches_data
  patch_data = np.ascontiguousarray(patches_dict['patch_data'], dtype=np.float64)
  a_all = np.ascontiguousarray(patches_dict['a_all'], dtype=np.float64)
  n_patches = int(patch_data.shape[0])

  weather = district.boundaries_weather_data
  solar_az_deg = np.ascontiguousarray(weather['solar_az'], dtype=np.float64)
  solar_elev_deg = np.ascontiguousarray(weather['solar_elev'], dtype=np.float64)
  beam_horiz = np.ascontiguousarray(weather['beam_horiz'], dtype=np.float64)
  diffuse_horiz = np.ascontiguousarray(weather['diffuse_horiz'], dtype=np.float64)
  n_timesteps = int(beam_horiz.shape[0])

  expected_annual_hours = int(_STD_MONTH_OFFSETS[-1])
  if n_timesteps == expected_annual_hours:
    n_months = len(_DAYS_PER_MONTH)
    hours_per_day = _HOURS_PER_DAY
    month_offsets_ptr = _STD_MONTH_OFFSETS.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t))
  else:
    if sky_model == _SKY_MODEL_MAP['anisotropic-perez']:
      warnings.warn(
        f"Input has {n_timesteps} timesteps (expected {expected_annual_hours} for an annual hourly "
        "simulation). Eccentricity correction ε₀ will be set to 1.0 for all "
        "timesteps, which may reduce accuracy of the sky brightness parameter Δ.",
        UserWarning,
        stacklevel=2,
      )
    n_months = 0
    hours_per_day = 0
    month_offsets_ptr = ctypes.POINTER(ctypes.c_size_t)()

  aperture_area = float(district.terrain.perimeter_surface.perimeter_area)
  hour_to_seconds = float(cte.HOUR_TO_SECONDS)

  # Pre-allocate zero-copy output buffers
  beam_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
  diffuse_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
  reflected_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
  global_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
  unoccluded_beam_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
  unoccluded_diffuse_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
  surf_unoccluded_reflected = np.empty((n_surfaces, n_timesteps), dtype=np.float32)
  annual_metrics = np.empty((n_cells, _N_METRICS), dtype=np.float64)

  if n_months > 0:
    monthly_metrics = np.empty((n_cells, _N_METRICS, n_months), dtype=np.float32)
    monthly_metrics_ptr = monthly_metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
  else:
    monthly_metrics = None
    monthly_metrics_ptr = ctypes.POINTER(ctypes.c_float)()

  c_in = _HipatiaRadInput(
    n_surfaces=n_surfaces,
    n_cells=n_cells,
    n_patches=n_patches,
    n_timesteps=n_timesteps,
    n_months=n_months,
    hours_per_day=hours_per_day,
    beam_mode=beam_mode,
    sky_model=sky_model,
    num_threads=int(num_threads),
    terrain_first_cell_idx=terrain_first_cell_idx,
    terrain_reflectivity=terrain_reflectivity,
    min_solar_elevation=float(config.min_solar_elevation),
    aperture_area=aperture_area,
    hour_to_seconds=hour_to_seconds,
    hourly_tol_pct=_HOURLY_TOL_PCT,
    month_hour_offsets=month_offsets_ptr,
    surf_zenith=surf_zenith.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_surface=cell_surface.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    cell_normals=cell_normals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_areas=cell_areas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_rho=cell_rho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_tau=cell_tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    patch_data=patch_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    a_all=a_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    transmissivity_patches=transmissivity_patches.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    view_factors=view_factors.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    solar_az_deg=solar_az_deg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    solar_elev_deg=solar_elev_deg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    beam_horiz=beam_horiz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    diffuse_horiz=diffuse_horiz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
  )

  c_out = _HipatiaRadOutput(
    beam_irradiance=beam_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    diffuse_irradiance=diffuse_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    reflected_irradiance=reflected_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    global_irradiance=global_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    unoccluded_beam_irradiance=unoccluded_beam_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    unoccluded_diffuse_irradiance=unoccluded_diffuse_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    surf_unoccluded_reflected=surf_unoccluded_reflected.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    monthly_metrics=monthly_metrics_ptr,
    annual_metrics=annual_metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
  )
  t_pack_1 = time.perf_counter()

  # ── Execute native C++ kernel (T_proc_cpp_s) ────────────────────────────
  rc = lib.hipatia_rad_run(ctypes.byref(c_in), ctypes.byref(c_out))
  if rc != 0:
    raise RuntimeError(f'hipatia_rad_run failed with error code {rc}')
  t_proc_cpp = float(c_out.proc_time_seconds)

  # ── Unpack outputs back onto District and Cells (T_unpack_out_s) ────────
  t_unpack_0 = time.perf_counter()
  annual_list = annual_metrics.tolist()
  c_idx = 0
  for s_idx, surf in enumerate(urban_surfaces):
    surf_urefl = surf_unoccluded_reflected[s_idx]
    for cell in (surf.cells or []):
      cell.beam_irradiance['hour'] = beam_irradiance[c_idx]
      cell.diffuse_irradiance['hour'] = diffuse_irradiance[c_idx]
      cell.reflected_irradiance['hour'] = reflected_irradiance[c_idx]
      cell.global_irradiance['hour'] = global_irradiance[c_idx]
      cell.unoccluded_beam_irradiance = unoccluded_beam_irradiance[c_idx]
      cell.unoccluded_diffuse_irradiance = unoccluded_diffuse_irradiance[c_idx]
      cell.unoccluded_reflected_irradiance = surf_urefl

      ann_row = annual_list[c_idx]
      ann_dict = {m_name: ann_row[m_idx] for m_idx, m_name in enumerate(_METRIC_NAMES)}
      if monthly_metrics is not None:
        mon_mat = monthly_metrics[c_idx]
        mon_dict = {m_name: mon_mat[m_idx] for m_idx, m_name in enumerate(_METRIC_NAMES)}
        cell.radiation_metrics = {'monthly': mon_dict, 'annual': ann_dict}
      else:
        cell.radiation_metrics = {'annual': ann_dict}
      c_idx += 1

  district.energy_input = float(c_out.energy_input)
  district.energy_absorbed = float(c_out.energy_absorbed)
  district.energy_to_sky = float(c_out.energy_to_sky)
  district.energy_to_sink = float(c_out.energy_to_sink)
  district.uncomputed_energy = float(c_out.uncomputed_energy)
  district.energy_balance = float(c_out.energy_balance)

  terrain_cells_area = sum(
    c.perimeter_polygon.area
    for s in urban_surfaces if getattr(s, 'type', None) == 'Terrain'
    for c in (s.cells or [])
  )
  roof_area = sum(
    s.area
    for s in urban_surfaces
    if getattr(s, 'type', None) == 'Roof' and not getattr(s, 'is_vegetation', False)
  )
  mesh_gap_pct = (
    ((terrain_cells_area - (aperture_area - roof_area)) / roof_area * 100.0)
    if roof_area > 0.0 else 0.0
  )

  annual_model = (
    district.energy_absorbed
    + district.energy_to_sky
    + district.energy_to_sink
    + district.uncomputed_energy
  )
  sink_share = district.energy_to_sink / max(annual_model, 1e-12) * 100.0
  uncomputed_share = district.uncomputed_energy / max(annual_model, 1e-12) * 100.0
  eta_annual = float(c_out.eta_annual_pct)
  n_hours_over_tol = int(c_out.n_hours_over_tol)

  if config.verbose:
    j_to_mwh = 1.0 / (1e6 * hour_to_seconds)
    print()
    print(
      f'[ENERGY BALANCE] Mesh gap: {mesh_gap_pct:+.3f} % of building footprint area '
      f'(still meshed under buildings,double-counts incoming radiation)'
    )
    print(
      f'[ENERGY BALANCE] Annual: input {district.energy_input * j_to_mwh:,.2f} MWh | absorbed '
      f'{district.energy_absorbed * j_to_mwh:,.2f} | to sky {district.energy_to_sky * j_to_mwh:,.2f} | '
      f'to sink {district.energy_to_sink * j_to_mwh:,.2f} ({sink_share:.2f} %)'
    )
    print(
      f'[ENERGY BALANCE] Reflected radiation reaching a transmissive element and not '
      f're-emitted (model limitation): {district.uncomputed_energy * j_to_mwh:,.2f} MWh '
      f'({uncomputed_share:.2f} %)'
    )
    print(
      f'[ENERGY BALANCE] (District absorbed + escaped sky + escaped sink + lost transmitted) - sky input: '
      f'{district.energy_balance * j_to_mwh:+,.2f} MWh ({eta_annual:+.3f} %) | hourly mean |eta| '
      f'{c_out.eta_hourly_mean_abs_pct:.3f} %, worst {c_out.eta_hourly_worst_pct:+.3f} % '
      f'(elev {c_out.worst_solar_elev_deg:.1f} deg) | hours > {_HOURLY_TOL_PCT:.0f} %: {n_hours_over_tol}'
    )

  if abs(mesh_gap_pct) >= _MAX_MESH_GAP_PCT:
    warnings.warn(
      f'[ENERGY BALANCE] Ghost ground under buildings: {mesh_gap_pct:+.4f} % '
      f'exceeds {_MAX_MESH_GAP_PCT} % - terrain cells too coarse.'
    )
  if sink_share >= _MAX_SINK_SHARE_PCT:
    warnings.warn(
      f'[ENERGY BALANCE] Sink share {sink_share:.2f} % exceeds {_MAX_SINK_SHARE_PCT} % '
      f'- terrain margin too small for the balance.'
    )
  if abs(eta_annual) >= _ANNUAL_TOL_PCT:
    warnings.warn(
      f'[ENERGY BALANCE] Annual balance error {eta_annual:+.3f} % '
      f'exceeds {_ANNUAL_TOL_PCT:+.2f} %.'
    )
  if n_hours_over_tol > _MAX_HOURS_OVER_TOL:
    warnings.warn(
      f'[ENERGY BALANCE] {n_hours_over_tol} hours exceed {_HOURLY_TOL_PCT} % '
      f'hourly tolerance (max allowed: {_MAX_HOURS_OVER_TOL}).'
    )

  t_unpack_1 = time.perf_counter()

  LAST_RAD_TIMINGS.clear()
  LAST_RAD_TIMINGS.update({
    'T_pack_in_s': t_pack_1 - t_pack_0,
    'T_proc_cpp_s': t_proc_cpp,
    'T_unpack_out_s': t_unpack_1 - t_unpack_0,
    'T_total_s': time.perf_counter() - t_total_0,
    'T_beam_cpp_s': float(c_out.beam_time_seconds),
    'T_diffuse_cpp_s': float(c_out.diffuse_time_seconds),
    'T_reflected_lu_cpp_s': float(c_out.reflected_lu_time_seconds),
    'T_reflected_solve_cpp_s': float(c_out.reflected_solve_time_seconds),
    'T_epilogue_cpp_s': float(c_out.epilogue_time_seconds),
  })

  if config.save_outputs:
    save_global_irradiance_to_csv(
      config.output_path,
      weather['hour_year'],
      urban_surfaces,
      global_irradiance,
    )

  return RadiationOutput(district=district)


def _build_rad_unpack_fn(
    district,
    config: RadiationConfiguration,
    urban_surfaces,
    weather,
    aperture_area: float,
    hour_to_seconds: float,
    c_out: _HipatiaRadOutput,
    beam_irradiance: np.ndarray,
    diffuse_irradiance: np.ndarray,
    reflected_irradiance: np.ndarray,
    global_irradiance: np.ndarray,
    unoccluded_beam_irradiance: np.ndarray,
    unoccluded_diffuse_irradiance: np.ndarray,
    surf_unoccluded_reflected: np.ndarray,
    monthly_metrics: np.ndarray | None,
    annual_metrics: np.ndarray,
    t_pack_s: float,
    t_proc_cpp: float,
    t_comm_mpi: float,
    t_total_0: float,
    save_outputs_allowed: bool,
):
  def _unpack() -> RadiationOutput:
    t_unpack_0 = time.perf_counter()
    annual_list = annual_metrics.tolist()
    c_idx = 0
    for s_idx, surf in enumerate(urban_surfaces):
      surf_urefl = surf_unoccluded_reflected[s_idx]
      for cell in (surf.cells or []):
        cell.beam_irradiance['hour'] = beam_irradiance[c_idx]
        cell.diffuse_irradiance['hour'] = diffuse_irradiance[c_idx]
        cell.reflected_irradiance['hour'] = reflected_irradiance[c_idx]
        cell.global_irradiance['hour'] = global_irradiance[c_idx]
        cell.unoccluded_beam_irradiance = unoccluded_beam_irradiance[c_idx]
        cell.unoccluded_diffuse_irradiance = unoccluded_diffuse_irradiance[c_idx]
        cell.unoccluded_reflected_irradiance = surf_urefl

        ann_row = annual_list[c_idx]
        ann_dict = {m_name: ann_row[m_idx] for m_idx, m_name in enumerate(_METRIC_NAMES)}
        if monthly_metrics is not None:
          mon_mat = monthly_metrics[c_idx]
          mon_dict = {m_name: mon_mat[m_idx] for m_idx, m_name in enumerate(_METRIC_NAMES)}
          cell.radiation_metrics = {'monthly': mon_dict, 'annual': ann_dict}
        else:
          cell.radiation_metrics = {'annual': ann_dict}
        c_idx += 1

    district.energy_input = float(c_out.energy_input)
    district.energy_absorbed = float(c_out.energy_absorbed)
    district.energy_to_sky = float(c_out.energy_to_sky)
    district.energy_to_sink = float(c_out.energy_to_sink)
    district.uncomputed_energy = float(c_out.uncomputed_energy)
    district.energy_balance = float(c_out.energy_balance)

    terrain_cells_area = sum(
      c.perimeter_polygon.area
      for s in urban_surfaces if getattr(s, 'type', None) == 'Terrain'
      for c in (s.cells or [])
    )
    roof_area = sum(
      s.area
      for s in urban_surfaces
      if getattr(s, 'type', None) == 'Roof' and not getattr(s, 'is_vegetation', False)
    )
    mesh_gap_pct = (
      ((terrain_cells_area - (aperture_area - roof_area)) / roof_area * 100.0)
      if roof_area > 0.0 else 0.0
    )

    annual_model = (
      district.energy_absorbed
      + district.energy_to_sky
      + district.energy_to_sink
      + district.uncomputed_energy
    )
    sink_share = district.energy_to_sink / max(annual_model, 1e-12) * 100.0
    uncomputed_share = district.uncomputed_energy / max(annual_model, 1e-12) * 100.0
    eta_annual = float(c_out.eta_annual_pct)
    n_hours_over_tol = int(c_out.n_hours_over_tol)

    if config.verbose:
      j_to_mwh = 1.0 / (1e6 * hour_to_seconds)
      print()
      print(
        f'[ENERGY BALANCE] Mesh gap: {mesh_gap_pct:+.3f} % of building footprint area '
        f'(still meshed under buildings,double-counts incoming radiation)'
      )
      print(
        f'[ENERGY BALANCE] Annual: input {district.energy_input * j_to_mwh:,.2f} MWh | absorbed '
        f'{district.energy_absorbed * j_to_mwh:,.2f} | to sky {district.energy_to_sky * j_to_mwh:,.2f} | '
        f'to sink {district.energy_to_sink * j_to_mwh:,.2f} ({sink_share:.2f} %)'
      )
      print(
        f'[ENERGY BALANCE] Reflected radiation reaching a transmissive element and not '
        f're-emitted (model limitation): {district.uncomputed_energy * j_to_mwh:,.2f} MWh '
        f'({uncomputed_share:.2f} %)'
      )
      print(
        f'[ENERGY BALANCE] (District absorbed + escaped sky + escaped sink + lost transmitted) - sky input: '
        f'{district.energy_balance * j_to_mwh:+,.2f} MWh ({eta_annual:+.3f} %) | hourly mean |eta| '
        f'{c_out.eta_hourly_mean_abs_pct:.3f} %, worst {c_out.eta_hourly_worst_pct:+.3f} % '
        f'(elev {c_out.worst_solar_elev_deg:.1f} deg) | hours > {_HOURLY_TOL_PCT:.0f} %: {n_hours_over_tol}'
      )

    if abs(mesh_gap_pct) >= _MAX_MESH_GAP_PCT:
      warnings.warn(
        f'[ENERGY BALANCE] Ghost ground under buildings: {mesh_gap_pct:+.4f} % '
        f'exceeds {_MAX_MESH_GAP_PCT} % - terrain cells too coarse.'
      )
    if sink_share >= _MAX_SINK_SHARE_PCT:
      warnings.warn(
        f'[ENERGY BALANCE] Sink share {sink_share:.2f} % exceeds {_MAX_SINK_SHARE_PCT} % '
        f'- terrain margin too small for the balance.'
      )
    if abs(eta_annual) >= _ANNUAL_TOL_PCT:
      warnings.warn(
        f'[ENERGY BALANCE] Annual balance error {eta_annual:+.3f} % '
        f'exceeds {_ANNUAL_TOL_PCT:+.2f} %.'
      )
    if n_hours_over_tol > _MAX_HOURS_OVER_TOL:
      warnings.warn(
        f'[ENERGY BALANCE] {n_hours_over_tol} hours exceed {_HOURLY_TOL_PCT} % '
        f'hourly tolerance (max allowed: {_MAX_HOURS_OVER_TOL}).'
      )

    t_unpack_1 = time.perf_counter()

    LAST_RAD_TIMINGS.clear()
    LAST_RAD_TIMINGS.update({
      'T_pack_in_s': t_pack_s,
      'T_proc_cpp_s': t_proc_cpp,
      'T_comm_mpi_s': t_comm_mpi,
      'T_unpack_out_s': t_unpack_1 - t_unpack_0,
      'T_total_s': time.perf_counter() - t_total_0,
      'T_beam_cpp_s': float(c_out.beam_time_seconds),
      'T_diffuse_cpp_s': float(c_out.diffuse_time_seconds),
      'T_reflected_lu_cpp_s': float(c_out.reflected_lu_time_seconds),
      'T_reflected_solve_cpp_s': float(c_out.reflected_solve_time_seconds),
      'T_epilogue_cpp_s': float(c_out.epilogue_time_seconds),
    })

    if config.save_outputs and save_outputs_allowed:
      save_global_irradiance_to_csv(
        config.output_path,
        weather['hour_year'],
        urban_surfaces,
        global_irradiance,
      )

    return RadiationOutput(district=district)

  return _unpack


def _run_radiation_mpi(
    district,
    config: RadiationConfiguration,
    *,
    strategy: int,
    use_view_cache: bool,
    is_root_receiver: bool,
    gather_to_all: bool,
    is_active_in_vr: bool,
    world_rank: int = 0,
    n_patches_override: int | None = None,
    defer_unpack: bool = False,
):
  """Compute short-wave radiation across MPI ranks + OpenMP intra-node."""
  if config.beam_rad_mode not in _BEAM_MODE_MAP:
    raise ValueError(
      f"Unknown beam_rad_mode '{config.beam_rad_mode}': expected one of {tuple(_BEAM_MODE_MAP)}."
    )
  if config.sky_model not in _SKY_MODEL_MAP:
    raise ValueError(
      f"Unknown sky_model '{config.sky_model}': expected one of {tuple(_SKY_MODEL_MAP)}."
    )

  lib = _get_rad_lib()
  comm_s = ctypes.c_double(0.0)

  if not is_active_in_vr and not gather_to_all:
    t0 = time.perf_counter()
    rc = lib.hipatia_rad_run_mpi(None, None, int(strategy), 0, 0, ctypes.byref(comm_s))
    if rc != 0:
      raise RuntimeError(f'hipatia_rad_run_mpi (skip) failed with error code {rc}')
    LAST_RAD_TIMINGS.clear()
    LAST_RAD_TIMINGS.update({
      'T_pack_in_s': 0.0,
      'T_proc_cpp_s': 0.0,
      'T_comm_mpi_s': float(comm_s.value),
      'T_unpack_out_s': 0.0,
      'T_total_s': time.perf_counter() - t0,
    })
    return (None, None) if defer_unpack else None

  t_total_0 = time.perf_counter()
  t_pack_0 = time.perf_counter()
  need_outputs = is_root_receiver or gather_to_all

  urban_surfaces = district.urban_surfaces
  n_surfaces = len(urban_surfaces)
  weather = district.boundaries_weather_data
  n_timesteps = int(np.asarray(weather['beam_horiz']).shape[0])
  expected_annual_hours = int(_STD_MONTH_OFFSETS[-1])
  if n_timesteps == expected_annual_hours:
    n_months = len(_DAYS_PER_MONTH)
    hours_per_day = _HOURS_PER_DAY
    month_offsets_ptr = _STD_MONTH_OFFSETS.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t))
  else:
    n_months = 0
    hours_per_day = 0
    month_offsets_ptr = ctypes.POINTER(ctypes.c_size_t)()

  aperture_area = float(district.terrain.perimeter_surface.perimeter_area)
  hour_to_seconds = float(cte.HOUR_TO_SECONDS)

  if not is_active_in_vr and gather_to_all:
    n_cells = sum(len(s.cells or []) for s in urban_surfaces)
    n_patches = int(n_patches_override) if n_patches_override is not None else int(district.patches_data['patch_data'].shape[0])
    beam_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    diffuse_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    reflected_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    global_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    unoccluded_beam_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    unoccluded_diffuse_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    surf_unoccluded_reflected = np.empty((n_surfaces, n_timesteps), dtype=np.float32)
    annual_metrics = np.empty((n_cells, _N_METRICS), dtype=np.float64)
    if n_months > 0:
      monthly_metrics = np.empty((n_cells, _N_METRICS, n_months), dtype=np.float32)
      monthly_metrics_ptr = monthly_metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
      monthly_metrics = None
      monthly_metrics_ptr = ctypes.POINTER(ctypes.c_float)()

    c_in = _HipatiaRadInput(
      n_surfaces=n_surfaces,
      n_cells=n_cells,
      n_patches=n_patches,
      n_timesteps=n_timesteps,
      n_months=n_months,
      hours_per_day=hours_per_day,
      beam_mode=_BEAM_MODE_MAP[config.beam_rad_mode],
      sky_model=_SKY_MODEL_MAP[config.sky_model],
      num_threads=0,
    )
    c_out = _HipatiaRadOutput(
      beam_irradiance=beam_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      diffuse_irradiance=diffuse_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      reflected_irradiance=reflected_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      global_irradiance=global_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      unoccluded_beam_irradiance=unoccluded_beam_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      unoccluded_diffuse_irradiance=unoccluded_diffuse_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      surf_unoccluded_reflected=surf_unoccluded_reflected.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      monthly_metrics=monthly_metrics_ptr,
      annual_metrics=annual_metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    t_pack_s = time.perf_counter() - t_pack_0
    rc = lib.hipatia_rad_run_mpi(ctypes.byref(c_in), ctypes.byref(c_out), int(strategy), 0, 1, ctypes.byref(comm_s))
    if rc != 0:
      raise RuntimeError(f'hipatia_rad_run_mpi (bcast recv) failed with error code {rc}')
    unpack_fn = _build_rad_unpack_fn(
      district, config, urban_surfaces, weather, aperture_area, hour_to_seconds,
      c_out, beam_irradiance, diffuse_irradiance, reflected_irradiance, global_irradiance,
      unoccluded_beam_irradiance, unoccluded_diffuse_irradiance, surf_unoccluded_reflected,
      monthly_metrics, annual_metrics, t_pack_s, float(c_out.proc_time_seconds),
      float(comm_s.value), t_total_0, save_outputs_allowed=(world_rank == 0),
    )
    if defer_unpack:
      return None, unpack_fn
    return unpack_fn()

  flat_view = getattr(district, '_hipatia_flat_view', None) if not use_view_cache else None
  has_flat_cache = (
    flat_view is not None
    and 'cells' in flat_view
    and 'surf_zenith' in flat_view
    and 'cell_surface' in flat_view
    and 'cell_normals' in flat_view
    and 'cell_tau' in flat_view
  )

  if has_flat_cache:
    cells = flat_view['cells']
    cell_surface = np.ascontiguousarray(flat_view['cell_surface'], dtype=np.int32)
    cell_normals = np.ascontiguousarray(flat_view['cell_normals'], dtype=np.float64)
    cell_tau = np.ascontiguousarray(flat_view['cell_tau'], dtype=np.float64)
    surf_zenith = np.ascontiguousarray(flat_view['surf_zenith'], dtype=np.float64)
    transmissivity_patches = np.ascontiguousarray(flat_view['transmissivity_patches'], dtype=np.float32)
    view_factors = np.ascontiguousarray(flat_view['view_factors'], dtype=np.float32)
  else:
    cells = []
    cell_surface_list = []
    for s_idx, surf in enumerate(urban_surfaces):
      surf_cells = surf.cells or []
      cells.extend(surf_cells)
      cell_surface_list.extend([s_idx] * len(surf_cells))
    cell_surface = np.asarray(cell_surface_list, dtype=np.int32)
    cell_normals = np.ascontiguousarray([c.perimeter_polygon.normal for c in cells], dtype=np.float64)
    cell_tau = np.ascontiguousarray([c.short_wave_transmissivity for c in cells], dtype=np.float64)
    surf_zenith = np.ascontiguousarray([s.normal_zenith_angle for s in urban_surfaces], dtype=np.float64)
    if use_view_cache:
      transmissivity_patches = None
      view_factors = None
    else:
      transmissivity_patches = np.ascontiguousarray(
        np.vstack([np.asarray(c.transmissivity_patches, dtype=np.float32) for c in cells]),
        dtype=np.float32,
      )
      view_factors = _extract_canonical_view_factors(district, cells)

  n_cells = len(cells)
  cell_areas = np.ascontiguousarray([c.perimeter_polygon.area for c in cells], dtype=np.float64)
  cell_rho = np.ascontiguousarray([c.short_wave_reflectivity for c in cells], dtype=np.float64)

  terrain_first_cell_idx = -1
  terrain_reflectivity = 0.0
  cell_offset = 0
  for surf in urban_surfaces:
    surf_cells = surf.cells or []
    if getattr(surf, 'type', None) == 'Terrain' and terrain_first_cell_idx < 0:
      if surf_cells:
        terrain_first_cell_idx = cell_offset
        terrain_reflectivity = float(
          np.mean([float(c.short_wave_reflectivity) for c in surf_cells])
        )
      break
    cell_offset += len(surf_cells)

  if use_view_cache:
    patch_data = None
    a_all = None
    if n_patches_override is not None:
      n_patches = int(n_patches_override)
    else:
      n_patches = int(district.patches_data['patch_data'].shape[0])
    patch_data_ptr = ctypes.POINTER(ctypes.c_double)()
    a_all_ptr = ctypes.POINTER(ctypes.c_double)()
    tau_ptr = ctypes.POINTER(ctypes.c_float)()
    vf_ptr = ctypes.POINTER(ctypes.c_float)()
  else:
    patches_dict = district.patches_data
    patch_data = np.ascontiguousarray(patches_dict['patch_data'], dtype=np.float64)
    a_all = np.ascontiguousarray(patches_dict['a_all'], dtype=np.float64)
    n_patches = int(patch_data.shape[0])
    patch_data_ptr = patch_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    a_all_ptr = a_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    tau_ptr = transmissivity_patches.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    vf_ptr = view_factors.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

  solar_az_deg = np.ascontiguousarray(weather['solar_az'], dtype=np.float64)
  solar_elev_deg = np.ascontiguousarray(weather['solar_elev'], dtype=np.float64)
  beam_horiz = np.ascontiguousarray(weather['beam_horiz'], dtype=np.float64)
  diffuse_horiz = np.ascontiguousarray(weather['diffuse_horiz'], dtype=np.float64)

  if n_timesteps != expected_annual_hours and _SKY_MODEL_MAP[config.sky_model] == _SKY_MODEL_MAP['anisotropic-perez']:
    warnings.warn(
      f"Input has {n_timesteps} timesteps (expected {expected_annual_hours} for an annual hourly "
      "simulation). Eccentricity correction ε₀ will be set to 1.0 for all "
      "timesteps, which may reduce accuracy of the sky brightness parameter Δ.",
      UserWarning,
      stacklevel=2,
    )

  if need_outputs:
    beam_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    diffuse_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    reflected_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    global_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    unoccluded_beam_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    unoccluded_diffuse_irradiance = np.empty((n_cells, n_timesteps), dtype=np.float32)
    surf_unoccluded_reflected = np.empty((n_surfaces, n_timesteps), dtype=np.float32)
    annual_metrics = np.empty((n_cells, _N_METRICS), dtype=np.float64)
    if n_months > 0:
      monthly_metrics = np.empty((n_cells, _N_METRICS, n_months), dtype=np.float32)
      monthly_metrics_ptr = monthly_metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
      monthly_metrics = None
      monthly_metrics_ptr = ctypes.POINTER(ctypes.c_float)()
    c_out = _HipatiaRadOutput(
      beam_irradiance=beam_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      diffuse_irradiance=diffuse_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      reflected_irradiance=reflected_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      global_irradiance=global_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      unoccluded_beam_irradiance=unoccluded_beam_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      unoccluded_diffuse_irradiance=unoccluded_diffuse_irradiance.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      surf_unoccluded_reflected=surf_unoccluded_reflected.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      monthly_metrics=monthly_metrics_ptr,
      annual_metrics=annual_metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
  else:
    beam_irradiance = None
    diffuse_irradiance = None
    reflected_irradiance = None
    global_irradiance = None
    unoccluded_beam_irradiance = None
    unoccluded_diffuse_irradiance = None
    surf_unoccluded_reflected = None
    monthly_metrics = None
    annual_metrics = None
    c_out = _HipatiaRadOutput()

  c_in = _HipatiaRadInput(
    n_surfaces=n_surfaces,
    n_cells=n_cells,
    n_patches=n_patches,
    n_timesteps=n_timesteps,
    n_months=n_months,
    hours_per_day=hours_per_day,
    beam_mode=_BEAM_MODE_MAP[config.beam_rad_mode],
    sky_model=_SKY_MODEL_MAP[config.sky_model],
    num_threads=0,
    terrain_first_cell_idx=terrain_first_cell_idx,
    terrain_reflectivity=terrain_reflectivity,
    min_solar_elevation=float(config.min_solar_elevation),
    aperture_area=aperture_area,
    hour_to_seconds=hour_to_seconds,
    hourly_tol_pct=_HOURLY_TOL_PCT,
    month_hour_offsets=month_offsets_ptr,
    surf_zenith=surf_zenith.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_surface=cell_surface.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    cell_normals=cell_normals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_areas=cell_areas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_rho=cell_rho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_tau=cell_tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    patch_data=patch_data_ptr,
    a_all=a_all_ptr,
    transmissivity_patches=tau_ptr,
    view_factors=vf_ptr,
    solar_az_deg=solar_az_deg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    solar_elev_deg=solar_elev_deg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    beam_horiz=beam_horiz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    diffuse_horiz=diffuse_horiz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
  )
  t_pack_s = time.perf_counter() - t_pack_0

  rc = lib.hipatia_rad_run_mpi(
    ctypes.byref(c_in),
    ctypes.byref(c_out),
    int(strategy),
    1 if use_view_cache else 0,
    1 if gather_to_all else 0,
    ctypes.byref(comm_s),
  )
  if rc != 0:
    raise RuntimeError(f'hipatia_rad_run_mpi failed with error code {rc}')

  t_proc_cpp = float(c_out.proc_time_seconds)
  t_comm_mpi = float(comm_s.value)

  if not need_outputs:
    LAST_RAD_TIMINGS.clear()
    LAST_RAD_TIMINGS.update({
      'T_pack_in_s': t_pack_s,
      'T_proc_cpp_s': t_proc_cpp,
      'T_comm_mpi_s': t_comm_mpi,
      'T_unpack_out_s': 0.0,
      'T_total_s': time.perf_counter() - t_total_0,
    })
    return (None, None) if defer_unpack else None

  unpack_fn = _build_rad_unpack_fn(
    district, config, urban_surfaces, weather, aperture_area, hour_to_seconds,
    c_out, beam_irradiance, diffuse_irradiance, reflected_irradiance, global_irradiance,
    unoccluded_beam_irradiance, unoccluded_diffuse_irradiance, surf_unoccluded_reflected,
    monthly_metrics, annual_metrics, t_pack_s, t_proc_cpp, t_comm_mpi, t_total_0,
    save_outputs_allowed=(world_rank == 0),
  )
  if defer_unpack:
    return None, unpack_fn
  return unpack_fn()


def run_radiation_model(district, config: RadiationConfiguration) -> RadiationOutput:
  """Compute short-wave radiation over the geometry-ready District via C++17 + OpenMP."""
  return _run_radiation_native(district, config, num_threads=0)


__all__ = ['run_radiation_model']
