"""Editable boundary between the practice harness and the thermal model (C++17 FP64 via ctypes)."""

from __future__ import annotations

import ctypes
import os
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

import helpers.constants as cte
from practice.infrastructure.contracts import ThermalInput, ThermalOutput
from practice.student.geometry_model import _get_lib as _get_base_lib

_DEFAULT_MAX_ITERATIONS = 100
_DEFAULT_REL_TOL_PCT = 0.05

LAST_THERMAL_TIMINGS: dict[str, float] = {}
_THERMAL_LIB: ctypes.CDLL | None = None


class _HipatiaThermalInput(ctypes.Structure):
  _fields_ = [
    ('n_cells', ctypes.c_size_t),
    ('n_steps', ctypes.c_size_t),
    ('n_coeff_rows', ctypes.c_size_t),
    ('n_coeff', ctypes.c_size_t),
    ('n_roots', ctypes.c_size_t),
    ('max_iterations', ctypes.c_size_t),
    ('num_threads', ctypes.c_int),
    ('collect_stage_timings', ctypes.c_int),
    ('spatial_threshold', ctypes.c_size_t),
    ('hc_indoor', ctypes.c_double),
    ('hc_outdoor', ctypes.c_double),
    ('sigma', ctypes.c_double),
    ('rel_tol_pct', ctypes.c_double),
    ('coeff_a_ctf_flip', ctypes.POINTER(ctypes.c_double)),
    ('coeff_b_ctf_flip', ctypes.POINTER(ctypes.c_double)),
    ('coeff_c_ctf_flip', ctypes.POINTER(ctypes.c_double)),
    ('coeff_d_ctf_flip', ctypes.POINTER(ctypes.c_double)),
    ('coeff_a0', ctypes.POINTER(ctypes.c_double)),
    ('coeff_b0', ctypes.POINTER(ctypes.c_double)),
    ('coeff_c0', ctypes.POINTER(ctypes.c_double)),
    ('emissivity', ctypes.POINTER(ctypes.c_double)),
    ('view_factor_matrix', ctypes.POINTER(ctypes.c_double)),
    ('indoor_air_temperature', ctypes.POINTER(ctypes.c_double)),
    ('outdoor_air_temperature', ctypes.POINTER(ctypes.c_double)),
    ('solar_global_irradiance', ctypes.POINTER(ctypes.c_double)),
    ('sky_irradiance_eps', ctypes.POINTER(ctypes.c_double)),
    ('ground_irradiance_eps', ctypes.POINTER(ctypes.c_double)),
  ]


class _HipatiaThermalOutput(ctypes.Structure):
  _fields_ = [
    ('surface_temperature_indoor', ctypes.POINTER(ctypes.c_double)),
    ('surface_temperature_outdoor', ctypes.POINTER(ctypes.c_double)),
    ('surface_heat_flux_indoor', ctypes.POINTER(ctypes.c_double)),
    ('surface_heat_flux_outdoor', ctypes.POINTER(ctypes.c_double)),
    ('surface_radiant_heat_flux', ctypes.POINTER(ctypes.c_double)),
    ('surface_long_radiant_heat_flux', ctypes.POINTER(ctypes.c_double)),
    ('surface_radiosity', ctypes.POINTER(ctypes.c_double)),
    ('number_iterations', ctypes.POINTER(ctypes.c_int32)),
    ('convergence_indoor', ctypes.POINTER(ctypes.c_uint8)),
    ('convergence_outdoor', ctypes.POINTER(ctypes.c_uint8)),
    ('proc_time_seconds', ctypes.c_double),
    ('precompute_time_seconds', ctypes.c_double),
    ('convolution_time_seconds', ctypes.c_double),
    ('longwave_time_seconds', ctypes.c_double),
    ('surface_balance_time_seconds', ctypes.c_double),
    ('convergence_time_seconds', ctypes.c_double),
  ]


def _get_thermal_lib() -> ctypes.CDLL:
  global _THERMAL_LIB
  if _THERMAL_LIB is not None:
    return _THERMAL_LIB

  lib = _get_base_lib()
  lib.hipatia_thermal_run.argtypes = [
    ctypes.POINTER(_HipatiaThermalInput),
    ctypes.POINTER(_HipatiaThermalOutput),
  ]
  lib.hipatia_thermal_run.restype = ctypes.c_int
  lib.hipatia_thermal_sync_mpi.argtypes = [
    ctypes.POINTER(_HipatiaThermalOutput),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
  ]
  lib.hipatia_thermal_sync_mpi.restype = ctypes.c_int
  _THERMAL_LIB = lib
  return lib


def _preload_thermal_lib() -> None:
  try:
    _get_thermal_lib()
  except Exception:
    # Defer build/load errors until run_thermal_model is explicitly invoked.
    pass


_preload_thermal_lib()


def _as_f64_c(arr) -> np.ndarray:
  return np.ascontiguousarray(arr, dtype=np.float64)


def _run_thermal_native(
    data: ThermalInput,
    *,
    num_threads: int = 0,
    collect_stage_timings: bool = False,
    spatial_threshold: int = 0,
) -> ThermalOutput:
  lib = _get_thermal_lib()
  arrays = data.arrays

  t_total_0 = time.perf_counter()

  # ── Pack inputs & allocate zero-copy output buffers (T_pack_in_s) ───────
  t_pack_0 = time.perf_counter()

  emissivity = _as_f64_c(arrays['emissivity'])
  indoor_air_temperature = _as_f64_c(arrays['indoor_air_temperature'])
  outdoor_air_temperature = _as_f64_c(arrays['outdoor_air_temperature'])

  n_cells = int(emissivity.shape[0])
  n_steps = int(outdoor_air_temperature.shape[0])

  coeff_a_flip = _as_f64_c(arrays['coefficient_a_ctf_flip'])
  coeff_b_flip = _as_f64_c(arrays['coefficient_b_ctf_flip'])
  coeff_c_flip = _as_f64_c(arrays['coefficient_c_ctf_flip'])
  coeff_d_flip = _as_f64_c(arrays['coefficient_d_ctf_flip'])
  n_coeff_rows = int(coeff_a_flip.shape[0])

  coeff_a0 = _as_f64_c(arrays['coefficient_a0'])
  coeff_b0 = _as_f64_c(arrays['coefficient_b0'])
  coeff_c0 = _as_f64_c(arrays['coefficient_c0'])
  view_factor_matrix = _as_f64_c(arrays['view_factor_matrix'])

  solar_global_irradiance = _as_f64_c(arrays['solar_global_irradiance'])
  sky_irradiance_eps = _as_f64_c(arrays['sky_irradiance_eps'])
  ground_irradiance_eps = _as_f64_c(arrays['ground_irradiance_eps'])

  n_coeff = int(np.asarray(arrays['number_coefficients_ctf']).item())
  n_roots = int(np.asarray(arrays['number_roots_maximum']).item())
  hc_indoor = float(np.asarray(arrays['indoor_convective_coefficient']).item())
  hc_outdoor = float(np.asarray(arrays['outdoor_convective_coefficient']).item())

  # Pre-allocate contiguous row-major NumPy output buffers for direct zero-copy C++ writes.
  shape_tn = (n_steps, n_cells)
  temperature_indoor = np.empty(shape_tn, dtype=np.float64)
  temperature_outdoor = np.empty(shape_tn, dtype=np.float64)
  heat_flux_indoor = np.empty(shape_tn, dtype=np.float64)
  heat_flux_outdoor = np.empty(shape_tn, dtype=np.float64)
  radiant_heat_flux = np.empty(shape_tn, dtype=np.float64)
  long_radiant_heat_flux = np.empty(shape_tn, dtype=np.float64)
  radiosity = np.empty(shape_tn, dtype=np.float64)
  number_iterations = np.empty((n_steps,), dtype=np.int32)
  convergence_indoor = np.empty((n_steps,), dtype=bool)
  convergence_outdoor = np.empty((n_steps,), dtype=bool)

  c_double_p = ctypes.POINTER(ctypes.c_double)
  c_int32_p = ctypes.POINTER(ctypes.c_int32)
  c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

  c_in = _HipatiaThermalInput(
    n_cells=n_cells,
    n_steps=n_steps,
    n_coeff_rows=n_coeff_rows,
    n_coeff=n_coeff,
    n_roots=n_roots,
    max_iterations=_DEFAULT_MAX_ITERATIONS,
    num_threads=int(num_threads),
    collect_stage_timings=1 if collect_stage_timings else 0,
    spatial_threshold=max(0, int(spatial_threshold)),
    hc_indoor=hc_indoor,
    hc_outdoor=hc_outdoor,
    sigma=float(cte.SIGMA),
    rel_tol_pct=_DEFAULT_REL_TOL_PCT,
    coeff_a_ctf_flip=coeff_a_flip.ctypes.data_as(c_double_p),
    coeff_b_ctf_flip=coeff_b_flip.ctypes.data_as(c_double_p),
    coeff_c_ctf_flip=coeff_c_flip.ctypes.data_as(c_double_p),
    coeff_d_ctf_flip=coeff_d_flip.ctypes.data_as(c_double_p),
    coeff_a0=coeff_a0.ctypes.data_as(c_double_p),
    coeff_b0=coeff_b0.ctypes.data_as(c_double_p),
    coeff_c0=coeff_c0.ctypes.data_as(c_double_p),
    emissivity=emissivity.ctypes.data_as(c_double_p),
    view_factor_matrix=view_factor_matrix.ctypes.data_as(c_double_p),
    indoor_air_temperature=indoor_air_temperature.ctypes.data_as(c_double_p),
    outdoor_air_temperature=outdoor_air_temperature.ctypes.data_as(c_double_p),
    solar_global_irradiance=solar_global_irradiance.ctypes.data_as(c_double_p),
    sky_irradiance_eps=sky_irradiance_eps.ctypes.data_as(c_double_p),
    ground_irradiance_eps=ground_irradiance_eps.ctypes.data_as(c_double_p),
  )

  c_out = _HipatiaThermalOutput(
    surface_temperature_indoor=temperature_indoor.ctypes.data_as(c_double_p),
    surface_temperature_outdoor=temperature_outdoor.ctypes.data_as(c_double_p),
    surface_heat_flux_indoor=heat_flux_indoor.ctypes.data_as(c_double_p),
    surface_heat_flux_outdoor=heat_flux_outdoor.ctypes.data_as(c_double_p),
    surface_radiant_heat_flux=radiant_heat_flux.ctypes.data_as(c_double_p),
    surface_long_radiant_heat_flux=long_radiant_heat_flux.ctypes.data_as(c_double_p),
    surface_radiosity=radiosity.ctypes.data_as(c_double_p),
    number_iterations=number_iterations.ctypes.data_as(c_int32_p),
    convergence_indoor=convergence_indoor.ctypes.data_as(c_uint8_p),
    convergence_outdoor=convergence_outdoor.ctypes.data_as(c_uint8_p),
  )

  t_pack_1 = time.perf_counter()

  # ── Native C++17 execution (T_PROC) ─────────────────────────────────────
  rc = lib.hipatia_thermal_run(ctypes.byref(c_in), ctypes.byref(c_out))
  if rc != 0:
    raise RuntimeError(f'hipatia_thermal_run failed with error code {rc}')
  t_proc_cpp = float(c_out.proc_time_seconds)

  # ── Build output contract dictionary (T_unpack_out_s) ───────────────────
  t_unpack_0 = time.perf_counter()
  outputs = {
    'surface_temperature_indoor': temperature_indoor,
    'surface_temperature_outdoor': temperature_outdoor,
    'surface_heat_flux_indoor': heat_flux_indoor,
    'surface_heat_flux_outdoor': heat_flux_outdoor,
    'surface_radiant_heat_flux': radiant_heat_flux,
    'surface_long_radiant_heat_flux': long_radiant_heat_flux,
    'surface_radiosity': radiosity,
    'number_iterations': number_iterations,
    'convergence_indoor': convergence_indoor,
    'convergence_outdoor': convergence_outdoor,
  }
  t_unpack_1 = time.perf_counter()

  LAST_THERMAL_TIMINGS.clear()
  LAST_THERMAL_TIMINGS.update({
    'T_pack_in_s': t_pack_1 - t_pack_0,
    'T_proc_cpp_s': t_proc_cpp,
    'T_unpack_out_s': t_unpack_1 - t_unpack_0,
    'T_total_s': time.perf_counter() - t_total_0,
    'T_precompute_cpp_s': float(c_out.precompute_time_seconds),
    'T_convolution_cpp_s': float(c_out.convolution_time_seconds),
    'T_longwave_cpp_s': float(c_out.longwave_time_seconds),
    'T_surface_balance_cpp_s': float(c_out.surface_balance_time_seconds),
    'T_convergence_cpp_s': float(c_out.convergence_time_seconds),
  })

  return ThermalOutput(arrays=outputs)


def _receive_or_sync_thermal_mpi(
    data: ThermalInput,
    *,
    owner_rank: int,
    world_rank: int,
    gather_to_all: bool,
    thermal_out: ThermalOutput | None = None,
) -> ThermalOutput | None:
  """Execute (on owner_rank) or receive/broadcast ThermalOutput over MPI."""
  lib = _get_thermal_lib()
  c_double_p = ctypes.POINTER(ctypes.c_double)
  c_int32_p = ctypes.POINTER(ctypes.c_int32)
  c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
  comm_s = ctypes.c_double(0.0)

  if world_rank == owner_rank:
    if thermal_out is None:
      thermal_out = _run_thermal_native(
        data,
        num_threads=0,
        collect_stage_timings=False,
        spatial_threshold=0,
      )
    outs = thermal_out.arrays
    n_steps, n_cells = outs['surface_temperature_indoor'].shape
    c_out = _HipatiaThermalOutput(
      surface_temperature_indoor=outs['surface_temperature_indoor'].ctypes.data_as(c_double_p),
      surface_temperature_outdoor=outs['surface_temperature_outdoor'].ctypes.data_as(c_double_p),
      surface_heat_flux_indoor=outs['surface_heat_flux_indoor'].ctypes.data_as(c_double_p),
      surface_heat_flux_outdoor=outs['surface_heat_flux_outdoor'].ctypes.data_as(c_double_p),
      surface_radiant_heat_flux=outs['surface_radiant_heat_flux'].ctypes.data_as(c_double_p),
      surface_long_radiant_heat_flux=outs['surface_long_radiant_heat_flux'].ctypes.data_as(c_double_p),
      surface_radiosity=outs['surface_radiosity'].ctypes.data_as(c_double_p),
      number_iterations=outs['number_iterations'].ctypes.data_as(c_int32_p),
      convergence_indoor=outs['convergence_indoor'].ctypes.data_as(c_uint8_p),
      convergence_outdoor=outs['convergence_outdoor'].ctypes.data_as(c_uint8_p),
      proc_time_seconds=float(LAST_THERMAL_TIMINGS.get('T_proc_cpp_s', 0.0)),
      precompute_time_seconds=float(LAST_THERMAL_TIMINGS.get('T_precompute_cpp_s', 0.0)),
      convolution_time_seconds=float(LAST_THERMAL_TIMINGS.get('T_convolution_cpp_s', 0.0)),
      longwave_time_seconds=float(LAST_THERMAL_TIMINGS.get('T_longwave_cpp_s', 0.0)),
      surface_balance_time_seconds=float(LAST_THERMAL_TIMINGS.get('T_surface_balance_cpp_s', 0.0)),
      convergence_time_seconds=float(LAST_THERMAL_TIMINGS.get('T_convergence_cpp_s', 0.0)),
    )
    rc = lib.hipatia_thermal_sync_mpi(
      ctypes.byref(c_out),
      int(n_steps),
      int(n_cells),
      int(owner_rank),
      1 if gather_to_all else 0,
      ctypes.byref(comm_s),
    )
    if rc != 0:
      raise RuntimeError(f'hipatia_thermal_sync_mpi (send) failed with error code {rc}')
    LAST_THERMAL_TIMINGS['T_comm_mpi_s'] = float(comm_s.value)
    return thermal_out

  if (world_rank != 0) and (not gather_to_all):
    return None

  t0 = time.perf_counter()
  arrays = data.arrays
  n_cells = int(np.asarray(arrays['emissivity']).shape[0])
  n_steps = int(np.asarray(arrays['outdoor_air_temperature']).shape[0])
  shape_tn = (n_steps, n_cells)

  temperature_indoor = np.empty(shape_tn, dtype=np.float64)
  temperature_outdoor = np.empty(shape_tn, dtype=np.float64)
  heat_flux_indoor = np.empty(shape_tn, dtype=np.float64)
  heat_flux_outdoor = np.empty(shape_tn, dtype=np.float64)
  radiant_heat_flux = np.empty(shape_tn, dtype=np.float64)
  long_radiant_heat_flux = np.empty(shape_tn, dtype=np.float64)
  radiosity = np.empty(shape_tn, dtype=np.float64)
  number_iterations = np.empty((n_steps,), dtype=np.int32)
  convergence_indoor = np.empty((n_steps,), dtype=bool)
  convergence_outdoor = np.empty((n_steps,), dtype=bool)

  c_out = _HipatiaThermalOutput(
    surface_temperature_indoor=temperature_indoor.ctypes.data_as(c_double_p),
    surface_temperature_outdoor=temperature_outdoor.ctypes.data_as(c_double_p),
    surface_heat_flux_indoor=heat_flux_indoor.ctypes.data_as(c_double_p),
    surface_heat_flux_outdoor=heat_flux_outdoor.ctypes.data_as(c_double_p),
    surface_radiant_heat_flux=radiant_heat_flux.ctypes.data_as(c_double_p),
    surface_long_radiant_heat_flux=long_radiant_heat_flux.ctypes.data_as(c_double_p),
    surface_radiosity=radiosity.ctypes.data_as(c_double_p),
    number_iterations=number_iterations.ctypes.data_as(c_int32_p),
    convergence_indoor=convergence_indoor.ctypes.data_as(c_uint8_p),
    convergence_outdoor=convergence_outdoor.ctypes.data_as(c_uint8_p),
  )
  rc = lib.hipatia_thermal_sync_mpi(
    ctypes.byref(c_out),
    n_steps,
    n_cells,
    int(owner_rank),
    1 if gather_to_all else 0,
    ctypes.byref(comm_s),
  )
  if rc != 0:
    raise RuntimeError(f'hipatia_thermal_sync_mpi (recv) failed with error code {rc}')

  outputs = {
    'surface_temperature_indoor': temperature_indoor,
    'surface_temperature_outdoor': temperature_outdoor,
    'surface_heat_flux_indoor': heat_flux_indoor,
    'surface_heat_flux_outdoor': heat_flux_outdoor,
    'surface_radiant_heat_flux': radiant_heat_flux,
    'surface_long_radiant_heat_flux': long_radiant_heat_flux,
    'surface_radiosity': radiosity,
    'number_iterations': number_iterations,
    'convergence_indoor': convergence_indoor,
    'convergence_outdoor': convergence_outdoor,
  }
  LAST_THERMAL_TIMINGS.clear()
  LAST_THERMAL_TIMINGS.update({
    'T_pack_in_s': 0.0,
    'T_proc_cpp_s': float(c_out.proc_time_seconds),
    'T_comm_mpi_s': float(comm_s.value),
    'T_unpack_out_s': 0.0,
    'T_total_s': time.perf_counter() - t0,
    'T_precompute_cpp_s': float(c_out.precompute_time_seconds),
    'T_convolution_cpp_s': float(c_out.convolution_time_seconds),
    'T_longwave_cpp_s': float(c_out.longwave_time_seconds),
    'T_surface_balance_cpp_s': float(c_out.surface_balance_time_seconds),
    'T_convergence_cpp_s': float(c_out.convergence_time_seconds),
  })
  return ThermalOutput(arrays=outputs)


def run_thermal_model(data: ThermalInput) -> ThermalOutput:
  """Run the thermal implementation while preserving the practice contract."""
  return _run_thermal_native(
    data,
    num_threads=0,
    collect_stage_timings=False,
    spatial_threshold=0,
  )


__all__ = ['LAST_THERMAL_TIMINGS', 'run_thermal_model']
