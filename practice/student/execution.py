"""Student-owned hybrid MPI + OpenMP orchestration of the three models.

Branch 1 (``View -> Rad``) distributes cells and active radiosity columns across
MPI ranks with intra-node OpenMP and zero-copy C++ cache handoff between View
and Rad. Branch 2 (``Thermal``) runs with intra-node OpenMP on rank ``P - 1``
overlapped either with Rank 0's View+Rad unpacking (``pipelined``, default) or
with the entire View+Rad subcommunicator from ``t = 0`` (``dag_split``).
"""

from __future__ import annotations

import atexit
import ctypes
import os
from pathlib import Path
import sys
import time
import traceback

from modules.hipatia_view.create_patches import RESOLUTIONS
from practice.infrastructure.contracts import ExecutionResults, PracticeInputs
from practice.student import geometry_model, radiation_model, thermal_model
from practice.student.geometry_model import _get_lib, _run_geometry_mpi, run_geometry_model
from practice.student.radiation_model import _run_radiation_mpi, run_radiation_model
from practice.student.thermal_model import _receive_or_sync_thermal_mpi, _run_thermal_native, run_thermal_model

_STRATEGY_PIPELINED = 0
_STRATEGY_DAG_SPLIT = 1
_ATEXIT_REGISTERED = False
_MPI_ABORTED = False

LAST_MPI_TIMINGS: dict[str, object] = {}


def _atexit_mpi_finalize() -> None:
  if _MPI_ABORTED:
    return
  try:
    lib = geometry_model._LIB
    if lib is not None:
      lib.hipatia_mpi_finalize_if_needed()
  except Exception:
    pass


def _ensure_atexit_registered() -> None:
  global _ATEXIT_REGISTERED
  if not _ATEXIT_REGISTERED:
    atexit.register(_atexit_mpi_finalize)
    _ATEXIT_REGISTERED = True


def _is_cli_single_run() -> bool:
  main_mod = sys.modules.get('__main__')
  spec = getattr(main_mod, '__spec__', None) if main_mod is not None else None
  if spec is not None and getattr(spec, 'name', None) == 'practice.run_practice':
    return True
  return bool(sys.argv) and Path(sys.argv[0]).name == 'run_practice.py'


def _parse_mpi_strategy() -> tuple[int, str]:
  raw = os.environ.get('HIPATIA_MPI_STRATEGY', 'pipelined').strip().lower()
  if raw == 'dag_split':
    return _STRATEGY_DAG_SPLIT, 'dag_split'
  return _STRATEGY_PIPELINED, 'pipelined'


def run_geometry_radiation_branch(data):
  """Run the dependent geometry -> radiation branch."""
  geometry = run_geometry_model(data.district, data.geometry)
  radiation = run_radiation_model(geometry.district, data.radiation)
  return geometry, radiation


def execute_models(inputs: PracticeInputs) -> ExecutionResults:
  """Student-editable entry point for executing all models."""
  _ensure_atexit_registered()
  lib = _get_lib()

  w_rank_c = ctypes.c_int(0)
  w_size_c = ctypes.c_int(1)
  l_rank_c = ctypes.c_int(0)
  l_size_c = ctypes.c_int(1)
  rc = lib.hipatia_mpi_init_if_needed(
    ctypes.byref(w_rank_c),
    ctypes.byref(w_size_c),
    ctypes.byref(l_rank_c),
    ctypes.byref(l_size_c),
  )
  if rc != 0:
    raise RuntimeError(f'hipatia_mpi_init_if_needed failed with error code {rc}')

  world_rank = int(w_rank_c.value)
  world_size = int(w_size_c.value)
  local_rank = int(l_rank_c.value)
  local_size = int(l_size_c.value)

  # Single-process path: preserve B1/B2 OpenMP execution with zero MPI overhead.
  if world_size <= 1:
    t0 = time.perf_counter()
    geometry, radiation = run_geometry_radiation_branch(inputs.geometry_radiation)
    thermal = run_thermal_model(inputs.thermal)
    t_exec = time.perf_counter() - t0
    LAST_MPI_TIMINGS.clear()
    LAST_MPI_TIMINGS.update({
      'world_size': 1,
      'local_size': 1,
      'world_rank': 0,
      'local_rank': 0,
      'strategy': 'single_process_omp',
      'T_execute_models_s': t_exec,
      'view': dict(geometry_model.LAST_VIEW_TIMINGS),
      'rad': dict(radiation_model.LAST_RAD_TIMINGS),
      'thermal': dict(thermal_model.LAST_THERMAL_TIMINGS),
    })
    return ExecutionResults(geometry=geometry, radiation=radiation, thermal=thermal)

  # Hybrid MPI + OpenMP execution (world_size >= 2)
  global _MPI_ABORTED
  try:
    strategy_id, strategy_name = _parse_mpi_strategy()
    cli_single_run = _is_cli_single_run()
    benchmark_root_only = os.environ.get('HIPATIA_MPI_BENCHMARK', '0') == '1'
    keep_workers = os.environ.get('HIPATIA_MPI_KEEP_WORKERS', '0') == '1'
    gather_to_all = (not cli_single_run) and (not benchmark_root_only)

    max_thr_c = ctypes.c_int(1)
    phys_c = ctypes.c_int(1)
    lib.hipatia_mpi_thread_budget(ctypes.byref(max_thr_c), ctypes.byref(phys_c))
    omp_threads_per_rank = int(max_thr_c.value)
    phys_cores_per_rank = int(phys_c.value)

    gr_data = inputs.geometry_radiation
    res_spec = RESOLUTIONS[gr_data.geometry.resolution]
    n_patches_hint = int(lib.hipatia_view_patch_count(int(res_spec['n_bands']), int(res_spec['band_growth'])))

    thermal_owner = world_size - 1
    is_root_receiver = (world_rank == 0)
    is_thermal_owner = (world_rank == thermal_owner)

    lib.hipatia_mpi_barrier()
    if strategy_id == _STRATEGY_DAG_SPLIT:
      rc_prep = lib.hipatia_mpi_prepare_strategy(strategy_id)
      if rc_prep != 0:
        raise RuntimeError(f'hipatia_mpi_prepare_strategy failed with error code {rc_prep}')
    t_exec_0 = time.perf_counter()

    geometry = None
    radiation = None
    thermal = None

    if strategy_id == _STRATEGY_PIPELINED:
      # All P ranks cooperate in View -> Rad; pass defer_unpack=True on ALL ranks
      # so every rank receives a (result, unpack_fn) tuple (non-receivers get (None, None)),
      # while receiver ranks defer Python unpacking to overlap with Rank P-1 running Thermal.
      geometry, view_unpack_fn = _run_geometry_mpi(
        gr_data.district,
        gr_data.geometry,
        strategy=strategy_id,
        is_root_receiver=is_root_receiver,
        gather_to_all=gather_to_all,
        is_active_in_vr=True,
        world_rank=world_rank,
        defer_unpack=True,
      )
      radiation, rad_unpack_fn = _run_radiation_mpi(
        gr_data.district,
        gr_data.radiation,
        strategy=strategy_id,
        use_view_cache=True,
        is_root_receiver=is_root_receiver,
        gather_to_all=gather_to_all,
        is_active_in_vr=True,
        world_rank=world_rank,
        n_patches_override=n_patches_hint,
        defer_unpack=True,
      )

      if is_thermal_owner:
        t_out = _run_thermal_native(
          inputs.thermal,
          num_threads=0,
          collect_stage_timings=False,
          spatial_threshold=0,
        )
        thermal = _receive_or_sync_thermal_mpi(
          inputs.thermal,
          owner_rank=thermal_owner,
          world_rank=world_rank,
          gather_to_all=gather_to_all,
          thermal_out=t_out,
        )
        if view_unpack_fn is not None:
          geometry = view_unpack_fn()
        if rad_unpack_fn is not None:
          radiation = rad_unpack_fn()
      else:
        if view_unpack_fn is not None:
          geometry = view_unpack_fn()
        if rad_unpack_fn is not None:
          radiation = rad_unpack_fn()
        thermal = _receive_or_sync_thermal_mpi(
          inputs.thermal,
          owner_rank=thermal_owner,
          world_rank=world_rank,
          gather_to_all=gather_to_all,
        )
    else:
      # DAG_SPLIT: Ranks [0..P-2] run View -> Rad on cached subcommunicator while
      # Rank P-1 starts Thermal immediately at t = 0.
      if is_thermal_owner:
        t_out = _run_thermal_native(
          inputs.thermal,
          num_threads=0,
          collect_stage_timings=False,
          spatial_threshold=0,
        )
        if gather_to_all:
          geometry = _run_geometry_mpi(
            gr_data.district,
            gr_data.geometry,
            strategy=strategy_id,
            is_root_receiver=False,
            gather_to_all=True,
            is_active_in_vr=False,
            world_rank=world_rank,
          )
          radiation = _run_radiation_mpi(
            gr_data.district,
            gr_data.radiation,
            strategy=strategy_id,
            use_view_cache=False,
            is_root_receiver=False,
            gather_to_all=True,
            is_active_in_vr=False,
            world_rank=world_rank,
            n_patches_override=n_patches_hint,
          )
        else:
          _run_geometry_mpi(
            gr_data.district,
            gr_data.geometry,
            strategy=strategy_id,
            is_root_receiver=False,
            gather_to_all=False,
            is_active_in_vr=False,
            world_rank=world_rank,
          )
          _run_radiation_mpi(
            gr_data.district,
            gr_data.radiation,
            strategy=strategy_id,
            use_view_cache=False,
            is_root_receiver=False,
            gather_to_all=False,
            is_active_in_vr=False,
            world_rank=world_rank,
            n_patches_override=n_patches_hint,
          )
        thermal = _receive_or_sync_thermal_mpi(
          inputs.thermal,
          owner_rank=thermal_owner,
          world_rank=world_rank,
          gather_to_all=gather_to_all,
          thermal_out=t_out,
        )
      else:
        geometry = _run_geometry_mpi(
          gr_data.district,
          gr_data.geometry,
          strategy=strategy_id,
          is_root_receiver=is_root_receiver,
          gather_to_all=gather_to_all,
          is_active_in_vr=True,
          world_rank=world_rank,
        )
        radiation = _run_radiation_mpi(
          gr_data.district,
          gr_data.radiation,
          strategy=strategy_id,
          use_view_cache=True,
          is_root_receiver=is_root_receiver,
          gather_to_all=gather_to_all,
          is_active_in_vr=True,
          world_rank=world_rank,
          n_patches_override=n_patches_hint,
        )
        thermal = _receive_or_sync_thermal_mpi(
          inputs.thermal,
          owner_rank=thermal_owner,
          world_rank=world_rank,
          gather_to_all=gather_to_all,
        )

    lib.hipatia_mpi_barrier()
    t_exec_total = time.perf_counter() - t_exec_0

    LAST_MPI_TIMINGS.clear()
    LAST_MPI_TIMINGS.update({
      'world_size': world_size,
      'local_size': local_size,
      'world_rank': world_rank,
      'local_rank': local_rank,
      'omp_threads_per_rank': omp_threads_per_rank,
      'phys_cores_per_rank': phys_cores_per_rank,
      'strategy': strategy_name,
      'gather_to_all': gather_to_all,
      'T_execute_models_s': t_exec_total,
      'view': dict(geometry_model.LAST_VIEW_TIMINGS),
      'rad': dict(radiation_model.LAST_RAD_TIMINGS),
      'thermal': dict(thermal_model.LAST_THERMAL_TIMINGS),
    })

    if cli_single_run and not keep_workers:
      lib.hipatia_mpi_finalize_if_needed()
      if world_rank > 0:
        raise SystemExit(0)

    return ExecutionResults(
      geometry=geometry,
      radiation=radiation,
      thermal=thermal,
    )
  except BaseException as exc:
    if isinstance(exc, SystemExit) and exc.code in (0, None):
      raise
    _MPI_ABORTED = True
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    try:
      lib.hipatia_mpi_abort(1)
    except Exception:
      pass
    raise


__all__ = ['LAST_MPI_TIMINGS', 'execute_models', 'run_geometry_radiation_branch']
