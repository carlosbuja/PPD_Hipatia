"""Block 2 OpenMP statistical benchmarking, scheduling/crossover calibration, and plots.

Complies with `benchmark-methodology` (Tema 4):
- 1 discarded warm-up + N >= 5 independent repetitions per configuration.
- Strict separation of T_pack (Python <-> C++) vs T_PROC (net C++ compute).
- Strict separation of sequential language gain G_lang = T_Python / T_C++(1)
  vs parallel speedup S_N = T_C++(1) / T_C++(N), efficiency E_N = S_N / N,
  and Amdahl parallel fraction P = (1 - 1/S_N) / (1 - 1/N).
- Automatic topology adaptation (12T PC-Casa Ryzen 5 3600 / 16T PC-Lab i5-14400F 6P+4E)
  and RAM guard (< 14 GiB skips View+Rad xlarge to prevent OOM).
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from modules.hipatia_rad.hipatia_rad import run_hipatia_rad
from modules.hipatia_thermal.hipatia_thermal import run_hipatia_thermal
from modules.hipatia_view.create_patches import create_patches
from modules.hipatia_view.hipatia_view import run_hipatia_view
from modules.hipatia_view.obstacles_precalculation import obstacles_precalculation
from modules.hipatia_view.prepare_cells import prepare_cells
from practice.infrastructure.contracts import ThermalInput
from practice.infrastructure.data_io import load_coupling_inputs
from practice.infrastructure.input_loader import (
  DEFAULT_THERMAL_ROOT,
  PROBLEM_SIZES,
  _scale_thermal_inputs,
  load_practice_inputs,
)
from practice.student import geometry_model, radiation_model, thermal_model

RESULTS_DIR = PROJECT_ROOT / 'benchmarks' / 'results'
PLOTS_DIR = RESULTS_DIR / 'plots'

VIEW_SCHED_CSV = RESULTS_DIR / 'b2_view_schedule_raw.csv'
THERMAL_CROSS_CSV = RESULTS_DIR / 'b2_thermal_crossover_raw.csv'
STRONG_GUSTAFSON_CSV = RESULTS_DIR / 'b2_strong_gustafson_raw.csv'
OUTPUT_JSON = RESULTS_DIR / 'b2_openmp_cpu_results.json'

VIEW_PY_PROFILE = RESULTS_DIR / 'b1_view_profile_python.json'
THERMAL_PY_PROFILE = RESULTS_DIR / 'b1_thermal_profile_python.json'
RAD_PY_PROFILE = RESULTS_DIR / 'b1_rad_profile_python.json'

# (label, HipatiaOmpSchedule enum, chunk_size)
VIEW_SCHEDULES = (
  ('static', 1, 0),
  ('static,1', 1, 1),
  ('static,16', 1, 16),
  ('dynamic,1', 2, 1),
  ('dynamic,4', 2, 4),
  ('dynamic,8', 2, 8),
  ('dynamic,16', 2, 16),
  ('dynamic,32', 2, 32),
  ('dynamic,64', 2, 64),
  ('guided,1', 3, 1),
  ('guided,8', 3, 8),
)


def _detect_cpu_model() -> str:
  cpuinfo = Path('/proc/cpuinfo')
  if cpuinfo.exists():
    for line in cpuinfo.read_text(encoding='utf-8', errors='ignore').splitlines():
      if line.startswith('model name'):
        return line.split(':', 1)[1].strip()
  return platform.processor() or platform.machine()


def _detect_total_ram_gib() -> float:
  meminfo = Path('/proc/meminfo')
  if meminfo.exists():
    for line in meminfo.read_text(encoding='utf-8', errors='ignore').splitlines():
      if line.startswith('MemTotal:'):
        kb = int(line.split()[1])
        return kb / (1024.0 * 1024.0)
  return 8.0


def _detect_thread_sweep() -> list[int]:
  max_t = os.cpu_count() or 4
  candidates = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32]
  sweep = [t for t in candidates if t <= max_t]
  if max_t not in sweep:
    sweep.append(max_t)
  return sweep


def _detect_topology() -> tuple[int, int, str]:
  lib = geometry_model._get_lib()
  lib.hipatia_omp_max_threads.argtypes = []
  lib.hipatia_omp_max_threads.restype = ctypes.c_int
  lib.hipatia_detect_physical_cores.argtypes = []
  lib.hipatia_detect_physical_cores.restype = ctypes.c_int
  max_t = int(lib.hipatia_omp_max_threads())
  phys_cores = int(lib.hipatia_detect_physical_cores())
  if phys_cores == 10 and max_t == 16:
    desc = '6 P-cores con HT (12 hilos) + 4 E-cores sin HT (4 hilos) = 10 núcleos físicos / 16 hilos lógicos'
  elif phys_cores == 14 and max_t == 20:
    desc = '6 P-cores con HT (12 hilos) + 8 E-cores sin HT (8 hilos) = 14 núcleos físicos / 20 hilos lógicos'
  else:
    desc = f'{phys_cores} núcleos físicos / {max_t} hilos lógicos'
  return phys_cores, max_t, desc


def _collect_cells(district) -> list:
  cells = []
  for surf in district.urban_surfaces:
    cells.extend(surf.cells or [])
  return cells


def _clear_view_outputs(district, cells: list) -> None:
  district.patches_data = None
  district.urban_surfaces_view_factors = None
  if hasattr(district, '_hipatia_flat_view'):
    delattr(district, '_hipatia_flat_view')
  for c in cells:
    c.viewed_surfaces = None
    c.transmissivity_patches = None
    c.weights_sky_patches = None


def _clear_rad_outputs(cells: list) -> None:
  for c in cells:
    c.beam_irradiance.clear()
    c.diffuse_irradiance.clear()
    c.reflected_irradiance.clear()
    c.global_irradiance.clear()
    c.unoccluded_beam_irradiance = None
    c.unoccluded_diffuse_irradiance = None
    c.unoccluded_reflected_irradiance = None
    c.radiation_metrics = {}


def _stats(vals: list[float]) -> dict[str, float]:
  s = sorted(vals)
  q1 = float(np.percentile(s, 25))
  q3 = float(np.percentile(s, 75))
  return {
    'median_s': round(float(statistics.median(s)), 6),
    'mean_s': round(float(statistics.mean(s)), 6),
    'q1_s': round(q1, 6),
    'q3_s': round(q3, 6),
    'iqr_s': round(q3 - q1, 6),
    'min_s': round(float(s[0]), 6),
    'max_s': round(float(s[-1]), 6),
  }


def _parallel_metrics(t1: float, tn: float, n_threads: int) -> dict[str, float | None]:
  sn = (t1 / tn) if tn > 0.0 else 0.0
  en = (sn / n_threads) if n_threads > 0 else 0.0
  if n_threads > 1 and sn > 0.0:
    p_amdahl = (1.0 - 1.0 / sn) / (1.0 - 1.0 / float(n_threads))
  else:
    p_amdahl = None
  return {
    'S_N': round(sn, 4),
    'E_N': round(en, 4),
    'P_amdahl': round(p_amdahl, 4) if p_amdahl is not None else None,
  }


def _measure_view_imbalance(problem_sizes: tuple[str, ...] = ('base', 'medium')) -> dict:
  """Measure real cell-level ray-tracing candidate count imbalance in Hipatia View."""
  out = {}
  for sz in problem_sizes:
    inputs = load_practice_inputs(sky_model='isotropic', problem_size=sz)
    district = inputs.geometry_radiation.district
    cfg = inputs.geometry_radiation.geometry
    create_patches(district, cfg.resolution)
    cells, cell_surface = prepare_cells(district)
    candidates, shared_wall_cells, _ = obstacles_precalculation(
      district, cells, cell_surface, cfg.max_distance, cfg.dist_tol, cfg.vf_limit, False
    )
    counts = np.array(
      [0 if shared_wall_cells[i] else len(candidates[i].cells) for i in range(len(cells))],
      dtype=np.float64,
    )
    n_cells = len(cells)
    n_sw = int(sum(1 for x in shared_wall_cells if x))
    n_zero_cands = int(np.sum(counts == 0))
    # Gini coefficient of candidate work across cells
    sorted_c = np.sort(counts)
    idx = np.arange(1, n_cells + 1, dtype=np.float64)
    total_c = float(np.sum(sorted_c))
    gini = (
      float((2.0 * np.sum(idx * sorted_c)) / (n_cells * total_c) - (n_cells + 1.0) / n_cells)
      if total_c > 0.0
      else 0.0
    )
    out[sz] = {
      'n_cells': n_cells,
      'n_shared_wall_cells': n_sw,
      'shared_wall_pct': round(100.0 * n_sw / n_cells, 2),
      'zero_candidate_cells': n_zero_cands,
      'zero_candidate_pct': round(100.0 * n_zero_cands / n_cells, 2),
      'total_candidates': int(total_c),
      'min_cands': int(np.min(counts)),
      'median_cands': float(np.median(counts)),
      'mean_cands': round(float(np.mean(counts)), 2),
      'p90_cands': float(np.percentile(counts, 90)),
      'p99_cands': float(np.percentile(counts, 99)),
      'max_cands': int(np.max(counts)),
      'gini_coefficient': round(gini, 4),
    }
    print(
      f'  [Imbalance {sz}] N={n_cells}, shared_wall={n_sw} ({out[sz]["shared_wall_pct"]}%), '
      f'zero_cands={n_zero_cands} ({out[sz]["zero_candidate_pct"]}%), '
      f'cands min/med/mean/p99/max={out[sz]["min_cands"]}/{out[sz]["median_cands"]:.0f}/'
      f'{out[sz]["mean_cands"]:.1f}/{out[sz]["p99_cands"]:.0f}/{out[sz]["max_cands"]}, '
      f'Gini={gini:.4f}'
    )
    del inputs, district, cells, candidates
    gc.collect()
  return out


def run_exp1_view_schedules(thread_sweep: list[int], n_reps: int, phys_cores: int) -> dict:
  """Experiment 1: static vs dynamic(chunk) vs guided in Hipatia View ray_tracing."""
  print('\n=== Experiment 1: Hipatia View OpenMP Schedule Comparison ===')
  imbalance = _measure_view_imbalance(('base', 'medium'))

  max_t = thread_sweep[-1]
  test_threads = sorted({6, phys_cores, max_t} & set(thread_sweep))

  raw_rows: list[dict] = []
  summary_out: dict[str, dict] = {}

  for sz in ('base', 'medium'):
    summary_out[sz] = {}
    inputs = load_practice_inputs(sky_model='isotropic', problem_size=sz)
    district = inputs.geometry_radiation.district
    cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
    cells = _collect_cells(district)

    # First measure 1T baseline for View stages on this same district
    for nt in [1] + test_threads:
      sched_list = [('seq_1T', 1, 0)] if nt == 1 else VIEW_SCHEDULES
      summary_out[sz][str(nt)] = {}
      for label, sched_enum, chunk_sz in sched_list:
        runs = []
        for rep in range(-1, n_reps):
          _clear_view_outputs(district, cells)
          gc.collect()
          t0 = time.perf_counter()
          out = geometry_model._run_geometry_native(
            district, cfg, num_threads=nt, omp_schedule=sched_enum, omp_chunk_size=chunk_sz
          )
          wall_s = time.perf_counter() - t0
          tm = dict(geometry_model.LAST_VIEW_TIMINGS)
          tm['T_pack_s'] = tm['T_pack_in_s'] + tm['T_unpack_out_s']
          tm['wall_total_s'] = wall_s
          del out
          if rep >= 0:
            runs.append(tm)
            raw_rows.append({
              'size': sz,
              'threads': nt,
              'schedule': label,
              'omp_sched_enum': sched_enum,
              'chunk_size': chunk_sz,
              'rep': rep + 1,
              **{k: round(v, 6) for k, v in tm.items()},
            })

        rt_vals = [r['T_ray_tracing_cpp_s'] for r in runs]
        proc_vals = [r['T_proc_cpp_s'] for r in runs]
        tot_vals = [r['T_total_s'] for r in runs]
        summary_out[sz][str(nt)][label] = {
          'T_ray_tracing_cpp_s': _stats(rt_vals),
          'T_proc_cpp_s': _stats(proc_vals),
          'T_total_s': _stats(tot_vals),
          'T_obstacles_cpp_s': _stats([r['T_obstacles_cpp_s'] for r in runs]),
          'T_view_factors_weights_cpp_s': _stats([r['T_view_factors_weights_cpp_s'] for r in runs]),
        }
        if nt == 1:
          print(
            f'  [{sz} | 1T] {label:10s}: RT={statistics.median(rt_vals):.5f}s, '
            f'PROC={statistics.median(proc_vals):.5f}s, TOT={statistics.median(tot_vals):.5f}s'
          )
        else:
          rt1 = summary_out[sz]['1']['seq_1T']['T_ray_tracing_cpp_s']['median_s']
          p1 = summary_out[sz]['1']['seq_1T']['T_proc_cpp_s']['median_s']
          rt_med = statistics.median(rt_vals)
          p_med = statistics.median(proc_vals)
          summary_out[sz][str(nt)][label]['S_N_ray_tracing'] = round(rt1 / rt_med, 4)
          summary_out[sz][str(nt)][label]['S_N_proc'] = round(p1 / p_med, 4)
          print(
            f'  [{sz} | {nt:2d}T] {label:10s}: RT={rt_med:.5f}s (S_RT={rt1/rt_med:.2f}x), '
            f'PROC={p_med:.5f}s (S_proc={p1/p_med:.2f}x)'
          )

    _clear_view_outputs(district, cells)
    del inputs, district, cells
    gc.collect()

  if raw_rows:
    VIEW_SCHED_CSV.parent.mkdir(parents=True, exist_ok=True)
    with VIEW_SCHED_CSV.open('w', newline='', encoding='utf-8') as f:
      w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
      w.writeheader()
      w.writerows(raw_rows)
    print(f'Saved View schedule CSV -> {VIEW_SCHED_CSV}')

  return {'imbalance_stats': imbalance, 'tested_threads': test_threads, 'schedules': summary_out}


def _rebuild_exp1_from_csv(thread_sweep: list[int], phys_cores: int) -> dict:
  """Reconstruct Experiment 1 summary from existing b2_view_schedule_raw.csv."""
  print(f'\n=== Rebuilding Experiment 1 summary from {VIEW_SCHED_CSV.name} ===')
  rows = _load_csv_rows(VIEW_SCHED_CSV)
  imbalance = _measure_view_imbalance(('base', 'medium'))
  max_t = thread_sweep[-1]
  test_threads = sorted({6, phys_cores, max_t} & set(thread_sweep))
  summary_out: dict[str, dict] = {}
  for sz in ('base', 'medium'):
    summary_out[sz] = {}
    rt1 = 0.0
    p1 = 0.0
    for nt in [1] + test_threads:
      sched_list = [('seq_1T', 1, 0)] if nt == 1 else VIEW_SCHEDULES
      summary_out[sz][str(nt)] = {}
      for label, _, _ in sched_list:
        sub = [
          r for r in rows
          if r['size'] == sz and int(r['threads']) == nt and r['schedule'] == label
        ]
        if not sub:
          continue
        rt_vals = [float(r['T_ray_tracing_cpp_s']) for r in sub]
        proc_vals = [float(r['T_proc_cpp_s']) for r in sub]
        tot_vals = [float(r['T_total_s']) for r in sub]
        entry = {
          'T_ray_tracing_cpp_s': _stats(rt_vals),
          'T_proc_cpp_s': _stats(proc_vals),
          'T_total_s': _stats(tot_vals),
          'T_obstacles_cpp_s': _stats([float(r['T_obstacles_cpp_s']) for r in sub]),
          'T_view_factors_weights_cpp_s': _stats([float(r['T_view_factors_weights_cpp_s']) for r in sub]),
        }
        if nt == 1:
          rt1 = entry['T_ray_tracing_cpp_s']['median_s']
          p1 = entry['T_proc_cpp_s']['median_s']
        else:
          entry['S_N_ray_tracing'] = round(rt1 / entry['T_ray_tracing_cpp_s']['median_s'], 4)
          entry['S_N_proc'] = round(p1 / entry['T_proc_cpp_s']['median_s'], 4)
        summary_out[sz][str(nt)][label] = entry
  return {'imbalance_stats': imbalance, 'tested_threads': test_threads, 'schedules': summary_out}


def run_exp2_thermal_crossover(thread_sweep: list[int], n_reps: int) -> dict:
  """Experiment 2: Thermal spatial crossover N_th* across 61..3050 cells."""
  print('\n=== Experiment 2: Hipatia Thermal Spatial Crossover Study ===')
  arrays_base, meta_base = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / 'isotropic' / 'input', verify=True)

  factors = [
    ('base_1x', 1),
    ('scale_2x', 2),
    ('scale_3x', 3),
    ('scale_4x', 4),
    ('medium_5x', 5),
    ('large_20x', 20),
    ('xlarge_50x', 50),
  ]

  raw_rows: list[dict] = []
  crossover_summary: dict[str, dict] = {}

  for label, factor in factors:
    if factor == 1:
      arr, meta = arrays_base, meta_base
    else:
      arr, meta = _scale_thermal_inputs(arrays_base, meta_base, factor)
    th_input = ThermalInput(arrays=arr, metadata=meta)
    n_cells = int(len(arr['emissivity']))
    crossover_summary[label] = {'n_cells': n_cells, 'factor': factor, 'forced_omp': {}}

    t1_proc = 0.0
    t1_tot = 0.0
    for nt in thread_sweep:
      runs = []
      for rep in range(-1, n_reps):
        gc.collect()
        t0 = time.perf_counter()
        out = thermal_model._run_thermal_native(
          th_input, num_threads=nt, collect_stage_timings=False, spatial_threshold=1
        )
        wall_s = time.perf_counter() - t0
        tm = dict(thermal_model.LAST_THERMAL_TIMINGS)
        tm['T_pack_s'] = tm['T_pack_in_s'] + tm['T_unpack_out_s']
        tm['wall_total_s'] = wall_s
        del out
        gc.collect()
        if rep >= 0:
          runs.append(tm)
          raw_rows.append({
            'scale_label': label,
            'factor': factor,
            'n_cells': n_cells,
            'mode': 'forced_threshold_1',
            'threads': nt,
            'rep': rep + 1,
            'T_pack_in_s': round(tm['T_pack_in_s'], 6),
            'T_proc_cpp_s': round(tm['T_proc_cpp_s'], 6),
            'T_unpack_out_s': round(tm['T_unpack_out_s'], 6),
            'T_pack_s': round(tm['T_pack_s'], 6),
            'T_total_s': round(tm['T_total_s'], 6),
            'wall_total_s': round(tm['wall_total_s'], 6),
          })

      proc_stats = _stats([r['T_proc_cpp_s'] for r in runs])
      tot_stats = _stats([r['T_total_s'] for r in runs])
      if nt == 1:
        t1_proc = proc_stats['median_s']
        t1_tot = tot_stats['median_s']
      m_proc = _parallel_metrics(t1_proc, proc_stats['median_s'], nt)
      m_tot = _parallel_metrics(t1_tot, tot_stats['median_s'], nt)
      crossover_summary[label]['forced_omp'][str(nt)] = {
        'T_proc_cpp_s': proc_stats,
        'T_total_s': tot_stats,
        'speedup_proc': m_proc,
        'speedup_total': m_tot,
      }
      print(
        f'  [{label:10s} | N_th={n_cells:4d} | {nt:2d}T forced] '
        f'T_PROC={proc_stats["median_s"]:.4f}s (S_proc={m_proc["S_N"]:.2f}x, E={m_proc["E_N"]:.2f})'
      )

    # Also evaluate production auto-threshold (spatial_threshold=0) at max_threads
    max_t = thread_sweep[-1]
    runs_auto = []
    for rep in range(-1, n_reps):
      gc.collect()
      t0 = time.perf_counter()
      out = thermal_model._run_thermal_native(
        th_input, num_threads=max_t, collect_stage_timings=False, spatial_threshold=0
      )
      wall_s = time.perf_counter() - t0
      tm = dict(thermal_model.LAST_THERMAL_TIMINGS)
      tm['T_pack_s'] = tm['T_pack_in_s'] + tm['T_unpack_out_s']
      tm['wall_total_s'] = wall_s
      del out
      gc.collect()
      if rep >= 0:
        runs_auto.append(tm)
        raw_rows.append({
          'scale_label': label,
          'factor': factor,
          'n_cells': n_cells,
          'mode': 'auto_threshold_0',
          'threads': max_t,
          'rep': rep + 1,
          'T_pack_in_s': round(tm['T_pack_in_s'], 6),
          'T_proc_cpp_s': round(tm['T_proc_cpp_s'], 6),
          'T_unpack_out_s': round(tm['T_unpack_out_s'], 6),
          'T_pack_s': round(tm['T_pack_s'], 6),
          'T_total_s': round(tm['T_total_s'], 6),
          'wall_total_s': round(tm['wall_total_s'], 6),
        })
    auto_proc = _stats([r['T_proc_cpp_s'] for r in runs_auto])
    auto_tot = _stats([r['T_total_s'] for r in runs_auto])
    crossover_summary[label]['auto_threshold_max_t'] = {
      'threads': max_t,
      'T_proc_cpp_s': auto_proc,
      'T_total_s': auto_tot,
      'speedup_proc': _parallel_metrics(t1_proc, auto_proc['median_s'], max_t),
      'speedup_total': _parallel_metrics(t1_tot, auto_tot['median_s'], max_t),
    }

    if factor > 1:
      del arr, th_input
      gc.collect()

  if raw_rows:
    THERMAL_CROSS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with THERMAL_CROSS_CSV.open('w', newline='', encoding='utf-8') as f:
      w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
      w.writeheader()
      w.writerows(raw_rows)
    print(f'Saved Thermal crossover CSV -> {THERMAL_CROSS_CSV}')

  return crossover_summary


def _rebuild_exp2_from_csv(thread_sweep: list[int]) -> dict:
  """Reconstruct Experiment 2 summary from existing b2_thermal_crossover_raw.csv."""
  print(f'\n=== Rebuilding Experiment 2 summary from {THERMAL_CROSS_CSV.name} ===')
  rows = _load_csv_rows(THERMAL_CROSS_CSV)
  max_t = thread_sweep[-1]
  seen: list[tuple[str, int, int]] = []
  for r in rows:
    key = (r['scale_label'], int(r['factor']), int(r['n_cells']))
    if key not in seen:
      seen.append(key)
  crossover_summary: dict[str, dict] = {}
  for label, factor, n_cells in seen:
    crossover_summary[label] = {'n_cells': n_cells, 'factor': factor, 'forced_omp': {}}
    t1_proc = 0.0
    t1_tot = 0.0
    for nt in thread_sweep:
      sub = [
        r for r in rows
        if r['scale_label'] == label and r['mode'] == 'forced_threshold_1' and int(r['threads']) == nt
      ]
      if not sub:
        continue
      proc_stats = _stats([float(r['T_proc_cpp_s']) for r in sub])
      tot_stats = _stats([float(r['T_total_s']) for r in sub])
      if nt == 1:
        t1_proc = proc_stats['median_s']
        t1_tot = tot_stats['median_s']
      crossover_summary[label]['forced_omp'][str(nt)] = {
        'T_proc_cpp_s': proc_stats,
        'T_total_s': tot_stats,
        'speedup_proc': _parallel_metrics(t1_proc, proc_stats['median_s'], nt),
        'speedup_total': _parallel_metrics(t1_tot, tot_stats['median_s'], nt),
      }
    sub_auto = [
      r for r in rows
      if r['scale_label'] == label and r['mode'] == 'auto_threshold_0' and int(r['threads']) == max_t
    ]
    if sub_auto:
      auto_proc = _stats([float(r['T_proc_cpp_s']) for r in sub_auto])
      auto_tot = _stats([float(r['T_total_s']) for r in sub_auto])
      crossover_summary[label]['auto_threshold_max_t'] = {
        'threads': max_t,
        'T_proc_cpp_s': auto_proc,
        'T_total_s': auto_tot,
        'speedup_proc': _parallel_metrics(t1_proc, auto_proc['median_s'], max_t),
        'speedup_total': _parallel_metrics(t1_tot, auto_tot['median_s'], max_t),
      }
  return crossover_summary


def _measure_local_python_view(sizes: tuple[str, ...] = ('base', 'medium'), n_reps: int = 3) -> dict[str, float]:
  """Measure T_Python of View on the exact same CPU."""
  print('\n=== Measuring local T_Python for View (same-CPU G_lang) ===')
  out: dict[str, float] = {}
  for sz in sizes:
    inputs = load_practice_inputs(sky_model='isotropic', problem_size=sz)
    district = inputs.geometry_radiation.district
    cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
    cells = _collect_cells(district)
    vals = []
    for rep in range(-1, n_reps):
      _clear_view_outputs(district, cells)
      gc.collect()
      t0 = time.perf_counter()
      run_hipatia_view(
        district,
        cfg.resolution,
        cfg.max_distance,
        cfg.dist_tol,
        cfg.vf_limit,
        False,
        cfg.output_path,
        False,
      )
      elapsed = time.perf_counter() - t0
      if rep >= 0:
        vals.append(elapsed)
    med = float(statistics.median(vals))
    out[sz] = round(med, 6)
    print(f'  [View Python | {sz}] T_Python median = {med:.4f}s')
    _clear_view_outputs(district, cells)
    del inputs, district, cells
    gc.collect()
  return out


def _measure_local_python_rad(sizes: tuple[str, ...] = ('base',), n_reps: int = 3) -> dict[str, dict[str, float]]:
  """Measure T_Python of Rad locally so G_lang uses the exact same CPU."""
  print(f'\n=== Measuring local T_Python for Rad ({", ".join(sizes)}) for strict same-CPU G_lang ===')
  out: dict[str, dict[str, float]] = {}
  for sz in sizes:
    out[sz] = {}
    for sky in ('isotropic', 'anisotropic'):
      inputs = load_practice_inputs(sky_model=sky, problem_size=sz)
      district = inputs.geometry_radiation.district
      geom_cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
      rad_cfg = replace(inputs.geometry_radiation.radiation, verbose=False, save_outputs=False)
      geometry_model.run_geometry_model(district, geom_cfg)
      cells = _collect_cells(district)

      vals = []
      for rep in range(-1, n_reps):
        _clear_rad_outputs(cells)
        gc.collect()
        t0 = time.perf_counter()
        run_hipatia_rad(
          district=district,
          beam_rad_mode=rad_cfg.beam_rad_mode,
          sky_model=rad_cfg.sky_model,
          min_solar_elevation=rad_cfg.min_solar_elevation,
          save_global_irradiance=False,
          output_path=rad_cfg.output_path,
          verbose=False,
        )
        elapsed = time.perf_counter() - t0
        if rep >= 0:
          vals.append(elapsed)
      med = float(statistics.median(vals))
      out[sz][sky] = round(med, 6)
      print(f'  [Rad Python {sz} | {sky}] T_Python median = {med:.4f}s')
      _clear_rad_outputs(cells)
      _clear_view_outputs(district, cells)
      del inputs, district, cells
      gc.collect()
  return out


def _measure_local_python_thermal(
    sizes: tuple[str, ...] = ('base', 'medium', 'large', 'xlarge'),
    n_reps: int = 3,
) -> dict[str, dict[str, float]]:
  """Measure T_Python of Thermal locally across scales for strict same-CPU G_lang."""
  print('\n=== Measuring local T_Python for Thermal (same-CPU G_lang) ===')
  out: dict[str, dict[str, float]] = {'isotropic': {}, 'anisotropic': {}}
  for sky in ('isotropic', 'anisotropic'):
    arrays_base, meta_base = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / sky / 'input', verify=True)
    for sz in sizes:
      factor = PROBLEM_SIZES[sz]['thermal_factor']
      arr, meta = (arrays_base, meta_base) if factor == 1 else _scale_thermal_inputs(arrays_base, meta_base, factor)
      th_input = ThermalInput(arrays=arr, metadata=meta)
      vals = []
      for rep in range(-1, n_reps):
        gc.collect()
        t0 = time.perf_counter()
        res_py = run_hipatia_thermal(th_input)
        elapsed = time.perf_counter() - t0
        del res_py
        gc.collect()
        if rep >= 0:
          vals.append(elapsed)
      med = float(statistics.median(vals))
      out[sky][sz] = round(med, 6)
      print(f'  [Thermal Python {sky:11s} | {sz:6s}] T_Python median = {med:.4f}s')
      if factor > 1:
        del arr, th_input
        gc.collect()
  return out


def _ts() -> str:
  return time.strftime('[%H:%M:%S]')


def _flush_strong_csv(raw_rows: list[dict]) -> None:
  if not raw_rows:
    return
  STRONG_GUSTAFSON_CSV.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = STRONG_GUSTAFSON_CSV.with_suffix('.csv.tmp')
  with tmp_path.open('w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
    w.writeheader()
    w.writerows(raw_rows)
  tmp_path.replace(STRONG_GUSTAFSON_CSV)


def _save_payload_checkpoint(payload: dict) -> None:
  OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = OUTPUT_JSON.with_suffix('.json.tmp')
  tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  tmp_path.replace(OUTPUT_JSON)


def run_exp3_strong_and_gustafson(
    thread_sweep: list[int],
    n_reps: int,
    ram_gib: float,
    cpu_model: str,
    phys_cores: int,
    payload: dict | None = None,
) -> dict:
  """Experiment 3: Full 2D Amdahl x Gustafson scaling across View, Rad, and Thermal."""
  print(f'\n{_ts()} === Experiment 3: 2D Strong Scaling (Amdahl) x Size Scaling (Gustafson) ===')
  include_vr_xlarge = ram_gib >= 14.0
  vr_sizes = ('base', 'medium', 'large', 'xlarge') if include_vr_xlarge else ('base', 'medium', 'large')
  th_sizes = ('base', 'medium', 'large', 'xlarge')
  rad_xlarge_threads = sorted({1, 6, phys_cores, 12, thread_sweep[-1]} & set(thread_sweep))

  prev_exp3 = (payload or {}).get('exp3_strong_gustafson', {})
  prev_local = prev_exp3.get('local_python_same_cpu_s')
  resume_from_checkpoint = (
    isinstance(prev_local, dict)
    and (payload or {}).get('cpu_model') == cpu_model
    and STRONG_GUSTAFSON_CSV.exists()
  )
  if isinstance(prev_local, dict) and (payload or {}).get('cpu_model') == cpu_model:
    view_py_local = prev_local['view']
    rad_py_local = prev_local['rad']
    th_py_local = prev_local['thermal']
    print(f'{_ts()} Reusing local T_Python baseline from {OUTPUT_JSON.name} for {cpu_model}.')
  else:
    view_py = json.loads(VIEW_PY_PROFILE.read_text(encoding='utf-8')) if VIEW_PY_PROFILE.exists() else None
    rad_py = json.loads(RAD_PY_PROFILE.read_text(encoding='utf-8')) if RAD_PY_PROFILE.exists() else None
    th_py = json.loads(THERMAL_PY_PROFILE.read_text(encoding='utf-8')) if THERMAL_PY_PROFILE.exists() else None

    if view_py and view_py.get('cpu_model') == cpu_model:
      view_py_local = {
        sz: round(float(view_py['sizes'][sz]['summary_verbose_false']['total']['median_s']), 6)
        for sz in ('base', 'medium')
        if sz in view_py.get('sizes', {})
      }
    else:
      view_py_local = _measure_local_python_view(('base', 'medium'), n_reps=3)

    if rad_py and rad_py.get('cpu_model') == cpu_model:
      rad_py_local = _measure_local_python_rad(('base',), n_reps=3)
      rad_py_local['medium'] = {
        sky: round(float(rad_py['sizes']['medium'][sky]['summary_verbose_false']['total']['median_s']), 6)
        for sky in ('isotropic', 'anisotropic')
      }
    else:
      rad_py_local = _measure_local_python_rad(('base', 'medium'), n_reps=3)

    if th_py and th_py.get('cpu_model') == cpu_model:
      th_py_local = {
        sky: {
          sz: round(float(th_py['sizes'][sz][sky]['total']['median_s']), 6)
          for sz in th_sizes
          if sz in th_py.get('sizes', {}) and sky in th_py['sizes'][sz]
        }
        for sky in ('isotropic', 'anisotropic')
      }
    else:
      th_py_local = _measure_local_python_thermal(th_sizes, n_reps=3)

  if resume_from_checkpoint:
    raw_rows: list[dict] = _load_csv_rows(STRONG_GUSTAFSON_CSV)
    results: dict[str, dict] = {
      'view': dict(prev_exp3.get('view', {})),
      'rad': {
        'isotropic': dict(prev_exp3.get('rad', {}).get('isotropic', {})),
        'anisotropic': dict(prev_exp3.get('rad', {}).get('anisotropic', {})),
      },
      'thermal': {
        'isotropic': dict(prev_exp3.get('thermal', {}).get('isotropic', {})),
        'anisotropic': dict(prev_exp3.get('thermal', {}).get('anisotropic', {})),
      },
      'local_python_same_cpu_s': {
        'view': view_py_local,
        'rad': rad_py_local,
        'thermal': th_py_local,
      },
      'local_python_rad_base_s': rad_py_local['base'],
      'rad_xlarge_threads': rad_xlarge_threads,
      'vr_xlarge_executed': include_vr_xlarge,
    }
    print(f'{_ts()} Resuming Exp 3 from checkpoint ({len(raw_rows)} raw rows loaded).')
  else:
    raw_rows = []
    results = {
      'view': {},
      'rad': {'isotropic': {}, 'anisotropic': {}},
      'thermal': {'isotropic': {}, 'anisotropic': {}},
      'local_python_same_cpu_s': {
        'view': view_py_local,
        'rad': rad_py_local,
        'thermal': th_py_local,
      },
      'local_python_rad_base_s': rad_py_local['base'],
      'rad_xlarge_threads': rad_xlarge_threads,
      'vr_xlarge_executed': include_vr_xlarge,
    }
  if payload is not None:
    payload['exp3_strong_gustafson'] = results
    _save_payload_checkpoint(payload)

  # 1) Hipatia View (base, medium, large[, xlarge])
  print('\n--- Strong & Size Scaling: Hipatia View ---')
  for sz in vr_sizes:
    if (
      len(results['view'].get(sz, {}).get('threads', {})) == len(thread_sweep)
      and any(r['model'] == 'view' and r['size'] == sz for r in raw_rows)
    ):
      print(f'  {_ts()} [View | {sz:6s}] SKIPPED (already complete in checkpoint).')
      continue
    raw_rows = [r for r in raw_rows if not (r['model'] == 'view' and r['size'] == sz)]
    inputs = load_practice_inputs(sky_model='isotropic', problem_size=sz)
    district = inputs.geometry_radiation.district
    cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
    cells = _collect_cells(district)
    dims = {'n_surfaces': len(district.urban_surfaces), 'n_cells': len(cells)}

    t_py_med = view_py_local.get(sz)

    results['view'][sz] = {'dimensions': dims, 'T_Python_same_cpu_s': t_py_med, 'threads': {}}
    t1_proc = 0.0
    t1_tot = 0.0

    for nt in thread_sweep:
      runs = []
      for rep in range(-1, n_reps):
        _clear_view_outputs(district, cells)
        gc.collect()
        t0 = time.perf_counter()
        out = geometry_model._run_geometry_native(
          district, cfg, num_threads=nt, omp_schedule=0, omp_chunk_size=0
        )
        wall_s = time.perf_counter() - t0
        tm = dict(geometry_model.LAST_VIEW_TIMINGS)
        tm['T_pack_s'] = tm['T_pack_in_s'] + tm['T_unpack_out_s']
        tm['wall_total_s'] = wall_s
        if rep == 0:
          dims['n_patches'] = int(district.patches_data['n_patches'])
        del out
        if rep >= 0:
          runs.append(tm)
          raw_rows.append({
            'model': 'view',
            'sky_model': 'isotropic',
            'size': sz,
            'n_cells': dims['n_cells'],
            'threads': nt,
            'rep': rep + 1,
            'T_pack_in_s': round(tm['T_pack_in_s'], 6),
            'T_unpack_out_s': round(tm['T_unpack_out_s'], 6),
            'T_pack_s': round(tm['T_pack_s'], 6),
            'T_proc_cpp_s': round(tm['T_proc_cpp_s'], 6),
            'T_total_s': round(tm['T_total_s'], 6),
            'wall_total_s': round(tm['wall_total_s'], 6),
            'stage1_s': round(tm['T_patches_prepare_cpp_s'], 6),
            'stage2_s': round(tm['T_obstacles_cpp_s'], 6),
            'stage3_s': round(tm['T_ray_tracing_cpp_s'], 6),
            'stage4_s': round(tm['T_view_factors_weights_cpp_s'], 6),
            'stage5_s': 0.0,
          })

      entry = {
        'T_pack_s': _stats([r['T_pack_s'] for r in runs]),
        'T_pack_in_s': _stats([r['T_pack_in_s'] for r in runs]),
        'T_unpack_out_s': _stats([r['T_unpack_out_s'] for r in runs]),
        'T_proc_cpp_s': _stats([r['T_proc_cpp_s'] for r in runs]),
        'T_total_s': _stats([r['T_total_s'] for r in runs]),
        'T_patches_prepare_cpp_s': _stats([r['T_patches_prepare_cpp_s'] for r in runs]),
        'T_obstacles_cpp_s': _stats([r['T_obstacles_cpp_s'] for r in runs]),
        'T_ray_tracing_cpp_s': _stats([r['T_ray_tracing_cpp_s'] for r in runs]),
        'T_view_factors_weights_cpp_s': _stats([r['T_view_factors_weights_cpp_s'] for r in runs]),
      }
      if nt == 1:
        t1_proc = entry['T_proc_cpp_s']['median_s']
        t1_tot = entry['T_total_s']['median_s']
        if t_py_med is not None:
          results['view'][sz]['G_lang_total'] = round(t_py_med / t1_tot, 4)
          results['view'][sz]['G_lang_proc'] = round(t_py_med / t1_proc, 4)

      entry['speedup_proc'] = _parallel_metrics(t1_proc, entry['T_proc_cpp_s']['median_s'], nt)
      entry['speedup_total'] = _parallel_metrics(t1_tot, entry['T_total_s']['median_s'], nt)
      results['view'][sz]['threads'][str(nt)] = entry
      print(
        f'  {_ts()} [View | {sz:6s} | {nt:2d}T] pack={entry["T_pack_s"]["median_s"]:.4f}s, '
        f'PROC={entry["T_proc_cpp_s"]["median_s"]:.4f}s (S_proc={entry["speedup_proc"]["S_N"]:.2f}x), '
        f'TOT={entry["T_total_s"]["median_s"]:.4f}s (S_tot={entry["speedup_total"]["S_N"]:.2f}x)'
      )

    _flush_strong_csv(raw_rows)
    if payload is not None:
      _save_payload_checkpoint(payload)
    _clear_view_outputs(district, cells)
    del inputs, district, cells
    gc.collect()

  # 2) Hipatia Rad (isotropic & anisotropic across base..large[, xlarge])
  print('\n--- Strong & Size Scaling: Hipatia Rad ---')
  for sky in ('isotropic', 'anisotropic'):
    for sz in vr_sizes:
      nt_list = rad_xlarge_threads if sz == 'xlarge' else thread_sweep
      if (
        len(results['rad'][sky].get(sz, {}).get('threads', {})) == len(nt_list)
        and any(r['model'] == 'rad' and r['sky_model'] == sky and r['size'] == sz for r in raw_rows)
      ):
        print(f'  {_ts()} [Rad {sky:11s} | {sz:6s}] SKIPPED (already complete in checkpoint).')
        continue
      raw_rows = [
        r for r in raw_rows
        if not (r['model'] == 'rad' and r['sky_model'] == sky and r['size'] == sz)
      ]
      inputs = load_practice_inputs(sky_model=sky, problem_size=sz)
      district = inputs.geometry_radiation.district
      geom_cfg = replace(inputs.geometry_radiation.geometry, verbose=False, save_outputs=False)
      rad_cfg = replace(inputs.geometry_radiation.radiation, verbose=False, save_outputs=False)
      geometry_model.run_geometry_model(district, geom_cfg)
      cells = _collect_cells(district)
      dims = {
        'n_surfaces': len(district.urban_surfaces),
        'n_cells': len(cells),
        'n_patches': int(district.patches_data['n_patches']),
        'n_timesteps': int(len(district.boundaries_weather_data['beam_horiz'])),
      }

      t_py_med = rad_py_local.get(sz, {}).get(sky)
      results['rad'][sky][sz] = {'dimensions': dims, 'T_Python_same_cpu_s': t_py_med, 'threads': {}}
      t1_proc = 0.0
      t1_tot = 0.0

      for nt in nt_list:
        runs = []
        for rep in range(-1, n_reps):
          _clear_rad_outputs(cells)
          gc.collect()
          t0 = time.perf_counter()
          out = radiation_model._run_radiation_native(district, rad_cfg, num_threads=nt)
          wall_s = time.perf_counter() - t0
          tm = dict(radiation_model.LAST_RAD_TIMINGS)
          tm['T_pack_s'] = tm['T_pack_in_s'] + tm['T_unpack_out_s']
          tm['wall_total_s'] = wall_s
          del out
          _clear_rad_outputs(cells)
          gc.collect()
          if rep >= 0:
            runs.append(tm)
            raw_rows.append({
              'model': 'rad',
              'sky_model': sky,
              'size': sz,
              'n_cells': dims['n_cells'],
              'threads': nt,
              'rep': rep + 1,
              'T_pack_in_s': round(tm['T_pack_in_s'], 6),
              'T_unpack_out_s': round(tm['T_unpack_out_s'], 6),
              'T_pack_s': round(tm['T_pack_s'], 6),
              'T_proc_cpp_s': round(tm['T_proc_cpp_s'], 6),
              'T_total_s': round(tm['T_total_s'], 6),
              'wall_total_s': round(tm['wall_total_s'], 6),
              'stage1_s': round(tm['T_beam_cpp_s'], 6),
              'stage2_s': round(tm['T_diffuse_cpp_s'], 6),
              'stage3_s': round(tm['T_reflected_lu_cpp_s'], 6),
              'stage4_s': round(tm['T_reflected_solve_cpp_s'], 6),
              'stage5_s': round(tm['T_epilogue_cpp_s'], 6),
            })

        entry = {
          'T_pack_s': _stats([r['T_pack_s'] for r in runs]),
          'T_pack_in_s': _stats([r['T_pack_in_s'] for r in runs]),
          'T_unpack_out_s': _stats([r['T_unpack_out_s'] for r in runs]),
          'T_proc_cpp_s': _stats([r['T_proc_cpp_s'] for r in runs]),
          'T_total_s': _stats([r['T_total_s'] for r in runs]),
          'T_beam_cpp_s': _stats([r['T_beam_cpp_s'] for r in runs]),
          'T_diffuse_cpp_s': _stats([r['T_diffuse_cpp_s'] for r in runs]),
          'T_reflected_lu_cpp_s': _stats([r['T_reflected_lu_cpp_s'] for r in runs]),
          'T_reflected_solve_cpp_s': _stats([r['T_reflected_solve_cpp_s'] for r in runs]),
          'T_epilogue_cpp_s': _stats([r['T_epilogue_cpp_s'] for r in runs]),
        }
        if nt == 1:
          t1_proc = entry['T_proc_cpp_s']['median_s']
          t1_tot = entry['T_total_s']['median_s']
          if t_py_med is not None:
            results['rad'][sky][sz]['G_lang_total'] = round(t_py_med / t1_tot, 4)
            results['rad'][sky][sz]['G_lang_proc'] = round(t_py_med / t1_proc, 4)

        entry['speedup_proc'] = _parallel_metrics(t1_proc, entry['T_proc_cpp_s']['median_s'], nt)
        entry['speedup_total'] = _parallel_metrics(t1_tot, entry['T_total_s']['median_s'], nt)
        results['rad'][sky][sz]['threads'][str(nt)] = entry
        print(
          f'  {_ts()} [Rad {sky:11s} | {sz:6s} | {nt:2d}T] pack={entry["T_pack_s"]["median_s"]:.4f}s, '
          f'PROC={entry["T_proc_cpp_s"]["median_s"]:.4f}s (S_proc={entry["speedup_proc"]["S_N"]:.2f}x, '
          f'E={entry["speedup_proc"]["E_N"]:.2f})'
        )

      _flush_strong_csv(raw_rows)
      if payload is not None:
        _save_payload_checkpoint(payload)
      _clear_view_outputs(district, cells)
      del inputs, district, cells
      gc.collect()

  # 3) Hipatia Thermal (isotropic & anisotropic across base..xlarge, production spatial_threshold=0)
  print('\n--- Strong & Size Scaling: Hipatia Thermal (spatial_threshold=0) ---')
  for sky in ('isotropic', 'anisotropic'):
    arrays_base, meta_base = load_coupling_inputs(Path(DEFAULT_THERMAL_ROOT) / sky / 'input', verify=True)
    for sz in th_sizes:
      if (
        'auto_production' in results['thermal'][sky].get(sz, {})
        and any(r['model'] == 'thermal' and r['sky_model'] == sky and r['size'] == sz for r in raw_rows)
      ):
        print(f'  {_ts()} [Thermal {sky:11s} | {sz:6s}] SKIPPED (already complete in checkpoint).')
        continue
      raw_rows = [
        r for r in raw_rows
        if not (r['model'] == 'thermal' and r['sky_model'] == sky and r['size'] == sz)
      ]
      factor = PROBLEM_SIZES[sz]['thermal_factor']
      if factor == 1:
        arr, meta = arrays_base, meta_base
      else:
        arr, meta = _scale_thermal_inputs(arrays_base, meta_base, factor)
      th_input = ThermalInput(arrays=arr, metadata=meta)
      dims = {
        'n_cells': int(len(arr['emissivity'])),
        'n_steps': int(len(arr['outdoor_air_temperature'])),
      }
      t_py_med = th_py_local.get(sky, {}).get(sz)

      results['thermal'][sky][sz] = {'dimensions': dims, 'T_Python_same_cpu_s': t_py_med, 'threads': {}}
      t1_proc = 0.0
      t1_tot = 0.0

      for nt in thread_sweep:
        runs = []
        for rep in range(-1, n_reps):
          gc.collect()
          t0 = time.perf_counter()
          out = thermal_model._run_thermal_native(
            th_input, num_threads=nt, collect_stage_timings=False, spatial_threshold=0
          )
          wall_s = time.perf_counter() - t0
          tm = dict(thermal_model.LAST_THERMAL_TIMINGS)
          tm['T_pack_s'] = tm['T_pack_in_s'] + tm['T_unpack_out_s']
          tm['wall_total_s'] = wall_s
          del out
          gc.collect()
          if rep >= 0:
            runs.append(tm)
            raw_rows.append({
              'model': 'thermal',
              'sky_model': sky,
              'size': sz,
              'n_cells': dims['n_cells'],
              'threads': nt,
              'rep': rep + 1,
              'T_pack_in_s': round(tm['T_pack_in_s'], 6),
              'T_unpack_out_s': round(tm['T_unpack_out_s'], 6),
              'T_pack_s': round(tm['T_pack_s'], 6),
              'T_proc_cpp_s': round(tm['T_proc_cpp_s'], 6),
              'T_total_s': round(tm['T_total_s'], 6),
              'wall_total_s': round(tm['wall_total_s'], 6),
              'stage1_s': 0.0,
              'stage2_s': 0.0,
              'stage3_s': 0.0,
              'stage4_s': 0.0,
              'stage5_s': 0.0,
            })

        # 1 instrumented pass for stage breakdown at key physical/logical thread counts
        stage_bd = None
        if nt in {1, 6, phys_cores, 12, thread_sweep[-1]}:
          out_st = thermal_model._run_thermal_native(
            th_input, num_threads=nt, collect_stage_timings=True, spatial_threshold=0
          )
          stage_bd = {
            'T_precompute_cpp_s': round(thermal_model.LAST_THERMAL_TIMINGS['T_precompute_cpp_s'], 6),
            'T_convolution_cpp_s': round(thermal_model.LAST_THERMAL_TIMINGS['T_convolution_cpp_s'], 6),
            'T_longwave_cpp_s': round(thermal_model.LAST_THERMAL_TIMINGS['T_longwave_cpp_s'], 6),
            'T_surface_balance_cpp_s': round(thermal_model.LAST_THERMAL_TIMINGS['T_surface_balance_cpp_s'], 6),
            'T_convergence_cpp_s': round(thermal_model.LAST_THERMAL_TIMINGS['T_convergence_cpp_s'], 6),
          }
          del out_st
          gc.collect()

        entry = {
          'T_pack_s': _stats([r['T_pack_s'] for r in runs]),
          'T_pack_in_s': _stats([r['T_pack_in_s'] for r in runs]),
          'T_unpack_out_s': _stats([r['T_unpack_out_s'] for r in runs]),
          'T_proc_cpp_s': _stats([r['T_proc_cpp_s'] for r in runs]),
          'T_total_s': _stats([r['T_total_s'] for r in runs]),
          'stage_breakdown_instrumented': stage_bd,
        }
        if nt == 1:
          t1_proc = entry['T_proc_cpp_s']['median_s']
          t1_tot = entry['T_total_s']['median_s']
          if t_py_med is not None:
            results['thermal'][sky][sz]['G_lang_total'] = round(t_py_med / t1_tot, 4)
            results['thermal'][sky][sz]['G_lang_proc'] = round(t_py_med / t1_proc, 4)

        entry['speedup_proc'] = _parallel_metrics(t1_proc, entry['T_proc_cpp_s']['median_s'], nt)
        entry['speedup_total'] = _parallel_metrics(t1_tot, entry['T_total_s']['median_s'], nt)
        results['thermal'][sky][sz]['threads'][str(nt)] = entry
        print(
          f'  {_ts()} [Thermal {sky:11s} | {sz:6s} | {nt:2d}T] pack={entry["T_pack_s"]["median_s"]:.4f}s, '
          f'PROC={entry["T_proc_cpp_s"]["median_s"]:.4f}s (S_proc={entry["speedup_proc"]["S_N"]:.2f}x, '
          f'E={entry["speedup_proc"]["E_N"]:.2f})'
        )

      # Measure production auto-thread policy (num_threads=0, spatial_threshold=0)
      runs_auto = []
      for rep in range(-1, n_reps):
        gc.collect()
        t0 = time.perf_counter()
        out_auto = thermal_model._run_thermal_native(
          th_input, num_threads=0, collect_stage_timings=False, spatial_threshold=0
        )
        wall_s = time.perf_counter() - t0
        tm = dict(thermal_model.LAST_THERMAL_TIMINGS)
        tm['T_pack_s'] = tm['T_pack_in_s'] + tm['T_unpack_out_s']
        tm['wall_total_s'] = wall_s
        del out_auto
        gc.collect()
        if rep >= 0:
          runs_auto.append(tm)
      auto_proc = _stats([r['T_proc_cpp_s'] for r in runs_auto])
      auto_tot = _stats([r['T_total_s'] for r in runs_auto])
      auto_sp_proc = round(t1_proc / auto_proc['median_s'], 4) if auto_proc['median_s'] > 0 else 0.0
      auto_sp_tot = round(t1_tot / auto_tot['median_s'], 4) if auto_tot['median_s'] > 0 else 0.0
      results['thermal'][sky][sz]['auto_production'] = {
        'T_pack_s': _stats([r['T_pack_s'] for r in runs_auto]),
        'T_proc_cpp_s': auto_proc,
        'T_total_s': auto_tot,
        'S_proc_vs_1T': auto_sp_proc,
        'S_total_vs_1T': auto_sp_tot,
      }
      print(
        f'  {_ts()} [Thermal {sky:11s} | {sz:6s} | AUTO] '
        f'PROC={auto_proc["median_s"]:.4f}s (S_proc={auto_sp_proc:.2f}x), '
        f'TOT={auto_tot["median_s"]:.4f}s (S_tot={auto_sp_tot:.2f}x)'
      )

      _flush_strong_csv(raw_rows)
      if payload is not None:
        _save_payload_checkpoint(payload)
      if factor > 1:
        del arr, th_input
        gc.collect()

  if raw_rows:
    _flush_strong_csv(raw_rows)
    print(f'Saved Strong & Gustafson CSV -> {STRONG_GUSTAFSON_CSV}')

  return results


def _load_csv_rows(path: Path) -> list[dict]:
  with path.open('r', encoding='utf-8') as f:
    return list(csv.DictReader(f))


def generate_plots(payload: dict) -> list[str]:
  """Generate 4 publication-ready matplotlib figures with boxplots."""
  PLOTS_DIR.mkdir(parents=True, exist_ok=True)
  generated: list[str] = []

  cpu_lbl = payload.get('cpu_model', 'CPU')
  thread_sweep = payload.get('thread_sweep', [1, 2, 4, 6, 8, 12])
  phys_cores = int(payload.get('physical_cores', 6))
  vr_xlarge = bool(payload.get('exp3_strong_gustafson', {}).get('vr_xlarge_executed', False))
  max_t = thread_sweep[-1]

  # ── Plot 1: View Schedules Boxplot ────────────────────────────────────────
  if VIEW_SCHED_CSV.exists():
    rows = _load_csv_rows(VIEW_SCHED_CSV)
    sched_labels = [s[0] for s in VIEW_SCHEDULES]
    tested_t = sorted({int(r['threads']) for r in rows if int(r['threads']) > 1})
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)
    for ax, sz in zip(axes, ('base', 'medium')):
      nt_plot = max_t if max_t in tested_t else tested_t[-1]
      data_rt = []
      for lbl in sched_labels:
        vals = [
          float(r['T_ray_tracing_cpp_s'])
          for r in rows
          if r['size'] == sz and int(r['threads']) == nt_plot and r['schedule'] == lbl
        ]
        data_rt.append(vals)
      bp = ax.boxplot(data_rt, tick_labels=sched_labels, patch_artist=True, showfliers=True)
      colors = ['#d9534f' if 'static' in l else ('#2b7bba' if 'dynamic' in l else '#5cb85c') for l in sched_labels]
      for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
      for med in bp['medians']:
        med.set_color('black')
        med.set_linewidth(1.6)
      # Annotate 1T reference line
      t1_vals = [float(r['T_ray_tracing_cpp_s']) for r in rows if r['size'] == sz and int(r['threads']) == 1]
      if t1_vals:
        t1_med = statistics.median(t1_vals)
        ax.axhline(t1_med, color='#444444', linestyle=':', linewidth=1.2, label=f'1T secuencial ({t1_med:.3f}s)')
        ax.legend(loc='upper right', fontsize=8.5)
      ax.set_title(f'View ray_tracing ({sz}, {nt_plot} hilos)', fontsize=11, fontweight='bold')
      ax.set_ylabel('Tiempo ray_tracing (s)')
      ax.tick_params(axis='x', rotation=35)
      ax.grid(True, linestyle='--', alpha=0.35)
    fig.suptitle(f'Comparativa de planificadores OpenMP en Hipatia View — {cpu_lbl}', fontsize=12.5, fontweight='bold')
    fig.tight_layout()
    p1 = PLOTS_DIR / 'b2_view_schedules_boxplot.png'
    fig.savefig(p1)
    plt.close(fig)
    generated.append(str(p1))

  # ── Plot 2: Strong Scaling Boxplots & Speedup Curves ─────────────────────
  if STRONG_GUSTAFSON_CSV.exists():
    rows = _load_csv_rows(STRONG_GUSTAFSON_CSV)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    view_sz = 'xlarge' if vr_xlarge else 'large'
    view_title = 'Hipatia View (xlarge, N=11.328)' if vr_xlarge else 'Hipatia View (large, N=5.664)'
    panels = [
      ('view', 'isotropic', view_sz, view_title),
      ('rad', 'isotropic', 'large', 'Hipatia Rad Isótropo (large, N=5.664)'),
      ('rad', 'anisotropic', 'large', 'Hipatia Rad Anisótropo (large, N=5.664)'),
      ('thermal', 'isotropic', 'xlarge', 'Hipatia Thermal Isótropo (xlarge, N_th=3.050)'),
    ]
    for ax, (mod, sky, sz, title) in zip(axes.flat, panels):
      sub = [r for r in rows if r['model'] == mod and r['sky_model'] == sky and r['size'] == sz]
      if not sub:
        continue
      nts = sorted({int(r['threads']) for r in sub})
      t1_proc = statistics.median([float(r['T_proc_cpp_s']) for r in sub if int(r['threads']) == 1])
      t1_tot = statistics.median([float(r['T_total_s']) for r in sub if int(r['threads']) == 1])
      s_proc_boxes = []
      s_tot_meds = []
      for nt in nts:
        p_vals = [t1_proc / float(r['T_proc_cpp_s']) for r in sub if int(r['threads']) == nt]
        t_vals = [t1_tot / float(r['T_total_s']) for r in sub if int(r['threads']) == nt]
        s_proc_boxes.append(p_vals)
        s_tot_meds.append(statistics.median(t_vals))

      pos = np.arange(len(nts))
      bp = ax.boxplot(s_proc_boxes, positions=pos, widths=0.45, patch_artist=True)
      for patch in bp['boxes']:
        patch.set_facecolor('#2b7bba')
        patch.set_alpha(0.65)
      for med in bp['medians']:
        med.set_color('black')
        med.set_linewidth(1.5)
      ax.plot(pos, s_tot_meds, marker='s', color='#d9534f', linewidth=1.8, label='Speedup Total (con T_pack)')
      ax.plot(pos, nts, linestyle='--', color='#777777', linewidth=1.1, label='Ideal lineal (S_N = N)')
      ax.set_xticks(pos)
      ax.set_xticklabels([str(x) for x in nts])
      ax.set_xlabel('Hilos OpenMP (N)')
      ax.set_ylabel('Speedup paralelo S_N = T_C++(1) / T_C++(N)')
      ax.set_title(title, fontsize=10.5, fontweight='bold')
      ax.grid(True, linestyle='--', alpha=0.35)
      ax.legend(loc='upper left', fontsize=8.5)
    fig.suptitle(f'Escalabilidad Fuerte (Ley de Amdahl) en CPU — {cpu_lbl}', fontsize=13, fontweight='bold')
    fig.tight_layout()
    p2 = PLOTS_DIR / 'b2_strong_scaling_speedup_boxplots.png'
    fig.savefig(p2)
    plt.close(fig)
    generated.append(str(p2))

  # ── Plot 3: Thermal Spatial Crossover + Gustafson Scaled Efficiency ──────
  if THERMAL_CROSS_CSV.exists() and STRONG_GUSTAFSON_CSV.exists():
    c_rows = _load_csv_rows(THERMAL_CROSS_CSV)
    s_rows = _load_csv_rows(STRONG_GUSTAFSON_CSV)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)

    # Panel A: Thermal spatial crossover S_N vs N_th
    scales = sorted({(int(r['n_cells']), r['scale_label']) for r in c_rows})
    n_cells_list = [x[0] for x in scales]
    crossover_series = [
      (4, '#5cb85c', '^'),
      (6, '#2b7bba', 'o'),
      (phys_cores, '#9467bd', 'P'),
      (max_t, '#d9534f', 's'),
    ]
    seen_nt: set[int] = set()
    for nt_plot, color, marker in crossover_series:
      if nt_plot not in thread_sweep or nt_plot in seen_nt:
        continue
      seen_nt.add(nt_plot)
      sn_forced = []
      for nc, _ in scales:
        t1 = statistics.median([
          float(r['T_proc_cpp_s']) for r in c_rows
          if int(r['n_cells']) == nc and int(r['threads']) == 1 and r['mode'] == 'forced_threshold_1'
        ])
        tn = statistics.median([
          float(r['T_proc_cpp_s']) for r in c_rows
          if int(r['n_cells']) == nc and int(r['threads']) == nt_plot and r['mode'] == 'forced_threshold_1'
        ])
        sn_forced.append(t1 / tn)
      lbl = f'OpenMP forzado ({nt_plot}T físicos)' if nt_plot == phys_cores else f'OpenMP forzado ({nt_plot}T)'
      ax1.plot(n_cells_list, sn_forced, marker=marker, color=color, linewidth=2.0, label=lbl)

    # Also plot auto_threshold=0 at max_t
    sn_auto = []
    for nc, _ in scales:
      t1 = statistics.median([
        float(r['T_proc_cpp_s']) for r in c_rows
        if int(r['n_cells']) == nc and int(r['threads']) == 1 and r['mode'] == 'forced_threshold_1'
      ])
      ta = statistics.median([
        float(r['T_proc_cpp_s']) for r in c_rows
        if int(r['n_cells']) == nc and int(r['threads']) == max_t and r['mode'] == 'auto_threshold_0'
      ])
      sn_auto.append(t1 / ta)
    ax1.plot(n_cells_list, sn_auto, marker='D', linestyle='--', color='black', linewidth=1.6,
             label=f'Producción umbral auto ({max_t}T)')
    ax1.axhline(1.0, color='#444444', linestyle=':', linewidth=1.3, label='Punto de cruce (S_N = 1.0)')
    ax1.set_xscale('log')
    ax1.set_xticks(n_cells_list)
    ax1.set_xticklabels([str(x) for x in n_cells_list], rotation=25)
    ax1.set_xlabel('Celdas térmicas (N_th, escala log)')
    ax1.set_ylabel('Speedup T_PROC S_N')
    ax1.set_title('Thermal: Punto de cruce espacial frente a ~15.000 barreras', fontsize=10.5, fontweight='bold')
    ax1.grid(True, which='both', linestyle='--', alpha=0.35)
    ax1.legend(loc='upper left', fontsize=8.5)

    # Panel B: Gustafson efficiency E_N across base..xlarge at phys_t and max_t
    sz_order = ['base', 'medium', 'large', 'xlarge']
    x_pos = np.arange(len(sz_order))
    series = [
      ('view', 'isotropic', 'View (proc)', '#2b7bba', 'o'),
      ('rad', 'isotropic', 'Rad iso (proc)', '#5cb85c', '^'),
      ('rad', 'anisotropic', 'Rad aniso (proc)', '#f0ad4e', 's'),
      ('thermal', 'isotropic', 'Thermal iso (proc)', '#d9534f', 'D'),
    ]
    for mod, sky, lbl, col, mk in series:
      xs, ys = [], []
      for i, sz in enumerate(sz_order):
        sub1 = [float(r['T_proc_cpp_s']) for r in s_rows if r['model'] == mod and r['sky_model'] == sky and r['size'] == sz and int(r['threads']) == 1]
        subn = [float(r['T_proc_cpp_s']) for r in s_rows if r['model'] == mod and r['sky_model'] == sky and r['size'] == sz and int(r['threads']) == max_t]
        if sub1 and subn:
          xs.append(i)
          ys.append((statistics.median(sub1) / statistics.median(subn)) / float(max_t) * 100.0)
      if xs:
        ax2.plot(xs, ys, marker=mk, color=col, linewidth=2.0, label=lbl)
    ax2.axhline(100.0, color='#777777', linestyle=':', linewidth=1.1, label='Eficiencia ideal (100%)')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(sz_order)
    ax2.set_xlabel('Tamaño del problema (--problem-size)')
    ax2.set_ylabel(f'Eficiencia paralela E_{max_t} (%) en T_PROC')
    ax2.set_title(f'Escalabilidad por Tamaño (Gustafson, {max_t} hilos)', fontsize=10.5, fontweight='bold')
    ax2.set_ylim(0, 110)
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(loc='lower right', fontsize=8.5)

    fig.suptitle(f'Cruce Espacial Térmico y Escalabilidad de Gustafson — {cpu_lbl}', fontsize=12.5, fontweight='bold')
    fig.tight_layout()
    p3 = PLOTS_DIR / 'b2_thermal_crossover_gustafson.png'
    fig.savefig(p3)
    plt.close(fig)
    generated.append(str(p3))

  # ── Plot 4: Stage Breakdown (1T vs 6T vs max_T) ──────────────────────────
  if STRONG_GUSTAFSON_CSV.exists():
    rows = _load_csv_rows(STRONG_GUSTAFSON_CSV)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=160)
    t_show = sorted({1, 6, phys_cores, max_t} & set(thread_sweep))

    # View large
    ax = axes[0]
    v_stages = [('stage1_s', 'Patches+Prepare'), ('stage2_s', 'Obstacles'), ('stage3_s', 'Ray Tracing'), ('stage4_s', 'VF+Weights'), ('T_pack_s', 'T_pack (Py<->C)')]
    bottom = np.zeros(len(t_show))
    x = np.arange(len(t_show))
    for key, lbl in v_stages:
      vals = np.array([
        statistics.median([float(r[key]) for r in rows if r['model'] == 'view' and r['size'] == 'large' and int(r['threads']) == nt])
        for nt in t_show
      ])
      ax.bar(x, vals, bottom=bottom, width=0.55, label=lbl)
      bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([f'{t}T' for t in t_show])
    ax.set_ylabel('Tiempo (s)')
    ax.set_title('View (large): Desglose + T_pack', fontsize=10.5, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax.legend(fontsize=8)

    # Rad anisotropic large
    ax = axes[1]
    r_stages = [('stage1_s', 'Beam'), ('stage2_s', 'Diffuse Perez'), ('stage3_s', 'Refl LU'), ('stage4_s', 'Refl Solve'), ('stage5_s', 'Epilogue'), ('T_pack_s', 'T_pack')]
    bottom = np.zeros(len(t_show))
    for key, lbl in r_stages:
      vals = np.array([
        statistics.median([float(r[key]) for r in rows if r['model'] == 'rad' and r['sky_model'] == 'anisotropic' and r['size'] == 'large' and int(r['threads']) == nt])
        for nt in t_show
      ])
      ax.bar(x, vals, bottom=bottom, width=0.55, label=lbl)
      bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([f'{t}T' for t in t_show])
    ax.set_ylabel('Tiempo (s)')
    ax.set_title('Rad Aniso (large): Desglose', fontsize=10.5, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax.legend(fontsize=8)

    # Thermal xlarge instrumented breakdown from payload
    ax = axes[2]
    th_bd_map = payload.get('exp3_strong_gustafson', {}).get('thermal', {}).get('isotropic', {}).get('xlarge', {}).get('threads', {})
    th_keys = [
      ('T_precompute_cpp_s', 'Precompute'),
      ('T_convolution_cpp_s', 'Convolution'),
      ('T_longwave_cpp_s', 'Longwave'),
      ('T_surface_balance_cpp_s', 'Surf Balance'),
      ('T_convergence_cpp_s', 'Convergence'),
    ]
    bottom = np.zeros(len(t_show))
    for key, lbl in th_keys:
      vals = []
      for nt in t_show:
        bd = th_bd_map.get(str(nt), {}).get('stage_breakdown_instrumented') or {}
        vals.append(float(bd.get(key, 0.0)))
      v_arr = np.array(vals)
      ax.bar(x, v_arr, bottom=bottom, width=0.55, label=lbl)
      bottom += v_arr
    ax.set_xticks(x)
    ax.set_xticklabels([f'{t}T' for t in t_show])
    ax.set_ylabel('Tiempo (s)')
    ax.set_title('Thermal Iso (xlarge): Desglose', fontsize=10.5, fontweight='bold')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax.legend(fontsize=8)

    fig.suptitle(f'Desglose de Subetapas y Cuellos de Botella (Amdahl) — {cpu_lbl}', fontsize=12.5, fontweight='bold')
    fig.tight_layout()
    p4 = PLOTS_DIR / 'b2_stage_breakdown_amdahl.png'
    fig.savefig(p4)
    plt.close(fig)
    generated.append(str(p4))

  print(f'Generated {len(generated)} plots in {PLOTS_DIR}')
  return generated


def main() -> None:
  parser = argparse.ArgumentParser(description='Block 2 OpenMP experiments and plots.')
  parser.add_argument('--reps', type=int, default=5, help='Number of repetitions after 1 warm-up (>=5).')
  parser.add_argument('--only-schedules', action='store_true')
  parser.add_argument('--only-crossover', action='store_true')
  parser.add_argument('--only-scaling', action='store_true')
  parser.add_argument('--plots-only', action='store_true')
  args = parser.parse_args()

  if args.reps < 5 and not args.plots_only:
    raise ValueError('Tema 4 methodology requires --reps >= 5.')

  cpu_model = _detect_cpu_model()
  ram_gib = _detect_total_ram_gib()
  thread_sweep = _detect_thread_sweep()
  phys_cores, logical_threads, topo_desc = _detect_topology()
  print(f'Host CPU: {cpu_model} ({topo_desc}) | RAM: {ram_gib:.2f} GiB | Thread sweep: {thread_sweep}')

  if OUTPUT_JSON.exists():
    payload = json.loads(OUTPUT_JSON.read_text(encoding='utf-8'))
  else:
    payload = {}

  payload['phase'] = 'B2_OpenMP_CPU_Study'
  payload['cpu_model'] = cpu_model
  payload['physical_cores'] = phys_cores
  payload['logical_threads'] = logical_threads
  payload['topology_description'] = topo_desc
  payload['ram_gib'] = round(ram_gib, 2)
  payload['thread_sweep'] = thread_sweep
  payload['warmup_runs'] = 1
  payload['n_repetitions'] = args.reps
  payload['openblas_num_threads_env'] = os.environ.get('OPENBLAS_NUM_THREADS', '')

  run_all = not (args.only_schedules or args.only_crossover or args.only_scaling or args.plots_only)

  if run_all or args.only_schedules:
    payload['exp1_view_schedules'] = run_exp1_view_schedules(thread_sweep, args.reps, phys_cores)
  elif 'exp1_view_schedules' not in payload and VIEW_SCHED_CSV.exists():
    payload['exp1_view_schedules'] = _rebuild_exp1_from_csv(thread_sweep, phys_cores)

  if run_all or args.only_crossover:
    payload['exp2_thermal_crossover'] = run_exp2_thermal_crossover(thread_sweep, args.reps)
  elif 'exp2_thermal_crossover' not in payload and THERMAL_CROSS_CSV.exists():
    payload['exp2_thermal_crossover'] = _rebuild_exp2_from_csv(thread_sweep)

  if run_all or args.only_scaling:
    payload['exp3_strong_gustafson'] = run_exp3_strong_and_gustafson(
      thread_sweep, args.reps, ram_gib, cpu_model, phys_cores, payload
    )

  payload['plots'] = generate_plots(payload)

  OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'\nSaved Block 2 OpenMP benchmark summary -> {OUTPUT_JSON}')


if __name__ == '__main__':
  main()
