"""Block 3 hybrid MPI + OpenMP statistical benchmarking and plots.

Complies with `benchmark-methodology` (Tema 4):
- 1 discarded warm-up (with 19/19 validation on rank 0) + N >= 5 repetitions.
- Strict separation of T_pack_in, T_PROC (View + Rad + Thermal C++ compute),
  T_COM (MPI collectives/point-to-point sync), and T_unpack_out.
- Strict separation of single-core language gain G_lang = T_Python / T_1R_1T
  (ONLY when cached T_Python matches the exact local cpu_model), intra-node
  OpenMP speedup S_core = T_1R_1T / T_1R_OMP, and inter-node hybrid speedup
  S_nodes = T_1R_OMP / T_Rnodes_MPI_OMP with efficiency E_nodes = S_nodes / R.
- Supports `--hostfile PATH` for the 4-node lab cluster (4 x i5-14400F WSL2)
  and `--quick-dry-run` outputting exclusively to benchmarks/results/beta_pc_casa/.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / 'benchmarks' / 'results'
PLOTS_DIR = RESULTS_DIR / 'plots'
BETA_RESULTS_DIR = RESULTS_DIR / 'beta_pc_casa'
BETA_PLOTS_DIR = BETA_RESULTS_DIR / 'plots'

B2_RESULTS_JSON = RESULTS_DIR / 'b2_openmp_cpu_results.json'
B1_RAD_PY_JSON = RESULTS_DIR / 'b1_rad_profile_python.json'
B1_TH_PY_JSON = RESULTS_DIR / 'b1_thermal_profile_python.json'

JSON_SENTINEL = '__B3_JSON__:'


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


def _collect_cells(district) -> list:
  cells = []
  for surf in district.urban_surfaces:
    cells.extend(surf.cells or [])
  return cells


def _clear_view_and_rad(district, cells: list) -> None:
  district.patches_data = None
  district.urban_surfaces_view_factors = None
  if hasattr(district, '_hipatia_flat_view'):
    delattr(district, '_hipatia_flat_view')
  for c in cells:
    c.viewed_surfaces = None
    c.transmissivity_patches = None
    c.weights_sky_patches = None
    c.beam_irradiance.clear()
    c.diffuse_irradiance.clear()
    c.reflected_irradiance.clear()
    c.global_irradiance.clear()
    c.unoccluded_beam_irradiance = None
    c.unoccluded_diffuse_irradiance = None
    c.unoccluded_reflected_irradiance = None
    c.radiation_metrics = {}


def _stats(vals: list[float]) -> dict[str, float]:
  if not vals:
    return {'median_s': 0.0, 'mean_s': 0.0, 'q1_s': 0.0, 'q3_s': 0.0, 'iqr_s': 0.0, 'min_s': 0.0, 'max_s': 0.0}
  s = sorted(float(v) for v in vals)
  q1 = float(np.percentile(s, 25))
  q3 = float(np.percentile(s, 75))
  return {
    'median_s': round(float(statistics.median(s)), 6),
    'mean_s': round(float(statistics.mean(s)), 6),
    'q1_s': round(q1, 6),
    'q3_s': round(q3, 6),
    'iqr_s': round(q3 - q1, 6),
    'min_s': round(s[0], 6),
    'max_s': round(s[-1], 6),
  }


def _load_matching_python_baselines(local_cpu_model: str) -> dict[tuple[str, str], dict[str, float]]:
  """Load cached T_Python baselines strictly when cpu_model matches local CPU."""
  view_py: dict[str, float] = {}
  rad_py: dict[tuple[str, str], float] = {}
  th_py: dict[tuple[str, str], float] = {}

  if B2_RESULTS_JSON.exists():
    try:
      data = json.loads(B2_RESULTS_JSON.read_text(encoding='utf-8'))
      if data.get('cpu_model') == local_cpu_model:
        lp = data.get('exp3_strong_gustafson', {}).get('local_python_same_cpu_s', {})
        for sz, val in lp.get('view', {}).items():
          view_py[sz] = float(val)
        for sz, skies in lp.get('rad', {}).items():
          for sky, val in skies.items():
            rad_py[(sz, sky)] = float(val)
        for sky, sizes in lp.get('thermal', {}).items():
          for sz, val in sizes.items():
            th_py[(sz, sky)] = float(val)
    except Exception:
      pass

  if B1_RAD_PY_JSON.exists():
    try:
      data = json.loads(B1_RAD_PY_JSON.read_text(encoding='utf-8'))
      if data.get('cpu_model') == local_cpu_model:
        for sz, skies in data.get('sizes', {}).items():
          for sky, entry in skies.items():
            if (sz, sky) not in rad_py:
              tot = entry.get('summary_verbose_false', {}).get('total', {}).get('median_s')
              if tot is not None:
                rad_py[(sz, sky)] = float(tot)
    except Exception:
      pass

  if B1_TH_PY_JSON.exists():
    try:
      data = json.loads(B1_TH_PY_JSON.read_text(encoding='utf-8'))
      if data.get('cpu_model') == local_cpu_model:
        for sz, skies in data.get('sizes', {}).items():
          for sky, entry in skies.items():
            if (sz, sky) not in th_py:
              tot = entry.get('total', {}).get('median_s')
              if tot is not None:
                th_py[(sz, sky)] = float(tot)
    except Exception:
      pass

  combined: dict[tuple[str, str], dict[str, float]] = {}
  for sz, v_s in view_py.items():
    for sky in ('isotropic', 'anisotropic'):
      if (sz, sky) in rad_py and (sz, sky) in th_py:
        r_s = rad_py[(sz, sky)]
        t_s = th_py[(sz, sky)]
        combined[(sz, sky)] = {
          'view_s': round(v_s, 6),
          'rad_s': round(r_s, 6),
          'thermal_s': round(t_s, 6),
          'total_s': round(v_s + r_s + t_s, 6),
        }
  return combined


def _output_paths(quick_dry_run: bool) -> dict[str, Path]:
  if quick_dry_run:
    out_dir = BETA_RESULTS_DIR
    plots_dir = BETA_PLOTS_DIR
    suffix = '_beta_casa'
  else:
    out_dir = RESULTS_DIR
    plots_dir = PLOTS_DIR
    suffix = ''
  out_dir.mkdir(parents=True, exist_ok=True)
  plots_dir.mkdir(parents=True, exist_ok=True)
  return {
    'out_dir': out_dir,
    'plots_dir': plots_dir,
    'csv': out_dir / f'b3_mpi_raw{suffix}.csv',
    'json': out_dir / f'b3_mpi_results{suffix}.json',
    'plot_strong': plots_dir / f'b3_mpi_strong_scaling_boxplots{suffix}.png',
    'plot_breakdown': plots_dir / f'b3_mpi_tproc_vs_tcom_breakdown{suffix}.png',
    'plot_gustafson': plots_dir / f'b3_mpi_gustafson_scaled_efficiency{suffix}.png',
  }


CSV_FIELDS = [
  'config_key',
  'mode_label',
  'problem_size',
  'sky_model',
  'strategy',
  'mpi_ranks',
  'local_size',
  'omp_threads_per_rank',
  'phys_cores_per_rank',
  'rep_idx',
  'T_execute_models_s',
  'view_T_pack_in_s',
  'view_T_proc_cpp_s',
  'view_T_comm_mpi_s',
  'view_T_unpack_out_s',
  'rad_T_pack_in_s',
  'rad_T_proc_cpp_s',
  'rad_T_comm_mpi_s',
  'rad_T_unpack_out_s',
  'thermal_T_pack_in_s',
  'thermal_T_proc_cpp_s',
  'thermal_T_comm_mpi_s',
  'thermal_T_unpack_out_s',
  'T_pack_in_sum_s',
  'T_proc_sum_s',
  'T_comm_sum_s',
  'T_unpack_out_sum_s',
  'warmup_checks_passed',
  'warmup_checks_total',
  'hostfile_used',
]


def _run_worker_single_run(args: argparse.Namespace) -> int:
  """Executed inside `mpirun` across all participating MPI ranks."""
  from practice.infrastructure.input_loader import load_practice_inputs
  from practice.infrastructure.validation import validate_results
  from practice.student import execution, geometry_model

  os.environ['HIPATIA_MPI_BENCHMARK'] = '1'
  os.environ['HIPATIA_MPI_STRATEGY'] = args.strategy

  inputs_raw = load_practice_inputs(sky_model=args.sky, problem_size=args.size)
  gr_raw = inputs_raw.geometry_radiation
  gr_bench = replace(
    gr_raw,
    geometry=replace(gr_raw.geometry, verbose=False, save_outputs=False),
    radiation=replace(gr_raw.radiation, verbose=False, save_outputs=False),
  )
  inputs = replace(inputs_raw, geometry_radiation=gr_bench)
  cells = _collect_cells(inputs.geometry_radiation.district)

  warmup_passed = 0
  warmup_total = 19
  rows: list[dict[str, object]] = []
  world_rank = 0

  try:
    lib = geometry_model._get_lib()
    for w_idx in range(args.warmups):
      _clear_view_and_rad(inputs.geometry_radiation.district, cells)
      res = execution.execute_models(inputs)
      tinfo = dict(execution.LAST_MPI_TIMINGS)
      world_rank = int(tinfo.get('world_rank', 0))
      if world_rank == 0 and w_idx == 0 and not args.skip_validate:
        val = validate_results(res, sky_model=args.sky, problem_size=args.size)
        warmup_total = len(val.checks)
        warmup_passed = sum(1 for c in val.checks if c.passed)
        if not val.passed or warmup_passed != 19:
          failed = [c.name for c in val.checks if not c.passed]
          raise RuntimeError(f'Warm-up validation failed ({warmup_passed}/{warmup_total}): {failed}')
      del res
      gc.collect()

    lib.hipatia_mpi_barrier()

    for rep_idx in range(args.repeats):
      _clear_view_and_rad(inputs.geometry_radiation.district, cells)
      res = execution.execute_models(inputs)
      tinfo = dict(execution.LAST_MPI_TIMINGS)
      world_rank = int(tinfo.get('world_rank', 0))
      if world_rank == 0:
        v = tinfo.get('view', {})
        r = tinfo.get('rad', {})
        th = tinfo.get('thermal', {})
        v_pack = float(v.get('T_pack_in_s', 0.0))
        v_proc = float(v.get('T_proc_cpp_s', 0.0))
        v_comm = float(v.get('T_comm_mpi_s', 0.0))
        v_unp = float(v.get('T_unpack_out_s', 0.0))
        r_pack = float(r.get('T_pack_in_s', 0.0))
        r_proc = float(r.get('T_proc_cpp_s', 0.0))
        r_comm = float(r.get('T_comm_mpi_s', 0.0))
        r_unp = float(r.get('T_unpack_out_s', 0.0))
        t_pack = float(th.get('T_pack_in_s', 0.0))
        t_proc = float(th.get('T_proc_cpp_s', 0.0))
        t_comm = float(th.get('T_comm_mpi_s', 0.0))
        t_unp = float(th.get('T_unpack_out_s', 0.0))

        rows.append({
          'config_key': args.config_key,
          'mode_label': args.mode_label,
          'problem_size': args.size,
          'sky_model': args.sky,
          'strategy': str(tinfo.get('strategy', args.strategy)),
          'mpi_ranks': int(tinfo.get('world_size', 1)),
          'local_size': int(tinfo.get('local_size', 1)),
          'omp_threads_per_rank': int(tinfo.get('omp_threads_per_rank', int(os.environ.get('OMP_NUM_THREADS', '0') or 0))),
          'phys_cores_per_rank': int(tinfo.get('phys_cores_per_rank', 0)),
          'rep_idx': rep_idx,
          'T_execute_models_s': round(float(tinfo.get('T_execute_models_s', 0.0)), 6),
          'view_T_pack_in_s': round(v_pack, 6),
          'view_T_proc_cpp_s': round(v_proc, 6),
          'view_T_comm_mpi_s': round(v_comm, 6),
          'view_T_unpack_out_s': round(v_unp, 6),
          'rad_T_pack_in_s': round(r_pack, 6),
          'rad_T_proc_cpp_s': round(r_proc, 6),
          'rad_T_comm_mpi_s': round(r_comm, 6),
          'rad_T_unpack_out_s': round(r_unp, 6),
          'thermal_T_pack_in_s': round(t_pack, 6),
          'thermal_T_proc_cpp_s': round(t_proc, 6),
          'thermal_T_comm_mpi_s': round(t_comm, 6),
          'thermal_T_unpack_out_s': round(t_unp, 6),
          'T_pack_in_sum_s': round(v_pack + r_pack + t_pack, 6),
          'T_proc_sum_s': round(v_proc + r_proc + t_proc, 6),
          'T_comm_sum_s': round(v_comm + r_comm + t_comm, 6),
          'T_unpack_out_sum_s': round(v_unp + r_unp + t_unp, 6),
          'warmup_checks_passed': warmup_passed,
          'warmup_checks_total': warmup_total,
          'hostfile_used': int(bool(args.hostfile_flag)),
        })
      del res
      gc.collect()

    lib.hipatia_mpi_barrier()
    if world_rank == 0:
      payload = {
        'config_key': args.config_key,
        'mode_label': args.mode_label,
        'rows': rows,
      }
      print(JSON_SENTINEL + json.dumps(payload), flush=True)
    return 0
  except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    execution._MPI_ABORTED = True
    try:
      geometry_model._get_lib().hipatia_mpi_abort(1)
    except Exception:
      pass
    return 1


def _build_configs(args: argparse.Namespace, ram_gib: float) -> tuple[list[dict[str, object]], list[str]]:
  skipped_notes: list[str] = []
  sizes = [s.strip() for s in args.sizes.split(',') if s.strip()]
  skies = [s.strip() for s in args.skies.split(',') if s.strip()]
  ranks = [int(r.strip()) for r in args.ranks.split(',') if r.strip()]
  strategies = [s.strip() for s in args.strategies.split(',') if s.strip()]

  filtered_sizes: list[str] = []
  for sz in sizes:
    if sz == 'xlarge' and ram_gib < 14.0 and not args.force_xlarge:
      msg = f'Skipped View+Rad xlarge (RAM={ram_gib:.2f} GiB < 14.0 GiB guard; pass --force-xlarge to override).'
      print(f'[RAM GUARD] {msg}')
      skipped_notes.append(msg)
      continue
    filtered_sizes.append(sz)

  configs: list[dict[str, object]] = []
  for sz in filtered_sizes:
    for sky in skies:
      if 1 in ranks:
        configs.append({
          'config_key': f'{sz}|{sky}|1R_1T|single_process_omp',
          'mode_label': '1R_1T',
          'size': sz,
          'sky': sky,
          'strategy': 'pipelined',
          'mpi_ranks': 1,
          'omp_env': '1',
        })
        configs.append({
          'config_key': f'{sz}|{sky}|1R_OMP|single_process_omp',
          'mode_label': '1R_OMP',
          'size': sz,
          'sky': sky,
          'strategy': 'pipelined',
          'mpi_ranks': 1,
          'omp_env': '',
        })
      for r in ranks:
        if r <= 1:
          continue
        for strat in strategies:
          configs.append({
            'config_key': f'{sz}|{sky}|{r}R|{strat}',
            'mode_label': f'{r}R_{strat}',
            'size': sz,
            'sky': sky,
            'strategy': strat,
            'mpi_ranks': r,
            'omp_env': '',
          })
  return configs, skipped_notes


def _append_rows_csv(csv_path: Path, rows: list[dict[str, object]]) -> None:
  write_header = not csv_path.exists() or csv_path.stat().st_size == 0
  with open(csv_path, 'a', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    if write_header:
      writer.writeheader()
    for row in rows:
      writer.writerow({k: row.get(k, '') for k in CSV_FIELDS})


def _load_raw_csv(csv_path: Path) -> list[dict[str, object]]:
  if not csv_path.exists():
    return []
  int_cols = {'mpi_ranks', 'local_size', 'omp_threads_per_rank', 'phys_cores_per_rank', 'rep_idx', 'warmup_checks_passed', 'warmup_checks_total', 'hostfile_used'}
  float_cols = set(CSV_FIELDS) - int_cols - {'config_key', 'mode_label', 'problem_size', 'sky_model', 'strategy'}
  out: list[dict[str, object]] = []
  with open(csv_path, 'r', encoding='utf-8') as f:
    for row in csv.DictReader(f):
      parsed: dict[str, object] = {}
      for k, v in row.items():
        if k in int_cols:
          parsed[k] = int(float(v)) if v not in ('', None) else 0
        elif k in float_cols:
          parsed[k] = float(v) if v not in ('', None) else 0.0
        else:
          parsed[k] = v
      out.append(parsed)
  return out


def _aggregate_results(
    rows: list[dict[str, object]],
    cpu_model: str,
    ram_gib: float,
    hostfile: str | None,
    warmups: int,
    repeats: int,
    quick_dry_run: bool,
    skipped_notes: list[str],
    py_baselines: dict[tuple[str, str], dict[str, float]],
) -> dict[str, object]:
  grouped: dict[str, list[dict[str, object]]] = {}
  for r in rows:
    grouped.setdefault(str(r['config_key']), []).append(r)

  entries: dict[str, dict[str, object]] = {}
  for key, grp in grouped.items():
    g0 = grp[0]
    sz = str(g0['problem_size'])
    sky = str(g0['sky_model'])
    ranks = int(g0['mpi_ranks'])
    mode_label = str(g0['mode_label'])
    strategy = str(g0['strategy'])
    entries[key] = {
      'config_key': key,
      'mode_label': mode_label,
      'problem_size': sz,
      'sky_model': sky,
      'strategy': strategy,
      'mpi_ranks': ranks,
      'local_size': int(g0['local_size']),
      'omp_threads_per_rank': int(g0['omp_threads_per_rank']),
      'phys_cores_per_rank': int(g0['phys_cores_per_rank']),
      'n_reps': len(grp),
      'warmup_checks_passed': int(g0['warmup_checks_passed']),
      'warmup_checks_total': int(g0['warmup_checks_total']),
      'raw_T_execute_models_s': [float(x['T_execute_models_s']) for x in grp],
      'T_execute_models_s': _stats([float(x['T_execute_models_s']) for x in grp]),
      'T_pack_in_sum_s': _stats([float(x['T_pack_in_sum_s']) for x in grp]),
      'T_proc_sum_s': _stats([float(x['T_proc_sum_s']) for x in grp]),
      'T_comm_sum_s': _stats([float(x['T_comm_sum_s']) for x in grp]),
      'T_unpack_out_sum_s': _stats([float(x['T_unpack_out_sum_s']) for x in grp]),
      'view_T_proc_cpp_s': _stats([float(x['view_T_proc_cpp_s']) for x in grp]),
      'rad_T_proc_cpp_s': _stats([float(x['rad_T_proc_cpp_s']) for x in grp]),
      'thermal_T_proc_cpp_s': _stats([float(x['thermal_T_proc_cpp_s']) for x in grp]),
      'G_lang_vs_T_Py_same_cpu': None,
      'S_core_vs_1R_1T': None,
      'S_nodes_vs_1R_OMP': None,
      'E_nodes': None,
      'comm_pct_of_exec': None,
    }

  # Compute G_lang, S_core, S_nodes, E_nodes, % T_COM
  for key, ent in entries.items():
    sz = str(ent['problem_size'])
    sky = str(ent['sky_model'])
    ranks = int(ent['mpi_ranks'])
    t_med = float(ent['T_execute_models_s']['median_s'])
    t_comm_med = float(ent['T_comm_sum_s']['median_s'])
    if t_med > 0.0:
      ent['comm_pct_of_exec'] = round(100.0 * t_comm_med / t_med, 2)

    k_1t = f'{sz}|{sky}|1R_1T|single_process_omp'
    k_omp = f'{sz}|{sky}|1R_OMP|single_process_omp'
    t_1t = float(entries[k_1t]['T_execute_models_s']['median_s']) if k_1t in entries else None
    t_omp = float(entries[k_omp]['T_execute_models_s']['median_s']) if k_omp in entries else None

    py_b = py_baselines.get((sz, sky))
    if py_b and t_1t and t_1t > 0.0 and ent['mode_label'] == '1R_1T':
      ent['G_lang_vs_T_Py_same_cpu'] = round(py_b['total_s'] / t_1t, 4)

    if t_1t and t_med > 0.0:
      ent['S_core_vs_1R_1T'] = round(t_1t / t_med, 4)
    if t_omp and t_med > 0.0:
      s_nodes = t_omp / t_med
      ent['S_nodes_vs_1R_OMP'] = round(s_nodes, 4)
      ent['E_nodes'] = round(s_nodes / float(ranks), 4)

  return {
    'phase': 'B3_MPI_OpenMP_beta_pc_casa' if quick_dry_run else 'B3_MPI_OpenMP_official',
    'cpu_model': cpu_model,
    'ram_gib': round(ram_gib, 2),
    'hostfile': str(hostfile) if hostfile else None,
    'warmup_runs': warmups,
    'n_repetitions': repeats,
    'openblas_num_threads_env': os.environ.get('OPENBLAS_NUM_THREADS', '1'),
    'skipped_notes': skipped_notes,
    'python_baselines_matched_same_cpu': {f'{sz}|{sky}': v for (sz, sky), v in py_baselines.items()},
    'configs': entries,
  }


def _generate_plots(summary: dict[str, object], paths: dict[str, Path], quick_dry_run: bool) -> list[str]:
  configs: dict[str, dict[str, object]] = summary.get('configs', {})  # type: ignore[assignment]
  if not configs:
    print('[PLOTS] No configs available to plot.')
    return []

  tag = ' (BETA PC-Casa)' if quick_dry_run else ' (MPI + OpenMP)'
  sizes_order = ['base', 'medium', 'large', 'xlarge']
  present_sizes = [s for s in sizes_order if any(c['problem_size'] == s for c in configs.values())]
  present_skies = sorted({str(c['sky_model']) for c in configs.values()})
  sky_sel = 'anisotropic' if 'anisotropic' in present_skies else present_skies[0]
  size_sel = present_sizes[-1]

  # 1. Strong scaling boxplots + S_nodes curves (pipelined vs dag_split)
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
  sub = [c for c in configs.values() if c['problem_size'] == size_sel and c['sky_model'] == sky_sel]
  rank_order = sorted({int(c['mpi_ranks']) for c in sub})
  box_labels: list[str] = []
  box_data: list[list[float]] = []
  box_colors: list[str] = []
  for c in sorted(sub, key=lambda x: (int(x['mpi_ranks']), 0 if x['mode_label'] == '1R_1T' else (1 if x['mode_label'] == '1R_OMP' else (2 if x['strategy'] == 'pipelined' else 3)))):
    lbl = str(c['mode_label']).replace('_pipelined', '\npipelined').replace('_dag_split', '\ndag_split').replace('1R_1T', '1R\n(1T)').replace('1R_OMP', '1R\n(OMP)')
    box_labels.append(lbl)
    box_data.append([float(v) for v in c['raw_T_execute_models_s']])  # type: ignore[union-attr]
    if c['mode_label'] == '1R_1T':
      box_colors.append('#8c8c8c')
    elif c['mode_label'] == '1R_OMP':
      box_colors.append('#2b6cb0')
    elif c['strategy'] == 'pipelined':
      box_colors.append('#2f855a')
    else:
      box_colors.append('#dd6b20')

  bp = ax1.boxplot(box_data, tick_labels=box_labels, patch_artist=True, showfliers=True)
  for patch, col in zip(bp['boxes'], box_colors):
    patch.set_facecolor(col)
    patch.set_alpha(0.75)
  ax1.set_title(f'T_execute_models ({size_sel} / {sky_sel}){tag}')
  ax1.set_ylabel('Tiempo wall (s)')
  ax1.grid(axis='y', alpha=0.3)

  for strat, col, mrk in (('pipelined', '#2f855a', 'o'), ('dag_split', '#dd6b20', 's')):
    xs, ys = [], []
    base_1omp = [c for c in sub if c['mode_label'] == '1R_OMP']
    if base_1omp:
      xs.append(1)
      ys.append(1.0)
    for c in sorted(sub, key=lambda x: int(x['mpi_ranks'])):
      if int(c['mpi_ranks']) > 1 and c['strategy'] == strat and c['S_nodes_vs_1R_OMP'] is not None:
        xs.append(int(c['mpi_ranks']))
        ys.append(float(c['S_nodes_vs_1R_OMP']))
    if xs:
      ax2.plot(xs, ys, marker=mrk, color=col, linewidth=2, label=strat)
  if len(rank_order) > 1:
    ax2.plot(rank_order, rank_order, linestyle='--', color='#a0aec0', label='Ideal lineal')
  ax2.set_title(f'Speedup híbrido S_nodes vs 1R_OMP ({size_sel} / {sky_sel})')
  ax2.set_xlabel('Rangos MPI (R)')
  ax2.set_ylabel('S_nodes = T_1R_OMP / T_R')
  ax2.set_xticks(rank_order)
  ax2.grid(alpha=0.3)
  ax2.legend()
  fig.tight_layout()
  fig.savefig(paths['plot_strong'], dpi=140)
  plt.close(fig)

  # 2. T_pack vs T_PROC (View+Rad+Thermal) vs T_COM vs T_unpack stacked bars
  fig, ax = plt.subplots(figsize=(11, 5.2))
  ordered = sorted(sub, key=lambda x: (int(x['mpi_ranks']), 0 if x['mode_label'] == '1R_1T' else (1 if x['mode_label'] == '1R_OMP' else (2 if x['strategy'] == 'pipelined' else 3))))
  x = np.arange(len(ordered))
  labels = [str(c['mode_label']).replace('_', '\n') for c in ordered]
  v_pack = np.array([float(c['T_pack_in_sum_s']['median_s']) for c in ordered])
  p_view = np.array([float(c['view_T_proc_cpp_s']['median_s']) for c in ordered])
  p_rad = np.array([float(c['rad_T_proc_cpp_s']['median_s']) for c in ordered])
  p_th = np.array([float(c['thermal_T_proc_cpp_s']['median_s']) for c in ordered])
  t_com = np.array([float(c['T_comm_sum_s']['median_s']) for c in ordered])
  t_unp = np.array([float(c['T_unpack_out_sum_s']['median_s']) for c in ordered])

  bottom = np.zeros(len(ordered))
  for arr, lbl, col in (
    (v_pack, 'T_pack_in', '#718096'),
    (p_view, 'T_PROC View', '#3182ce'),
    (p_rad, 'T_PROC Rad', '#805ad5'),
    (p_th, 'T_PROC Thermal', '#d69e2e'),
    (t_com, 'T_COM MPI', '#e53e3e'),
    (t_unp, 'T_unpack_out', '#4a5568'),
  ):
    ax.bar(x, arr, bottom=bottom, label=lbl, color=col, width=0.62)
    bottom += arr
  ax.set_xticks(x)
  ax.set_xticklabels(labels)
  ax.set_ylabel('Suma de medianas por fase (s)')
  ax.set_title(f'Desglose T_pack / T_PROC / T_COM / T_unpack ({size_sel} / {sky_sel}){tag}')
  ax.grid(axis='y', alpha=0.3)
  ax.legend(ncol=3, fontsize=9)
  fig.tight_layout()
  fig.savefig(paths['plot_breakdown'], dpi=140)
  plt.close(fig)

  # 3. Gustafson scaled efficiency + % T_COM across sizes
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
  x_sz = np.arange(len(present_sizes))
  max_r = max((int(c['mpi_ranks']) for c in configs.values() if int(c['mpi_ranks']) > 1), default=1)
  for strat, col, mrk in (('pipelined', '#2f855a', 'o'), ('dag_split', '#dd6b20', 's')):
    eff_vals, com_vals = [], []
    valid_x = []
    for i, sz in enumerate(present_sizes):
      matches = [
        c for c in configs.values()
        if c['problem_size'] == sz and c['sky_model'] == sky_sel and c['strategy'] == strat and int(c['mpi_ranks']) == max_r
      ]
      if matches:
        c0 = matches[0]
        if c0['E_nodes'] is not None:
          valid_x.append(i)
          eff_vals.append(float(c0['E_nodes']))
          com_vals.append(float(c0['comm_pct_of_exec'] or 0.0))
    if valid_x:
      ax1.plot(valid_x, eff_vals, marker=mrk, color=col, linewidth=2, label=f'{strat} (R={max_r})')
      ax2.plot(valid_x, com_vals, marker=mrk, color=col, linewidth=2, label=f'{strat} (R={max_r})')

  ax1.set_xticks(x_sz)
  ax1.set_xticklabels(present_sizes)
  ax1.set_ylabel('Eficiencia E_nodes = S_nodes / R')
  ax1.set_title(f'Eficiencia escalada (Gustafson, {sky_sel}){tag}')
  ax1.set_ylim(0.0, 1.15)
  ax1.grid(alpha=0.3)
  ax1.legend()

  ax2.set_xticks(x_sz)
  ax2.set_xticklabels(present_sizes)
  ax2.set_ylabel('% T_COM / T_execute_models')
  ax2.set_title(f'Peso relativo de comunicación MPI ({sky_sel}){tag}')
  ax2.grid(alpha=0.3)
  ax2.legend()
  fig.tight_layout()
  fig.savefig(paths['plot_gustafson'], dpi=140)
  plt.close(fig)

  return [str(paths['plot_strong']), str(paths['plot_breakdown']), str(paths['plot_gustafson'])]


def _run_orchestrator(args: argparse.Namespace) -> int:
  if args.quick_dry_run:
    args.sizes = 'base'
    args.skies = 'anisotropic'
    args.ranks = '1,2,3'
    args.strategies = 'pipelined,dag_split'
    args.warmups = 1
    args.repeats = 2

  paths = _output_paths(args.quick_dry_run)
  cpu_model = _detect_cpu_model()
  ram_gib = _detect_total_ram_gib()
  py_baselines = _load_matching_python_baselines(cpu_model)

  if args.only_plots:
    if not paths['json'].exists():
      print(f'ERROR: No existing JSON at {paths["json"]} for --only-plots.', file=sys.stderr)
      return 1
    summary = json.loads(paths['json'].read_text(encoding='utf-8'))
    plot_files = _generate_plots(summary, paths, args.quick_dry_run)
    print(f'[OK] Plots regenerated: {plot_files}')
    return 0

  configs, skipped_notes = _build_configs(args, ram_gib)
  if not configs:
    print('ERROR: No benchmark configurations selected.', file=sys.stderr)
    return 1

  completed_keys: set[str] = set()
  if args.resume and paths['csv'].exists():
    existing = _load_raw_csv(paths['csv'])
    counts: dict[str, int] = {}
    for row in existing:
      k = str(row['config_key'])
      counts[k] = counts.get(k, 0) + 1
    completed_keys = {k for k, cnt in counts.items() if cnt >= args.repeats}
    print(f'[RESUME] Found {len(completed_keys)} completed configs in {paths["csv"]}')
  elif paths['csv'].exists():
    paths['csv'].unlink()

  print(f'=== Hipatia B3 MPI + OpenMP Benchmark ===')
  print(f'CPU: {cpu_model} | RAM: {ram_gib:.2f} GiB | Output: {paths["out_dir"]}')
  print(f'Matched same-CPU T_Python baselines: {len(py_baselines)}')
  if args.hostfile:
    print(f'Hostfile: {args.hostfile} (--map-by ppr:1:node)')
  print(f'Configs queued: {len(configs)} (warmups={args.warmups}, repeats={args.repeats})')

  for idx, cfg in enumerate(configs, start=1):
    key = str(cfg['config_key'])
    if key in completed_keys:
      print(f'[{idx}/{len(configs)}] SKIP (already complete): {key}')
      continue

    ranks = int(cfg['mpi_ranks'])
    cmd = ['mpirun', '-np', str(ranks)]
    if args.hostfile:
      cmd.extend(['--hostfile', str(args.hostfile), '--map-by', 'ppr:1:node'])
    if args.if_include:
      cmd.extend([
        '--mca', 'btl_tcp_if_include', str(args.if_include),
        '--prtemca', 'oob_tcp_if_include', str(args.if_include),
      ])
    if args.ssh_port:
      cmd.extend(['--prtemca', 'plm_ssh_args', f'-p {int(args.ssh_port)}'])
    cmd.extend([
      sys.executable,
      str(Path(__file__).resolve()),
      '--worker-single-run',
      '--size', str(cfg['size']),
      '--sky', str(cfg['sky']),
      '--strategy', str(cfg['strategy']),
      '--warmups', str(args.warmups),
      '--repeats', str(args.repeats),
      '--config-key', key,
      '--mode-label', str(cfg['mode_label']),
    ])
    if args.hostfile:
      cmd.append('--hostfile-flag')
    if args.skip_validate:
      cmd.append('--skip-validate')

    env = os.environ.copy()
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['HIPATIA_MPI_BENCHMARK'] = '1'
    env['HIPATIA_MPI_STRATEGY'] = str(cfg['strategy'])
    if cfg['omp_env']:
      env['OMP_NUM_THREADS'] = str(cfg['omp_env'])
    else:
      env.pop('OMP_NUM_THREADS', None)

    print(f'[{idx}/{len(configs)}] RUN {key} (cmd: mpirun -np {ranks} ...)', flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
      print(f'ERROR running {key} (rc={proc.returncode}, elapsed={elapsed:.1f}s)', file=sys.stderr)
      print('--- STDOUT (tail) ---\n' + '\n'.join(proc.stdout.splitlines()[-30:]), file=sys.stderr)
      print('--- STDERR (tail) ---\n' + '\n'.join(proc.stderr.splitlines()[-30:]), file=sys.stderr)
      return 1

    payload_line = None
    for line in proc.stdout.splitlines():
      if line.startswith(JSON_SENTINEL):
        payload_line = line[len(JSON_SENTINEL):]
    if payload_line is None:
      print(f'ERROR: Missing {JSON_SENTINEL} payload from {key}', file=sys.stderr)
      print('--- STDOUT (tail) ---\n' + '\n'.join(proc.stdout.splitlines()[-30:]), file=sys.stderr)
      print('--- STDERR (tail) ---\n' + '\n'.join(proc.stderr.splitlines()[-30:]), file=sys.stderr)
      return 1

    payload = json.loads(payload_line)
    rows = payload.get('rows', [])
    _append_rows_csv(paths['csv'], rows)
    med_exec = statistics.median(float(r['T_execute_models_s']) for r in rows) if rows else 0.0
    print(f'    -> OK ({elapsed:.1f}s wall, median T_exec={med_exec:.4f}s, checks={rows[0]["warmup_checks_passed"]}/{rows[0]["warmup_checks_total"]})')

  all_rows = _load_raw_csv(paths['csv'])
  summary = _aggregate_results(
    all_rows,
    cpu_model=cpu_model,
    ram_gib=ram_gib,
    hostfile=args.hostfile,
    warmups=args.warmups,
    repeats=args.repeats,
    quick_dry_run=args.quick_dry_run,
    skipped_notes=skipped_notes,
    py_baselines=py_baselines,
  )
  plot_files = _generate_plots(summary, paths, args.quick_dry_run)
  summary['plots'] = plot_files
  paths['json'].write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
  print(f'\n[DONE] CSV:   {paths["csv"]}')
  print(f'[DONE] JSON:  {paths["json"]}')
  for pf in plot_files:
    print(f'[DONE] PLOT:  {pf}')
  return 0


def _parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description='Block 3 MPI + OpenMP benchmark suite for Hipatia.')
  p.add_argument('--hostfile', type=str, default=None, help='MPI hostfile for multinode runs (adds --map-by ppr:1:node).')
  p.add_argument('--if-include', type=str, default=None, help='Network interface or CIDR for OpenMPI 5 (passes --mca btl_tcp_if_include and --prtemca oob_tcp_if_include).')
  p.add_argument('--ssh-port', type=int, default=None, help='Custom SSH port for remote prted launch (passes --prtemca plm_ssh_args "-p PORT").')
  p.add_argument('--ranks', type=str, default='1,2,3,4', help='Comma-separated MPI rank counts.')
  p.add_argument('--sizes', type=str, default='base,medium,large,xlarge', help='Comma-separated problem sizes.')
  p.add_argument('--skies', type=str, default='isotropic,anisotropic', help='Comma-separated sky models.')
  p.add_argument('--strategies', type=str, default='pipelined,dag_split', help='Comma-separated MPI strategies.')
  p.add_argument('--warmups', type=int, default=1, help='Warm-up iterations discarded before timing.')
  p.add_argument('--repeats', type=int, default=5, help='Measured repetitions per configuration.')
  p.add_argument('--timeout', type=int, default=600, help='Per-configuration timeout in seconds.')
  p.add_argument('--resume', action='store_true', help='Skip configurations already complete in raw CSV.')
  p.add_argument('--only-plots', action='store_true', help='Regenerate plots from existing JSON without rerunning MPI.')
  p.add_argument('--force-xlarge', action='store_true', help='Override <14 GiB RAM guard for View+Rad xlarge.')
  p.add_argument('--skip-validate', action='store_true', help='Skip 19/19 validation on warm-up.')
  p.add_argument('--quick-dry-run', action='store_true', help='Dry run (base/aniso, ranks 1,2,3, 1+2 reps) into beta_pc_casa/.')
  # Internal worker options
  p.add_argument('--worker-single-run', action='store_true', help=argparse.SUPPRESS)
  p.add_argument('--size', type=str, default='base', help=argparse.SUPPRESS)
  p.add_argument('--sky', type=str, default='anisotropic', help=argparse.SUPPRESS)
  p.add_argument('--strategy', type=str, default='pipelined', help=argparse.SUPPRESS)
  p.add_argument('--config-key', type=str, default='', help=argparse.SUPPRESS)
  p.add_argument('--mode-label', type=str, default='', help=argparse.SUPPRESS)
  p.add_argument('--hostfile-flag', action='store_true', help=argparse.SUPPRESS)
  return p.parse_args()


def main() -> int:
  args = _parse_args()
  if args.worker_single_run:
    return _run_worker_single_run(args)
  return _run_orchestrator(args)


if __name__ == '__main__':
  raise SystemExit(main())
