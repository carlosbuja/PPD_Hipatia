"""Non-intrusive baseline timing harness for Phase 0 (B0).

Instruments the student execution boundary in memory using ``time.perf_counter``
without modifying any files in ``modules/`` or ``practice/``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from practice.infrastructure.input_loader import load_practice_inputs
from practice.infrastructure.validation import validate_results
import practice.student.execution as student_exec


def measure_sky_model(sky_model: str, problem_size: str = 'base') -> dict:
  """Measure T_load, T_View, T_Rad, T_Thermal, T_execute_models, and T_validate."""
  timings: dict[str, float] = {}

  orig_geom = student_exec.run_geometry_model
  orig_rad = student_exec.run_radiation_model
  orig_therm = student_exec.run_thermal_model

  def timed_geom(district, config):
    t0 = time.perf_counter()
    out = orig_geom(district, config)
    timings['T_View_s'] = time.perf_counter() - t0
    return out

  def timed_rad(district, config):
    t0 = time.perf_counter()
    out = orig_rad(district, config)
    timings['T_Rad_s'] = time.perf_counter() - t0
    return out

  def timed_therm(data):
    t0 = time.perf_counter()
    out = orig_therm(data)
    timings['T_Thermal_s'] = time.perf_counter() - t0
    return out

  student_exec.run_geometry_model = timed_geom
  student_exec.run_radiation_model = timed_rad
  student_exec.run_thermal_model = timed_therm

  try:
    t0 = time.perf_counter()
    inputs = load_practice_inputs(sky_model=sky_model, problem_size=problem_size)
    timings['T_load_s'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    results = student_exec.execute_models(inputs)
    timings['T_execute_models_s'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    validation = validate_results(results, sky_model=sky_model, problem_size=problem_size)
    timings['T_validate_s'] = time.perf_counter() - t0
  finally:
    student_exec.run_geometry_model = orig_geom
    student_exec.run_radiation_model = orig_rad
    student_exec.run_thermal_model = orig_therm

  passed_checks = sum(1 for c in validation.checks if c.passed)
  total_checks = len(validation.checks)
  if not validation.passed or passed_checks != 19 or total_checks != 19:
    failed = [c.name for c in validation.checks if not c.passed]
    raise RuntimeError(
      f'Validation failed for {sky_model}/{problem_size}: '
      f'{passed_checks}/{total_checks}, failed={failed}'
    )

  exec_t = timings['T_execute_models_s']
  shares = {
    'View_pct': round(100.0 * timings['T_View_s'] / exec_t, 2),
    'Rad_pct': round(100.0 * timings['T_Rad_s'] / exec_t, 2),
    'Thermal_pct': round(100.0 * timings['T_Thermal_s'] / exec_t, 2),
  }

  return {
    'sky_model': sky_model,
    'problem_size': problem_size,
    'validation_passed': validation.passed,
    'checks_passed': passed_checks,
    'checks_total': total_checks,
    'timings_seconds': {k: round(v, 4) for k, v in timings.items()},
    'execute_models_shares_pct': shares,
    'checks': [
      {
        'name': c.name,
        'passed': c.passed,
        'details': c.details,
        'maximum_absolute_error': c.maximum_absolute_error,
      }
      for c in validation.checks
    ],
  }


def main() -> None:
  out_path = PROJECT_ROOT / 'benchmarks' / 'results' / 'b0_baseline_python.json'
  out_path.parent.mkdir(parents=True, exist_ok=True)

  runs = {}
  for sky in ('isotropic', 'anisotropic'):
    print(f'=== Measuring Python baseline: sky_model={sky}, problem_size=base ===')
    res = measure_sky_model(sky, 'base')
    runs[sky] = res
    t = res['timings_seconds']
    s = res['execute_models_shares_pct']
    print(
      f"  Checks: {res['checks_passed']}/{res['checks_total']} OK | "
      f"T_load={t['T_load_s']:.4f}s | T_View={t['T_View_s']:.4f}s ({s['View_pct']:.1f}%) | "
      f"T_Rad={t['T_Rad_s']:.4f}s ({s['Rad_pct']:.1f}%) | "
      f"T_Thermal={t['T_Thermal_s']:.4f}s ({s['Thermal_pct']:.1f}%) | "
      f"T_execute_models={t['T_execute_models_s']:.4f}s | T_validate={t['T_validate_s']:.4f}s"
    )

  payload = {
    'phase': 'B0_baseline_python',
    'problem_size': 'base',
    'runs': runs,
  }
  out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
  print(f'Saved baseline results to {out_path}')


if __name__ == '__main__':
  main()
