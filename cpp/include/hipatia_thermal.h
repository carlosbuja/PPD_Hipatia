#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HipatiaThermalInput {
  size_t n_cells;
  size_t n_steps;
  size_t n_coeff_rows;
  size_t n_coeff;
  size_t n_roots;
  size_t max_iterations;
  int num_threads;            /* 0 = omp_get_max_threads(), 1 (or < 0) = sequential, >= 2 = explicit thread count */
  int collect_stage_timings;  /* 0 = low-overhead T_PROC only, != 0 = instrument internal stages */
  size_t spatial_threshold;   /* 0 = calibrated default spatial crossover threshold; >= 1 = explicit n_cells threshold */

  double hc_indoor;
  double hc_outdoor;
  double sigma;
  double rel_tol_pct;

  const double* coeff_a_ctf_flip;       /* n_coeff_rows * n_cells, row-major */
  const double* coeff_b_ctf_flip;       /* n_coeff_rows * n_cells, row-major */
  const double* coeff_c_ctf_flip;       /* n_coeff_rows * n_cells, row-major */
  const double* coeff_d_ctf_flip;       /* n_coeff_rows * n_cells, row-major */
  const double* coeff_a0;               /* n_cells */
  const double* coeff_b0;               /* n_cells */
  const double* coeff_c0;               /* n_cells */
  const double* emissivity;             /* n_cells */
  const double* view_factor_matrix;     /* n_cells * n_cells, row-major */

  const double* indoor_air_temperature;  /* n_steps */
  const double* outdoor_air_temperature; /* n_steps */
  const double* solar_global_irradiance; /* n_steps * n_cells, row-major */
  const double* sky_irradiance_eps;      /* n_steps * n_cells, row-major */
  const double* ground_irradiance_eps;   /* n_steps * n_cells, row-major */
} HipatiaThermalInput;

typedef struct HipatiaThermalOutput {
  double* surface_temperature_indoor;     /* n_steps * n_cells, row-major */
  double* surface_temperature_outdoor;    /* n_steps * n_cells, row-major */
  double* surface_heat_flux_indoor;       /* n_steps * n_cells, row-major */
  double* surface_heat_flux_outdoor;      /* n_steps * n_cells, row-major */
  double* surface_radiant_heat_flux;      /* n_steps * n_cells, row-major */
  double* surface_long_radiant_heat_flux; /* n_steps * n_cells, row-major */
  double* surface_radiosity;              /* n_steps * n_cells, row-major */
  int32_t* number_iterations;             /* n_steps */
  uint8_t* convergence_indoor;            /* n_steps (0/1) */
  uint8_t* convergence_outdoor;           /* n_steps (0/1) */

  double proc_time_seconds;
  double precompute_time_seconds;
  double convolution_time_seconds;
  double longwave_time_seconds;
  double surface_balance_time_seconds;
  double convergence_time_seconds;
} HipatiaThermalOutput;

/* Returns 0 on success, or negative error codes (-1..-11) on contract/LU failures. */
int hipatia_thermal_run(const HipatiaThermalInput* in, HipatiaThermalOutput* out);

#ifdef __cplusplus
}
#endif
