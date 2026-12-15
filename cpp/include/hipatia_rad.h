#pragma once

#include "hipatia_flat_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HipatiaRadInput {
  size_t n_surfaces;
  size_t n_cells;
  size_t n_patches;
  size_t n_timesteps;
  size_t n_months;
  size_t hours_per_day;
  int beam_mode;
  int sky_model;
  int num_threads;     /* 0 = omp_get_max_threads(), 1 = sequential, >= 2 = explicit thread count */
  int32_t terrain_first_cell_idx;
  double terrain_reflectivity;
  double min_solar_elevation;
  double aperture_area;
  double hour_to_seconds;
  double hourly_tol_pct;

  const size_t* month_hour_offsets;      /* n_months + 1 if n_months > 0, else NULL */
  const double* surf_zenith;             /* n_surfaces */
  const int32_t* cell_surface;           /* n_cells; values in [0, n_surfaces - 1] */
  const double* cell_normals;            /* n_cells * 3, [East, North, Up] */
  const double* cell_areas;              /* n_cells */
  const double* cell_rho;                /* n_cells (short_wave_reflectivity) */
  const double* cell_tau;                /* n_cells (short_wave_transmissivity) */
  const double* patch_data;              /* n_patches * 4, [id, az_rad, elev_rad, area_fraction] */
  const double* a_all;                   /* n_patches * 3, [East, North, Up] */
  const float* transmissivity_patches;   /* n_cells * n_patches, row-major */
  const float* view_factors;             /* n_cells * (n_cells + 2), row-major ([0..N-1, Sink, Sky]) */
  const double* solar_az_deg;            /* n_timesteps */
  const double* solar_elev_deg;          /* n_timesteps */
  const double* beam_horiz;              /* n_timesteps */
  const double* diffuse_horiz;           /* n_timesteps */
} HipatiaRadInput;

typedef struct HipatiaRadOutput {
  float* beam_irradiance;                /* n_cells * n_timesteps */
  float* diffuse_irradiance;             /* n_cells * n_timesteps */
  float* reflected_irradiance;           /* n_cells * n_timesteps */
  float* global_irradiance;              /* n_cells * n_timesteps */
  float* unoccluded_beam_irradiance;     /* n_cells * n_timesteps */
  float* unoccluded_diffuse_irradiance;  /* n_cells * n_timesteps */
  float* surf_unoccluded_reflected;      /* n_surfaces * n_timesteps */
  float* monthly_metrics;                /* n_cells * 10 * n_months if n_months > 0, else NULL */
  double* annual_metrics;                /* n_cells * 10 */

  double energy_input;                   /* [J] */
  double energy_absorbed;                /* [J] */
  double energy_to_sky;                  /* [J] */
  double energy_to_sink;                 /* [J] */
  double uncomputed_energy;              /* [J] */
  double energy_balance;                 /* [J] */

  double eta_annual_pct;
  double eta_hourly_mean_abs_pct;
  double eta_hourly_worst_pct;
  double worst_solar_elev_deg;
  size_t n_hours_over_tol;

  double proc_time_seconds;
  double beam_time_seconds;
  double diffuse_time_seconds;
  double reflected_lu_time_seconds;
  double reflected_solve_time_seconds;
  double epilogue_time_seconds;
} HipatiaRadOutput;

/* Returns 0 on success, or negative error codes (-1..-11) on contract/LU failures. */
int hipatia_rad_run(const HipatiaRadInput* in, HipatiaRadOutput* out);

#ifdef __cplusplus
}
#endif
