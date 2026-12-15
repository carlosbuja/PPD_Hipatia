#pragma once

#include "hipatia_flat_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HipatiaViewInput {
  size_t n_surfaces;
  size_t n_cells;
  size_t n_bands;
  size_t band_growth;
  double max_distance;
  double dist_tol;
  double vf_limit;
  int verbose;
  int num_threads;     /* 0 = omp_get_max_threads(), 1 = sequential, >= 2 = explicit thread count */
  int omp_schedule;    /* HipatiaOmpSchedule (0 = default tuned dynamic, 1 = static, 2 = dynamic, 3 = guided) */
  int omp_chunk_size;  /* <= 0 = default chunk, > 0 = explicit chunk size */

  const double* surf_centroids;    /* n_surfaces * 3 */
  const double* surf_normals;      /* n_surfaces * 3 */
  const double* surf_azimuth;      /* n_surfaces */
  const double* surf_zenith;       /* n_surfaces */
  const size_t* surf_vert_offsets; /* n_surfaces + 1 */
  const double* surf_verts;        /* surf_vert_offsets[n_surfaces] * 3 */

  const int32_t* cell_surface;     /* n_cells; parent surface index in [0, n_surfaces - 1], monotonically non-decreasing */
  const double* cell_centroids;    /* n_cells * 3 */
  const double* cell_normals;      /* n_cells * 3 */
  const double* cell_tau;          /* n_cells */
  const size_t* cell_vert_offsets; /* n_cells + 1 */
  const double* cell_verts;        /* cell_vert_offsets[n_cells] * 3 */
  const size_t* cell_tri_offsets;  /* n_cells + 1 */
  const double* cell_tris;         /* cell_tri_offsets[n_cells] * 9 */
} HipatiaViewInput;

typedef struct HipatiaViewOutput {
  double* patch_data;              /* n_patches * 4 */
  double* a_all;                   /* n_patches * 3 */
  double* cosine_zenith_patches;   /* n_patches */
  uint8_t* is_shared_wall;         /* n_cells */
  int32_t* viewed_labels;          /* n_cells * n_patches */
  float* transmissivity_patches;   /* n_cells * n_patches */
  double* weights_sky_patches;     /* (n_patches / 2) * n_cells */
  float* view_factors;             /* n_cells * (n_cells + 2) */
  double proc_time_seconds;
  double patches_prepare_time_seconds;
  double obstacles_time_seconds;
  double ray_tracing_time_seconds;
  double view_factors_weights_time_seconds;
} HipatiaViewOutput;

size_t hipatia_view_patch_count(size_t n_bands, size_t band_growth);

/* Returns 0 on success, or negative error codes (-1..-9) on invalid inputs / ABI contract violations. */
int hipatia_view_run(const HipatiaViewInput* in, HipatiaViewOutput* out);

#ifdef __cplusplus
}
#endif
