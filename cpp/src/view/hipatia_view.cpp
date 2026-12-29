#include "hipatia_view.h"
#include "../common/omp_utils.h"
#include "../mpi/hipatia_mpi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kHalfPi = 0.5 * kPi;
constexpr double kPlaneTol = 1e-5;
constexpr double kTriDistEps = 1e-12;
constexpr double kFrustumTol = 1e-6;
constexpr double kTriEdgeTol = 1e-7;
constexpr size_t kObsBlockSize = 32;
constexpr size_t kOrigBlockSize = 32;
constexpr int kDefaultRtChunk = 16;

inline double py_fmod(double vx, double wx) {
  double mod = std::fmod(vx, wx);
  if (mod != 0.0) {
    if ((wx < 0.0) != (mod < 0.0)) {
      mod += wx;
    }
  } else {
    mod = std::copysign(0.0, wx);
  }
  return mod;
}

inline double dot3(double ax, double ay, double az, double bx, double by, double bz) {
  return ax * bx + ay * by + az * bz;
}

inline void cross3(double ax, double ay, double az,
                   double bx, double by, double bz,
                   double& rx, double& ry, double& rz) {
  rx = ay * bz - az * by;
  ry = az * bx - ax * bz;
  rz = ax * by - ay * bx;
}

struct ObsTriCache {
  double ax, ay, az;
  double bx, by, bz;
  double cx, cy, cz;
  double abx, aby, abz;
  double acx, acy, acz;
  double nx, ny, nz;
  double norm_len_sq;
  double norm_len;
  double dot_ab_ab;
  double dot_ab_ac;
  double dot_ac_ac;
  double det;
  double e_ab_x, e_ab_y, e_ab_z, len_ab_sq;
  double e_bc_x, e_bc_y, e_bc_z, len_bc_sq;
  double e_ca_x, e_ca_y, e_ca_z, len_ca_sq;
  bool plane_valid;
};

struct ObsEdge2D {
  double vx, vy;
  double ex, ey;
  double len_sq;
};

inline double point_to_seg_dist_3d(double px, double py, double pz,
                                   double sx, double sy, double sz,
                                   double ex, double ey, double ez,
                                   double seg_len_sq) {
  double dx = px - sx;
  double dy = py - sy;
  double dz = pz - sz;
  if (seg_len_sq < kTriDistEps) {
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  double frac = (dx * ex + dy * ey + dz * ez) / seg_len_sq;
  if (frac < 0.0) {
    frac = 0.0;
  } else if (frac > 1.0) {
    frac = 1.0;
  }
  double rx = px - (sx + frac * ex);
  double ry = py - (sy + frac * ey);
  double rz = pz - (sz + frac * ez);
  return std::sqrt(rx * rx + ry * ry + rz * rz);
}

inline double point_to_tri_dist_3d(double px, double py, double pz, const ObsTriCache& tri) {
  if (!tri.plane_valid) {
    double d1 = point_to_seg_dist_3d(px, py, pz, tri.ax, tri.ay, tri.az,
                                     tri.e_ab_x, tri.e_ab_y, tri.e_ab_z, tri.len_ab_sq);
    double d2 = point_to_seg_dist_3d(px, py, pz, tri.bx, tri.by, tri.bz,
                                     tri.e_bc_x, tri.e_bc_y, tri.e_bc_z, tri.len_bc_sq);
    double d3 = point_to_seg_dist_3d(px, py, pz, tri.cx, tri.cy, tri.cz,
                                     tri.e_ca_x, tri.e_ca_y, tri.e_ca_z, tri.len_ca_sq);
    return std::min(d1, std::min(d2, d3));
  }

  double apx = px - tri.ax;
  double apy = py - tri.ay;
  double apz = pz - tri.az;
  double scaled_signed_dist = apx * tri.nx + apy * tri.ny + apz * tri.nz;
  double plane_dist = std::abs(scaled_signed_dist) / tri.norm_len;
  double scale = scaled_signed_dist / tri.norm_len_sq;

  double fx = px - scale * tri.nx;
  double fy = py - scale * tri.ny;
  double fz = pz - scale * tri.nz;

  double afx = fx - tri.ax;
  double afy = fy - tri.ay;
  double afz = fz - tri.az;
  double dot_foot_ab = afx * tri.abx + afy * tri.aby + afz * tri.abz;
  double dot_foot_ac = afx * tri.acx + afy * tri.acy + afz * tri.acz;

  double wb = (tri.dot_ac_ac * dot_foot_ab - tri.dot_ab_ac * dot_foot_ac) / tri.det;
  double wc = (tri.dot_ab_ab * dot_foot_ac - tri.dot_ab_ac * dot_foot_ab) / tri.det;
  double wa = 1.0 - wb - wc;

  if (wa >= -kTriDistEps && wb >= -kTriDistEps && wc >= -kTriDistEps) {
    return plane_dist;
  }

  double d1 = point_to_seg_dist_3d(px, py, pz, tri.ax, tri.ay, tri.az,
                                   tri.e_ab_x, tri.e_ab_y, tri.e_ab_z, tri.len_ab_sq);
  double d2 = point_to_seg_dist_3d(px, py, pz, tri.bx, tri.by, tri.bz,
                                   tri.e_bc_x, tri.e_bc_y, tri.e_bc_z, tri.len_bc_sq);
  double d3 = point_to_seg_dist_3d(px, py, pz, tri.cx, tri.cy, tri.cz,
                                   tri.e_ca_x, tri.e_ca_y, tri.e_ca_z, tri.len_ca_sq);
  return std::min(d1, std::min(d2, d3));
}

inline bool wn_pnpoly_2d_strided(double px, double py, const double* verts3, size_t n_verts) {
  if (n_verts == 0) {
    return false;
  }
  bool on_edge = false;
  unsigned int winding = 0;
  for (size_t i = 0; i < n_verts; ++i) {
    size_t j = (i + 1 < n_verts) ? (i + 1) : 0;
    double x0 = verts3[i * 3 + 0] - px;
    double y0 = verts3[i * 3 + 1] - py;
    double x1 = verts3[j * 3 + 0] - px;
    double y1 = verts3[j * 3 + 1] - py;
    double cross = x0 * y1 - x1 * y0;
    if (std::abs(cross) < 1e-10) {
      double min_x = (x0 < x1) ? x0 : x1;
      double max_x = (x0 > x1) ? x0 : x1;
      double min_y = (y0 < y1) ? y0 : y1;
      double max_y = (y0 > y1) ? y0 : y1;
      if (min_x <= 1e-10 && max_x >= -1e-10 && min_y <= 1e-10 && max_y >= -1e-10) {
        on_edge = true;
      }
    }
    bool crosses = ((y0 <= 0.0) && (y1 > 0.0)) || ((y1 <= 0.0) && (y0 > 0.0));
    if (crosses) {
      double x_cross = cross / (y1 - y0);
      if (x_cross > 0.0) {
        winding ^= 1U;
      }
    }
  }
  return on_edge || (winding != 0U);
}

inline bool wn_pnpoly_2d_flat(double px, double py, const double* verts2, size_t n_verts) {
  if (n_verts == 0) {
    return false;
  }
  bool on_edge = false;
  unsigned int winding = 0;
  for (size_t i = 0; i < n_verts; ++i) {
    size_t j = (i + 1 < n_verts) ? (i + 1) : 0;
    double x0 = verts2[i * 2 + 0] - px;
    double y0 = verts2[i * 2 + 1] - py;
    double x1 = verts2[j * 2 + 0] - px;
    double y1 = verts2[j * 2 + 1] - py;
    double cross = x0 * y1 - x1 * y0;
    if (std::abs(cross) < 1e-10) {
      double min_x = (x0 < x1) ? x0 : x1;
      double max_x = (x0 > x1) ? x0 : x1;
      double min_y = (y0 < y1) ? y0 : y1;
      double max_y = (y0 > y1) ? y0 : y1;
      if (min_x <= 1e-10 && max_x >= -1e-10 && min_y <= 1e-10 && max_y >= -1e-10) {
        on_edge = true;
      }
    }
    bool crosses = ((y0 <= 0.0) && (y1 > 0.0)) || ((y1 <= 0.0) && (y0 > 0.0));
    if (crosses) {
      double x_cross = cross / (y1 - y0);
      if (x_cross > 0.0) {
        winding ^= 1U;
      }
    }
  }
  return on_edge || (winding != 0U);
}

inline void largest_gap_azimuth_window(std::vector<double>& az_buf,
                                       bool force_full_circle,
                                       double& az_min_out,
                                       double& az_max_out,
                                       bool& az_wrap_out) {
  const size_t n_v = az_buf.size();
  if (n_v < 2) {
    az_min_out = 0.0;
    az_max_out = kTwoPi;
    az_wrap_out = false;
    return;
  }
  std::sort(az_buf.begin(), az_buf.end());
  size_t largest = 0;
  double largest_gap = -1.0;
  for (size_t k = 0; k + 1 < n_v; ++k) {
    double g = az_buf[k + 1] - az_buf[k];
    if (g > largest_gap) {
      largest_gap = g;
      largest = k;
    }
  }
  double g_north = az_buf[0] + kTwoPi - az_buf[n_v - 1];
  if (g_north > largest_gap) {
    largest_gap = g_north;
    largest = n_v - 1;
  }

  const bool largest_through_north = (largest == n_v - 1);
  const double gap_start = az_buf[std::min(largest, n_v - 2)];
  const double gap_end = az_buf[std::min(largest + 1, n_v - 1)];
  const bool full_circle = force_full_circle || (largest_gap <= kPi);

  az_min_out = full_circle ? 0.0 : (largest_through_north ? az_buf[0] : gap_start);
  az_max_out = full_circle ? kTwoPi : (largest_through_north ? az_buf[n_v - 1] : gap_end);
  az_wrap_out = ((az_max_out - az_min_out) > kPi) &&
                !((az_min_out == 0.0) && (az_max_out == kTwoPi));
}

struct CCPair {
  int32_t orig_idx;
  int32_t obs_idx;
  float min_inc;
  float max_inc;
  float az_min;
  float az_max;
  uint8_t in_front;
  uint8_t az_wrap;
};

struct CandidateWindow {
  int32_t obs_idx;
  float min_inc;
  float max_inc;
  float az_min;
  float az_max;
  uint8_t az_wrap;
};

struct AgainstPair {
  int32_t orig_idx;
  int32_t obs_idx;
  double dist;
};

struct TriBaryCSR {
  double ax, ay, az;
  double ux, uy, uz;
  double vx, vy, vz;
  double uu, uv, vv;
  double denom;
  uint8_t valid;
};

struct RayHit {
  uint64_t key;
  int32_t patch;
  int32_t obs;
  double t;
};

struct CandBandCache {
  size_t b_first;
  size_t b_last;
  double h;
  int32_t obs_idx;
  int32_t obs_surf;
  float az_min;
  float az_max;
  uint8_t az_wrap;
};

struct RtThreadScratch {
  std::vector<CandBandCache> cand_cache;
  std::vector<uint8_t> cand_in_win;
  std::vector<size_t> wrap_r1_end;
  std::vector<RayHit> hits;
};

}  // namespace

extern "C" {

size_t hipatia_view_patch_count(size_t n_bands, size_t band_growth) {
  if (n_bands == 0 || band_growth == 0) {
    return 0;
  }
  return static_cast<size_t>(2) * (static_cast<size_t>(1) + band_growth * (n_bands * (n_bands - 1) / 2));
}

int hipatia_view_run(const HipatiaViewInput* in, HipatiaViewOutput* out) {
  if (in == nullptr || out == nullptr) {
    return -1;
  }
  if (in->n_surfaces == 0 || in->n_cells == 0 || in->n_bands == 0 || in->band_growth == 0) {
    return -2;
  }
  if (in->surf_centroids == nullptr || in->surf_normals == nullptr ||
      in->surf_azimuth == nullptr || in->surf_zenith == nullptr ||
      in->surf_vert_offsets == nullptr ||
      in->cell_surface == nullptr || in->cell_centroids == nullptr ||
      in->cell_normals == nullptr || in->cell_tau == nullptr ||
      in->cell_vert_offsets == nullptr || in->cell_tri_offsets == nullptr ||
      out->patch_data == nullptr || out->a_all == nullptr ||
      out->cosine_zenith_patches == nullptr || out->is_shared_wall == nullptr ||
      out->viewed_labels == nullptr || out->transmissivity_patches == nullptr ||
      out->weights_sky_patches == nullptr || out->view_factors == nullptr) {
    return -3;
  }

  const size_t n_surfaces = in->n_surfaces;
  const size_t n_cells = in->n_cells;
  const size_t n_bands = in->n_bands;
  const size_t band_growth = in->band_growth;

  if (in->surf_vert_offsets[n_surfaces] > 0 && in->surf_verts == nullptr) {
    return -4;
  }
  if (in->cell_vert_offsets[n_cells] > 0 && in->cell_verts == nullptr) {
    return -5;
  }
  if (in->cell_tri_offsets[n_cells] > 0 && in->cell_tris == nullptr) {
    return -6;
  }
  for (size_t c = 0; c < n_cells; ++c) {
    int32_t s = in->cell_surface[c];
    if (s < 0 || static_cast<size_t>(s) >= n_surfaces) {
      return -7;
    }
    if (c > 0 && s < in->cell_surface[c - 1]) {
      return -8;
    }
  }

  const size_t n_patches = hipatia_view_patch_count(n_bands, band_growth);
  const size_t kMaxInt32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
  if (n_cells > kMaxInt32 || n_patches > kMaxInt32 || n_patches == 0) {
    return -9;
  }

  const int n_threads = hipatia_detail::resolve_omp_threads(in->num_threads);
  int sched_mode = in->omp_schedule;
  if (sched_mode < HIPATIA_OMP_SCHED_DEFAULT || sched_mode > HIPATIA_OMP_SCHED_GUIDED) {
    sched_mode = HIPATIA_OMP_SCHED_DEFAULT;
  }
  const int chunk_arg = in->omp_chunk_size;

  out->proc_time_seconds = 0.0;
  out->patches_prepare_time_seconds = 0.0;
  out->obstacles_time_seconds = 0.0;
  out->ray_tracing_time_seconds = 0.0;
  out->view_factors_weights_time_seconds = 0.0;

  const auto t_start = std::chrono::steady_clock::now();

  // =========================================================================
  // Stage 1: create_patches
  // =========================================================================
  const size_t n_sky_patches = n_patches / 2;
  const double h0 = 1.0 / (1.0 + 0.5 * static_cast<double>(band_growth) *
                                     static_cast<double>(n_bands) *
                                     static_cast<double>(n_bands - 1));

  std::vector<double> Hs(n_bands);
  double cum_h = 0.0;
  for (size_t k = 0; k < n_bands; ++k) {
    double hk = (k > 0) ? (static_cast<double>(band_growth) * static_cast<double>(k) * h0) : h0;
    cum_h += hk;
    Hs[k] = cum_h;
  }

  std::vector<double> betas(n_bands + 1);
  betas[0] = std::asin(1.0);
  for (size_t k = 0; k < n_bands; ++k) {
    betas[k + 1] = std::asin(1.0 - Hs[k]);
  }

  std::vector<double> phi_all;
  std::vector<double> beta_all;
  phi_all.reserve(n_patches);
  beta_all.reserve(n_patches);

  for (int hemi = 0; hemi < 2; ++hemi) {
    const double hemi_sign = (hemi == 0) ? 1.0 : -1.0;
    for (size_t k = 0; k < n_bands; ++k) {
      if (k == 0) {
        phi_all.push_back(0.0);
        beta_all.push_back(hemi_sign * kHalfPi);
        continue;
      }
      const size_t n_div = band_growth * k;
      const double delta_phi = kTwoPi / static_cast<double>(n_div);
      const double beta_cen = hemi_sign * (betas[k] + betas[k + 1]) * 0.5;
      for (size_t j = 1; j <= n_div; ++j) {
        const double phi_cen = static_cast<double>(j - 1) * delta_phi + 0.5 * delta_phi;
        phi_all.push_back(phi_cen);
        beta_all.push_back(beta_cen);
      }
    }
  }

  const double af_rounded = std::nearbyint((1.0 / static_cast<double>(n_patches)) * 1e6) * 1e-6;
  for (size_t p = 0; p < n_patches; ++p) {
    const double phi = phi_all[p];
    const double beta = beta_all[p];
    const double cos_b = std::cos(beta);
    const double sin_b = std::sin(beta);
    out->a_all[p * 3 + 0] = std::sin(phi) * cos_b;
    out->a_all[p * 3 + 1] = std::cos(phi) * cos_b;
    out->a_all[p * 3 + 2] = sin_b;
    out->cosine_zenith_patches[p] = sin_b;
    out->patch_data[p * 4 + 0] = static_cast<double>(p + 1);
    out->patch_data[p * 4 + 1] = phi;
    out->patch_data[p * 4 + 2] = beta;
    out->patch_data[p * 4 + 3] = af_rounded;
  }

  // =========================================================================
  // Stage 2: prepare_cells
  // =========================================================================
  std::vector<double> az_patches_rad(n_patches);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t p = 0; p < n_patches; ++p) {
    az_patches_rad[p] = py_fmod(kPi - phi_all[p], kTwoPi);
  }

  std::vector<uint8_t> self_mask(n_surfaces * n_patches, 0);
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) if(n_threads > 1)
  for (size_t s = 0; s < n_surfaces; ++s) {
    const double az_surf = py_fmod(kPi - in->surf_azimuth[s], kTwoPi);
    const double tan_theta = std::tan(in->surf_zenith[s]);
    uint8_t* s_mask = self_mask.data() + s * n_patches;
    for (size_t p = 0; p < n_patches; ++p) {
      const double az_diff = az_patches_rad[p] - az_surf;
      const double t = tan_theta * std::cos(az_diff);
      const double h = -t / std::sqrt(1.0 + t * t);
      const double beta_horizon = std::asin(h);
      s_mask[p] = (beta_all[p] < beta_horizon) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
    }
  }

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < n_cells; ++c) {
    out->is_shared_wall[c] = 0;
    const size_t s = static_cast<size_t>(in->cell_surface[c]);
    const uint8_t* s_mask = self_mask.data() + s * n_patches;
    int32_t* lbl_row = out->viewed_labels + c * n_patches;
    float* tau_row = out->transmissivity_patches + c * n_patches;
    for (size_t p = 0; p < n_patches; ++p) {
      if (s_mask[p]) {
        lbl_row[p] = HIPATIA_LABEL_SELF;
        tau_row[p] = 0.0f;
      } else if (p < n_sky_patches) {
        lbl_row[p] = HIPATIA_LABEL_SKY;
        tau_row[p] = 1.0f;
      } else {
        lbl_row[p] = HIPATIA_LABEL_SINK;
        tau_row[p] = 0.0f;
      }
    }
  }

  const auto t_prep_end = std::chrono::steady_clock::now();
  out->patches_prepare_time_seconds = std::chrono::duration<double>(t_prep_end - t_start).count();

  // =========================================================================
  // Stage 3: obstacles_precalculation
  // =========================================================================
  std::vector<double> cell_radii(n_cells, 0.0);
  std::vector<uint8_t> cell_is_valid(n_cells, 0);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < n_cells; ++c) {
    const double cx = in->cell_centroids[c * 3 + 0];
    const double cy = in->cell_centroids[c * 3 + 1];
    const double cz = in->cell_centroids[c * 3 + 2];
    const size_t v0 = in->cell_vert_offsets[c];
    const size_t v1 = in->cell_vert_offsets[c + 1];
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) || v1 <= v0) {
      cell_radii[c] = std::numeric_limits<double>::quiet_NaN();
      cell_is_valid[c] = 0;
      continue;
    }
    double max_r = 0.0;
    for (size_t v = v0; v < v1; ++v) {
      const double dx = in->cell_verts[v * 3 + 0] - cx;
      const double dy = in->cell_verts[v * 3 + 1] - cy;
      const double dz = in->cell_verts[v * 3 + 2] - cz;
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (r > max_r || !std::isfinite(r)) {
        max_r = r;
      }
    }
    const double rad = max_r * (1.0 + 1e-9) + 1e-9;
    cell_radii[c] = rad;
    cell_is_valid[c] = std::isfinite(rad) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  }

  std::vector<double> plane_offset(n_surfaces, 0.0);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t s = 0; s < n_surfaces; ++s) {
    plane_offset[s] = dot3(
        in->surf_centroids[s * 3 + 0], in->surf_centroids[s * 3 + 1], in->surf_centroids[s * 3 + 2],
        in->surf_normals[s * 3 + 0], in->surf_normals[s * 3 + 1], in->surf_normals[s * 3 + 2]);
  }

  std::vector<double> max_side(n_surfaces * n_surfaces, 0.0);
  std::vector<double> min_side(n_surfaces * n_surfaces, 0.0);
#pragma omp parallel for num_threads(n_threads) collapse(2) schedule(static) if(n_threads > 1)
  for (size_t s = 0; s < n_surfaces; ++s) {
    for (size_t k = 0; k < n_surfaces; ++k) {
      const size_t v0 = in->surf_vert_offsets[s];
      const size_t v1 = in->surf_vert_offsets[s + 1];
      const double nkx = in->surf_normals[k * 3 + 0];
      const double nky = in->surf_normals[k * 3 + 1];
      const double nkz = in->surf_normals[k * 3 + 2];
      const double pk = plane_offset[k];
      double mx = -std::numeric_limits<double>::infinity();
      double mn = std::numeric_limits<double>::infinity();
      for (size_t v = v0; v < v1; ++v) {
        const double side = in->surf_verts[v * 3 + 0] * nkx +
                            in->surf_verts[v * 3 + 1] * nky +
                            in->surf_verts[v * 3 + 2] * nkz - pk;
        if (side > mx) {
          mx = side;
        }
        if (side < mn) {
          mn = side;
        }
      }
      max_side[s * n_surfaces + k] = mx;
      min_side[s * n_surfaces + k] = mn;
    }
  }

  std::vector<uint8_t> visibility_mask(n_surfaces * n_surfaces, 0);
  std::vector<uint8_t> compare_surfaces(n_surfaces * n_surfaces, 0);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
    const double onx = in->surf_normals[orig_s * 3 + 0];
    const double ony = in->surf_normals[orig_s * 3 + 1];
    const double onz = in->surf_normals[orig_s * 3 + 2];
    for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
      if (orig_s == obs_s) {
        continue;
      }
      const double max_obs_to_orig = max_side[obs_s * n_surfaces + orig_s];
      const double min_obs_to_orig = min_side[obs_s * n_surfaces + orig_s];
      const double max_orig_to_obs = max_side[orig_s * n_surfaces + obs_s];

      const bool vis = (max_obs_to_orig > kPlaneTol) && (max_orig_to_obs > kPlaneTol);
      visibility_mask[orig_s * n_surfaces + obs_s] = vis ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);

      const double ndot = dot3(onx, ony, onz,
                               in->surf_normals[obs_s * 3 + 0],
                               in->surf_normals[obs_s * 3 + 1],
                               in->surf_normals[obs_s * 3 + 2]);
      const bool sw_cand = (ndot < -0.99) &&
                           (max_obs_to_orig > -in->dist_tol) &&
                           (min_obs_to_orig < in->dist_tol);
      compare_surfaces[orig_s * n_surfaces + obs_s] = (vis || sw_cand) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
    }
  }
  {
    std::vector<double>().swap(max_side);
    std::vector<double>().swap(min_side);
  }

  // CSR: surface -> valid cells (for surface_origins fast lookup)
  std::vector<size_t> surf_valid_cell_offsets(n_surfaces + 1, 0);
  for (size_t c = 0; c < n_cells; ++c) {
    if (cell_is_valid[c]) {
      surf_valid_cell_offsets[static_cast<size_t>(in->cell_surface[c]) + 1]++;
    }
  }
  for (size_t s = 0; s < n_surfaces; ++s) {
    surf_valid_cell_offsets[s + 1] += surf_valid_cell_offsets[s];
  }
  std::vector<size_t> surf_valid_cells(surf_valid_cell_offsets[n_surfaces]);
  std::vector<size_t> surf_cursor = surf_valid_cell_offsets;
  for (size_t c = 0; c < n_cells; ++c) {
    if (cell_is_valid[c]) {
      const size_t s = static_cast<size_t>(in->cell_surface[c]);
      surf_valid_cells[surf_cursor[s]++] = c;
    }
  }

  // CSR: obs_surf -> list of origin surfaces to compare against
  std::vector<size_t> comp_orig_surf_offsets(n_surfaces + 1, 0);
  for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
    size_t cnt = 0;
    for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
      if (compare_surfaces[orig_s * n_surfaces + obs_s]) {
        ++cnt;
      }
    }
    comp_orig_surf_offsets[obs_s + 1] = comp_orig_surf_offsets[obs_s] + cnt;
  }
  std::vector<size_t> comp_orig_surfs(comp_orig_surf_offsets[n_surfaces]);
  {
    size_t pos = 0;
    for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
      for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
        if (compare_surfaces[orig_s * n_surfaces + obs_s]) {
          comp_orig_surfs[pos++] = orig_s;
        }
      }
    }
  }

  const size_t n_obs_blocks = (n_cells + kObsBlockSize - 1) / kObsBlockSize;
  std::vector<std::vector<CCPair>> block_cc(n_obs_blocks);
  std::vector<std::vector<AgainstPair>> block_against(n_obs_blocks);

  // Ordered block-parallel cell-to-cell pass preserving strictly ascending obs_idx per orig_idx
#pragma omp parallel num_threads(n_threads) if(n_threads > 1)
  {
    std::vector<ObsTriCache> obs_tris_cache;
    std::vector<ObsEdge2D> obs_edges_2d;
    std::vector<double> az_buf;

#pragma omp for schedule(dynamic, 1)
    for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
      const size_t obs_begin = blk * kObsBlockSize;
      const size_t obs_end = std::min(obs_begin + kObsBlockSize, n_cells);
      std::vector<CCPair>& local_cc = block_cc[blk];
      std::vector<AgainstPair>& local_against = block_against[blk];

      for (size_t obs_idx = obs_begin; obs_idx < obs_end; ++obs_idx) {
        if (!cell_is_valid[obs_idx]) {
          continue;
        }
        const size_t obs_surf_idx = static_cast<size_t>(in->cell_surface[obs_idx]);
        const size_t cs0 = comp_orig_surf_offsets[obs_surf_idx];
        const size_t cs1 = comp_orig_surf_offsets[obs_surf_idx + 1];
        if (cs0 == cs1) {
          continue;
        }

        const size_t v0 = in->cell_vert_offsets[obs_idx];
        const size_t v1 = in->cell_vert_offsets[obs_idx + 1];
        const size_t n_v = v1 - v0;
        const double* verts = in->cell_verts + v0 * 3;

        const double obs_cx = in->cell_centroids[obs_idx * 3 + 0];
        const double obs_cy = in->cell_centroids[obs_idx * 3 + 1];
        const double obs_cz = in->cell_centroids[obs_idx * 3 + 2];
        const double ball_thresh = in->max_distance + cell_radii[obs_idx];

        const double obs_scx = in->surf_centroids[obs_surf_idx * 3 + 0];
        const double obs_scy = in->surf_centroids[obs_surf_idx * 3 + 1];
        const double obs_scz = in->surf_centroids[obs_surf_idx * 3 + 2];
        const double obs_nx = in->surf_normals[obs_surf_idx * 3 + 0];
        const double obs_ny = in->surf_normals[obs_surf_idx * 3 + 1];
        const double obs_nz = in->surf_normals[obs_surf_idx * 3 + 2];

        const size_t t0 = in->cell_tri_offsets[obs_idx];
        const size_t t1 = in->cell_tri_offsets[obs_idx + 1];
        obs_tris_cache.resize(t1 - t0);
        for (size_t t = t0; t < t1; ++t) {
          ObsTriCache& tc = obs_tris_cache[t - t0];
          const double* tri = in->cell_tris + t * 9;
          tc.ax = tri[0]; tc.ay = tri[1]; tc.az = tri[2];
          tc.bx = tri[3]; tc.by = tri[4]; tc.bz = tri[5];
          tc.cx = tri[6]; tc.cy = tri[7]; tc.cz = tri[8];

          tc.abx = tc.bx - tc.ax; tc.aby = tc.by - tc.ay; tc.abz = tc.bz - tc.az;
          tc.acx = tc.cx - tc.ax; tc.acy = tc.cy - tc.ay; tc.acz = tc.cz - tc.az;
          cross3(tc.abx, tc.aby, tc.abz, tc.acx, tc.acy, tc.acz, tc.nx, tc.ny, tc.nz);
          tc.norm_len_sq = dot3(tc.nx, tc.ny, tc.nz, tc.nx, tc.ny, tc.nz);
          tc.norm_len = std::sqrt(tc.norm_len_sq);
          tc.dot_ab_ab = dot3(tc.abx, tc.aby, tc.abz, tc.abx, tc.aby, tc.abz);
          tc.dot_ab_ac = dot3(tc.abx, tc.aby, tc.abz, tc.acx, tc.acy, tc.acz);
          tc.dot_ac_ac = dot3(tc.acx, tc.acy, tc.acz, tc.acx, tc.acy, tc.acz);
          tc.det = tc.dot_ab_ab * tc.dot_ac_ac - tc.dot_ab_ac * tc.dot_ab_ac;
          tc.plane_valid = (tc.norm_len_sq >= kTriDistEps) && (std::abs(tc.det) >= kTriDistEps);

          tc.e_ab_x = tc.abx; tc.e_ab_y = tc.aby; tc.e_ab_z = tc.abz;
          tc.len_ab_sq = tc.dot_ab_ab;
          tc.e_bc_x = tc.cx - tc.bx; tc.e_bc_y = tc.cy - tc.by; tc.e_bc_z = tc.cz - tc.bz;
          tc.len_bc_sq = dot3(tc.e_bc_x, tc.e_bc_y, tc.e_bc_z, tc.e_bc_x, tc.e_bc_y, tc.e_bc_z);
          tc.e_ca_x = tc.ax - tc.cx; tc.e_ca_y = tc.ay - tc.cy; tc.e_ca_z = tc.az - tc.cz;
          tc.len_ca_sq = dot3(tc.e_ca_x, tc.e_ca_y, tc.e_ca_z, tc.e_ca_x, tc.e_ca_y, tc.e_ca_z);
        }

        double obs_max_z = -std::numeric_limits<double>::infinity();
        double obs_min_z = std::numeric_limits<double>::infinity();
        obs_edges_2d.resize(n_v);
        for (size_t i = 0; i < n_v; ++i) {
          const double vz = verts[i * 3 + 2];
          if (vz > obs_max_z) {
            obs_max_z = vz;
          }
          if (vz < obs_min_z) {
            obs_min_z = vz;
          }
          const size_t j = (i + 1 < n_v) ? (i + 1) : 0;
          const double ex = verts[j * 3 + 0] - verts[i * 3 + 0];
          const double ey = verts[j * 3 + 1] - verts[i * 3 + 1];
          obs_edges_2d[i] = ObsEdge2D{
            verts[i * 3 + 0], verts[i * 3 + 1],
            ex, ey,
            std::max(ex * ex + ey * ey, kTriDistEps)
          };
        }

        for (size_t cs = cs0; cs < cs1; ++cs) {
          const size_t orig_surf = comp_orig_surfs[cs];
          const bool vis_pair = (visibility_mask[orig_surf * n_surfaces + obs_surf_idx] != 0);
          const size_t oc0 = surf_valid_cell_offsets[orig_surf];
          const size_t oc1 = surf_valid_cell_offsets[orig_surf + 1];

          for (size_t oc = oc0; oc < oc1; ++oc) {
            const size_t orig_idx = surf_valid_cells[oc];
            const double ox = in->cell_centroids[orig_idx * 3 + 0];
            const double oy = in->cell_centroids[orig_idx * 3 + 1];
            const double oz = in->cell_centroids[orig_idx * 3 + 2];

            const double dx_c = ox - obs_cx;
            const double dy_c = oy - obs_cy;
            const double dz_c = oz - obs_cz;
            const double cent_dist = std::sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c);
            if (!(cent_dist < ball_thresh)) {
              continue;
            }

            double min_dist = std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < obs_tris_cache.size(); ++k) {
              const double td = point_to_tri_dist_3d(ox, oy, oz, obs_tris_cache[k]);
              if (td < min_dist) {
                min_dist = td;
              }
            }

            const double onx = in->cell_normals[orig_idx * 3 + 0];
            const double ony = in->cell_normals[orig_idx * 3 + 1];
            const double onz = in->cell_normals[orig_idx * 3 + 2];

            const double plane_gap = std::abs(dot3(ox - obs_scx, oy - obs_scy, oz - obs_scz,
                                                   obs_nx, obs_ny, obs_nz));
            const double in_plane_offset = std::sqrt(std::max(min_dist * min_dist - plane_gap * plane_gap, 0.0));
            if ((dot3(onx, ony, onz, obs_nx, obs_ny, obs_nz) < -0.99) &&
                (plane_gap < in->dist_tol) &&
                (in_plane_offset < kPlaneTol)) {
              local_against.push_back(AgainstPair{
                static_cast<int32_t>(orig_idx),
                static_cast<int32_t>(obs_idx),
                min_dist
              });
            }

            if (!(min_dist < in->max_distance && vis_pair)) {
              continue;
            }

            double max_proj = -std::numeric_limits<double>::infinity();
            double max_hypot = 0.0;
            az_buf.resize(n_v);
            for (size_t i = 0; i < n_v; ++i) {
              const double vx = verts[i * 3 + 0] - ox;
              const double vy = verts[i * 3 + 1] - oy;
              const double vz = verts[i * 3 + 2] - oz;
              const double proj = vx * onx + vy * ony + vz * onz;
              if (proj > max_proj) {
                max_proj = proj;
              }
              const double h_xy = std::hypot(vx, vy);
              if (h_xy > max_hypot) {
                max_hypot = h_xy;
              }
              az_buf[i] = py_fmod(kHalfPi - std::atan2(vy, vx), kTwoPi);
            }
            const bool in_front = (max_proj > kPlaneTol);
            const bool inside = wn_pnpoly_2d_strided(ox, oy, verts, n_v);

            double min_ed = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < n_v; ++i) {
              const ObsEdge2D& edge = obs_edges_2d[i];
              const double px = ox - edge.vx;
              const double py = oy - edge.vy;
              double s_m = (px * edge.ex + py * edge.ey) / edge.len_sq;
              if (s_m < 0.0) {
                s_m = 0.0;
              } else if (s_m > 1.0) {
                s_m = 1.0;
              }
              const double nx = edge.vx + s_m * edge.ex;
              const double ny = edge.vy + s_m * edge.ey;
              const double ed = std::hypot(ox - nx, oy - ny);
              if (ed < min_ed) {
                min_ed = ed;
              }
            }
            const double d_near = std::max(min_ed, kTriDistEps);
            const double d_far = std::max(max_hypot, kTriDistEps);

            const double dz_top = obs_max_z - oz;
            const double dz_bot = obs_min_z - oz;

            double max_inc_d;
            double min_inc_d;
            if (inside) {
              max_inc_d = (dz_top > 0.0) ? kHalfPi : std::atan(dz_top / d_far);
              min_inc_d = (dz_bot < 0.0) ? -kHalfPi : std::atan(dz_bot / d_far);
            } else {
              max_inc_d = (dz_top > 0.0) ? std::atan(dz_top / d_near) : std::atan(dz_top / d_far);
              min_inc_d = (dz_bot < 0.0) ? std::atan(dz_bot / d_near) : std::atan(dz_bot / d_far);
            }

            double az_min_d = 0.0;
            double az_max_d = kTwoPi;
            bool az_wrap = false;
            largest_gap_azimuth_window(az_buf, inside, az_min_d, az_max_d, az_wrap);

            local_cc.push_back(CCPair{
              static_cast<int32_t>(orig_idx),
              static_cast<int32_t>(obs_idx),
              static_cast<float>(min_inc_d),
              static_cast<float>(max_inc_d),
              static_cast<float>(az_min_d),
              static_cast<float>(az_max_d),
              in_front ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0),
              az_wrap ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0)
            });
          }
        }
      }
    }
  }

  // O(N + N_cc) counting-sort bucketing by orig_idx; obs_idx remains strictly ascending inside each bucket
  std::vector<size_t> cc_offsets(n_cells + 1, 0);
  for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
    const std::vector<CCPair>& local_cc = block_cc[blk];
    for (size_t k = 0; k < local_cc.size(); ++k) {
      cc_offsets[static_cast<size_t>(local_cc[k].orig_idx) + 1]++;
    }
  }
  for (size_t c = 0; c < n_cells; ++c) {
    cc_offsets[c + 1] += cc_offsets[c];
  }
  const size_t n_cc = cc_offsets[n_cells];
  std::vector<CCPair> bucketed_cc(n_cc);
  {
    std::vector<size_t> cursor = cc_offsets;
    for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
      const std::vector<CCPair>& local_cc = block_cc[blk];
      for (size_t k = 0; k < local_cc.size(); ++k) {
        const size_t orig = static_cast<size_t>(local_cc[k].orig_idx);
        bucketed_cc[cursor[orig]++] = local_cc[k];
      }
      std::vector<CCPair>().swap(block_cc[blk]);
    }
    std::vector<std::vector<CCPair>>().swap(block_cc);
  }

  // Shared walls, fully covered cells, and contact cells
  std::vector<uint8_t> surface_is_opaque(n_surfaces, 1);
  for (size_t c = 0; c < n_cells; ++c) {
    if (in->cell_tau[c] > 0.0) {
      surface_is_opaque[static_cast<size_t>(in->cell_surface[c])] = 0;
    }
  }

  std::vector<uint8_t> shared_wall_cells(n_cells, 0);
  std::vector<int32_t> contact_cell(n_cells, -1);
  std::vector<double> contact_best_dist(n_cells, std::numeric_limits<double>::infinity());
  std::vector<uint64_t> shared_pair_keys;
  std::vector<uint64_t> contact_surf_keys;

  for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
    const std::vector<AgainstPair>& local_against = block_against[blk];
    for (size_t k = 0; k < local_against.size(); ++k) {
      const AgainstPair& ap = local_against[k];
      const size_t orig = static_cast<size_t>(ap.orig_idx);
      const size_t obs_surf = static_cast<size_t>(in->cell_surface[ap.obs_idx]);
      const bool is_against_opaque = (in->cell_tau[orig] <= 0.0) && (surface_is_opaque[obs_surf] != 0);
      const uint64_t key = static_cast<uint64_t>(orig) * static_cast<uint64_t>(n_surfaces) +
                           static_cast<uint64_t>(obs_surf);
      if (is_against_opaque) {
        shared_wall_cells[orig] = 1;
        shared_pair_keys.push_back(key);
      } else {
        if (ap.dist < contact_best_dist[orig] ||
            (ap.dist == contact_best_dist[orig] && (contact_cell[orig] < 0 || ap.obs_idx < contact_cell[orig]))) {
          contact_best_dist[orig] = ap.dist;
          contact_cell[orig] = ap.obs_idx;
        }
        contact_surf_keys.push_back(key);
      }
    }
    std::vector<AgainstPair>().swap(block_against[blk]);
  }
  {
    std::vector<std::vector<AgainstPair>>().swap(block_against);
    std::vector<double>().swap(contact_best_dist);
  }

  std::sort(shared_pair_keys.begin(), shared_pair_keys.end());
  shared_pair_keys.erase(std::unique(shared_pair_keys.begin(), shared_pair_keys.end()), shared_pair_keys.end());

  std::sort(contact_surf_keys.begin(), contact_surf_keys.end());
  contact_surf_keys.erase(std::unique(contact_surf_keys.begin(), contact_surf_keys.end()), contact_surf_keys.end());

  std::vector<uint8_t> fully_covered_cells(n_cells, 0);
  {
    std::vector<double> outline_2d;
    for (size_t k = 0; k < shared_pair_keys.size(); ++k) {
      const size_t cell_idx = static_cast<size_t>(shared_pair_keys[k] / n_surfaces);
      const size_t surf_idx = static_cast<size_t>(shared_pair_keys[k] % n_surfaces);
      if (fully_covered_cells[cell_idx]) {
        continue;
      }
      const double nx = in->surf_normals[surf_idx * 3 + 0];
      const double ny = in->surf_normals[surf_idx * 3 + 1];
      const double nz = in->surf_normals[surf_idx * 3 + 2];
      const double scx = in->surf_centroids[surf_idx * 3 + 0];
      const double scy = in->surf_centroids[surf_idx * 3 + 1];
      const double scz = in->surf_centroids[surf_idx * 3 + 2];

      const size_t cv0 = in->cell_vert_offsets[cell_idx];
      const size_t cv1 = in->cell_vert_offsets[cell_idx + 1];
      bool is_near_plane = true;
      for (size_t v = cv0; v < cv1; ++v) {
        const double d = dot3(in->cell_verts[v * 3 + 0] - scx,
                              in->cell_verts[v * 3 + 1] - scy,
                              in->cell_verts[v * 3 + 2] - scz,
                              nx, ny, nz);
        if (!(std::abs(d) < in->dist_tol)) {
          is_near_plane = false;
          break;
        }
      }
      if (!is_near_plane) {
        continue;
      }

      double ux, uy, uz;
      cross3(nx, ny, nz, 0.0, 0.0, 1.0, ux, uy, uz);
      const double norm_u = std::sqrt(ux * ux + uy * uy + uz * uz);
      if (norm_u > 1e-9) {
        ux /= norm_u;
        uy /= norm_u;
        uz /= norm_u;
      } else {
        ux = 1.0;
        uy = 0.0;
        uz = 0.0;
      }
      double wx, wy, wz;
      cross3(nx, ny, nz, ux, uy, uz, wx, wy, wz);

      const size_t sv0 = in->surf_vert_offsets[surf_idx];
      const size_t sv1 = in->surf_vert_offsets[surf_idx + 1];
      const size_t n_sv = sv1 - sv0;
      outline_2d.resize(n_sv * 2);
      for (size_t i = 0; i < n_sv; ++i) {
        const double dx = in->surf_verts[(sv0 + i) * 3 + 0] - scx;
        const double dy = in->surf_verts[(sv0 + i) * 3 + 1] - scy;
        const double dz = in->surf_verts[(sv0 + i) * 3 + 2] - scz;
        outline_2d[i * 2 + 0] = dx * ux + dy * uy + dz * uz;
        outline_2d[i * 2 + 1] = dx * wx + dy * wy + dz * wz;
      }

      const size_t n_cv = cv1 - cv0;
      bool all_covered = true;
      for (size_t i = 0; i < n_cv; ++i) {
        const double dx = in->cell_verts[(cv0 + i) * 3 + 0] - scx;
        const double dy = in->cell_verts[(cv0 + i) * 3 + 1] - scy;
        const double dz = in->cell_verts[(cv0 + i) * 3 + 2] - scz;
        const double vx2 = dx * ux + dy * uy + dz * uz;
        const double vy2 = dx * wx + dy * wy + dz * wz;

        double min_edge_d = std::numeric_limits<double>::infinity();
        for (size_t e = 0; e < n_sv; ++e) {
          const size_t en = (e + 1 < n_sv) ? (e + 1) : 0;
          const double sx0 = outline_2d[e * 2 + 0];
          const double sy0 = outline_2d[e * 2 + 1];
          const double ex = outline_2d[en * 2 + 0] - sx0;
          const double ey = outline_2d[en * 2 + 1] - sy0;
          const double seg_len_sq = ex * ex + ey * ey;
          double d2;
          if (seg_len_sq < kTriDistEps) {
            d2 = std::hypot(vx2 - sx0, vy2 - sy0);
          } else {
            double frac = ((vx2 - sx0) * ex + (vy2 - sy0) * ey) / seg_len_sq;
            if (frac < 0.0) {
              frac = 0.0;
            } else if (frac > 1.0) {
              frac = 1.0;
            }
            d2 = std::hypot(vx2 - (sx0 + frac * ex), vy2 - (sy0 + frac * ey));
          }
          if (d2 < min_edge_d) {
            min_edge_d = d2;
          }
        }
        if (!(wn_pnpoly_2d_flat(vx2, vy2, outline_2d.data(), n_sv) || (min_edge_d < in->dist_tol))) {
          all_covered = false;
          break;
        }
      }
      if (all_covered) {
        fully_covered_cells[cell_idx] = 1;
      }
    }
  }
  std::vector<uint64_t>().swap(shared_pair_keys);

  std::vector<uint8_t> opaque_contact_cells(n_cells, 0);
  size_t n_contact_cells = 0;
  size_t n_opaque_contact_cells = 0;
  for (size_t c = 0; c < n_cells; ++c) {
    if (contact_cell[c] >= 0) {
      ++n_contact_cells;
      if (in->cell_tau[contact_cell[c]] <= 0.0 && !shared_wall_cells[c]) {
        opaque_contact_cells[c] = 1;
        ++n_opaque_contact_cells;
      }
    }
  }

  // CSR offsets into contact_surf_keys per origin cell for O(1) F2.7 checks
  std::vector<size_t> contact_surf_offsets(n_cells + 1, 0);
  for (size_t k = 0; k < contact_surf_keys.size(); ++k) {
    const size_t orig = static_cast<size_t>(contact_surf_keys[k] / n_surfaces);
    contact_surf_offsets[orig + 1]++;
  }
  for (size_t c = 0; c < n_cells; ++c) {
    contact_surf_offsets[c + 1] += contact_surf_offsets[c];
  }

  // Apply filters F1, F2.4, F2.5, F2.6, F2.7 and build final CSR candidate windows per origin cell
  const size_t n_orig_blocks = (n_cells + kOrigBlockSize - 1) / kOrigBlockSize;
  std::vector<std::vector<CandidateWindow>> block_cands(n_orig_blocks);
  std::vector<size_t> cand_counts(n_cells, 0);

  size_t passed_f1_cnt = 0;
  size_t removed_f24 = 0;
  size_t removed_f25 = 0;
  size_t removed_f26 = 0;
  size_t removed_f27 = 0;

#pragma omp parallel num_threads(n_threads) reduction(+:passed_f1_cnt, removed_f24, removed_f25, removed_f26, removed_f27) if(n_threads > 1)
  {
    std::vector<double> local_az_buf;
    std::vector<uint8_t> local_f26_pass;

#pragma omp for schedule(dynamic, 1)
    for (size_t blk = 0; blk < n_orig_blocks; ++blk) {
      const size_t c0 = blk * kOrigBlockSize;
      const size_t c1 = std::min(c0 + kOrigBlockSize, n_cells);
      std::vector<CandidateWindow>& local_cands = block_cands[blk];

      for (size_t orig_idx = c0; orig_idx < c1; ++orig_idx) {
        const size_t cc0 = cc_offsets[orig_idx];
        const size_t cc1 = cc_offsets[orig_idx + 1];
        const bool pass_f1 = (shared_wall_cells[orig_idx] == 0);
        if (cc0 == cc1) {
          continue;
        }

        if (pass_f1) {
          passed_f1_cnt += (cc1 - cc0);
        }

        // F2.6: compute per-(orig_idx, obs_surf) group pass if vf_limit > 0
        if (in->vf_limit > 0.0) {
          local_f26_pass.assign(cc1 - cc0, 1);
          size_t g_start = cc0;
          while (g_start < cc1) {
            const size_t obs_surf = static_cast<size_t>(in->cell_surface[bucketed_cc[g_start].obs_idx]);
            float g_min_inc = bucketed_cc[g_start].min_inc;
            float g_max_inc = bucketed_cc[g_start].max_inc;
            size_t g_end = g_start + 1;
            while (g_end < cc1 &&
                   static_cast<size_t>(in->cell_surface[bucketed_cc[g_end].obs_idx]) == obs_surf) {
              if (bucketed_cc[g_end].min_inc < g_min_inc) {
                g_min_inc = bucketed_cc[g_end].min_inc;
              }
              if (bucketed_cc[g_end].max_inc > g_max_inc) {
                g_max_inc = bucketed_cc[g_end].max_inc;
              }
              ++g_end;
            }
            const double ox = in->cell_centroids[orig_idx * 3 + 0];
            const double oy = in->cell_centroids[orig_idx * 3 + 1];
            const size_t sv0 = in->surf_vert_offsets[obs_surf];
            const size_t sv1 = in->surf_vert_offsets[obs_surf + 1];
            local_az_buf.resize(sv1 - sv0);
            for (size_t v = sv0; v < sv1; ++v) {
              const double vx = in->surf_verts[v * 3 + 0] - ox;
              const double vy = in->surf_verts[v * 3 + 1] - oy;
              local_az_buf[v - sv0] = py_fmod(kHalfPi - std::atan2(vy, vx), kTwoPi);
            }
            double gaz_min = 0.0;
            double gaz_max = kTwoPi;
            bool gaz_wrap = false;
            largest_gap_azimuth_window(local_az_buf, false, gaz_min, gaz_max, gaz_wrap);

            const double az_span = gaz_max - gaz_min;
            const bool is_full_circle = (gaz_min == 0.0) && (gaz_max == kTwoPi);
            const double delta_az = is_full_circle ? kTwoPi : ((az_span > kPi) ? (kTwoPi - az_span) : az_span);
            const double delta_sin_inc = std::sin(static_cast<double>(g_max_inc)) -
                                         std::sin(static_cast<double>(g_min_inc));
            const double vf_ub = std::max(delta_sin_inc, 0.0) * delta_az / kPi;
            const uint8_t g_pass = !(vf_ub < in->vf_limit) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
            for (size_t k = g_start; k < g_end; ++k) {
              local_f26_pass[k - cc0] = g_pass;
            }
            g_start = g_end;
          }
        }

        const double ocx = in->cell_centroids[orig_idx * 3 + 0];
        const double ocy = in->cell_centroids[orig_idx * 3 + 1];
        const double ocz = in->cell_centroids[orig_idx * 3 + 2];
        const size_t cs0 = contact_surf_offsets[orig_idx];
        const size_t cs1 = contact_surf_offsets[orig_idx + 1];
        const bool opq_contact = (opaque_contact_cells[orig_idx] != 0);
        const size_t prev_sz = local_cands.size();

        for (size_t k = cc0; k < cc1; ++k) {
          const CCPair& p = bucketed_cc[k];
          if (!pass_f1) {
            continue;
          }
          const size_t obs_surf = static_cast<size_t>(in->cell_surface[p.obs_idx]);
          const double obs_faces_orig = dot3(
              ocx - in->surf_centroids[obs_surf * 3 + 0],
              ocy - in->surf_centroids[obs_surf * 3 + 1],
              ocz - in->surf_centroids[obs_surf * 3 + 2],
              in->surf_normals[obs_surf * 3 + 0],
              in->surf_normals[obs_surf * 3 + 1],
              in->surf_normals[obs_surf * 3 + 2]);
          const bool pass_f24 = (obs_faces_orig > kPlaneTol) && (p.in_front != 0);
          if (!pass_f24) {
            ++removed_f24;
            continue;
          }
          const bool pass_f25 = (fully_covered_cells[p.obs_idx] == 0);
          if (!pass_f25) {
            ++removed_f25;
            continue;
          }
          const bool pass_f26 = (in->vf_limit > 0.0) ? (local_f26_pass[k - cc0] != 0) : true;
          if (!pass_f26) {
            ++removed_f26;
            continue;
          }

          bool is_touching_surf = false;
          if (cs0 < cs1) {
            const uint64_t key = static_cast<uint64_t>(orig_idx) * static_cast<uint64_t>(n_surfaces) +
                                 static_cast<uint64_t>(obs_surf);
            for (size_t ck = cs0; ck < cs1; ++ck) {
              if (contact_surf_keys[ck] == key) {
                is_touching_surf = true;
                break;
              }
            }
          }
          const bool pass_f27 = !is_touching_surf && !opq_contact;
          if (!pass_f27) {
            ++removed_f27;
            continue;
          }

          local_cands.push_back(CandidateWindow{
            p.obs_idx,
            p.min_inc,
            p.max_inc,
            p.az_min,
            p.az_max,
            p.az_wrap
          });
        }
        cand_counts[orig_idx] = local_cands.size() - prev_sz;
      }
    }
  }

  std::vector<size_t> cand_offsets(n_cells + 1, 0);
  for (size_t c = 0; c < n_cells; ++c) {
    cand_offsets[c + 1] = cand_offsets[c] + cand_counts[c];
  }
  std::vector<CandidateWindow> candidates(cand_offsets[n_cells]);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t blk = 0; blk < n_orig_blocks; ++blk) {
    const size_t c0 = blk * kOrigBlockSize;
    const std::vector<CandidateWindow>& local_cands = block_cands[blk];
    if (!local_cands.empty()) {
      std::copy(local_cands.begin(), local_cands.end(), candidates.begin() + cand_offsets[c0]);
    }
  }
  {
    std::vector<std::vector<CandidateWindow>>().swap(block_cands);
    std::vector<size_t>().swap(cand_counts);
    std::vector<CCPair>().swap(bucketed_cc);
    std::vector<size_t>().swap(cc_offsets);
    std::vector<uint64_t>().swap(contact_surf_keys);
    std::vector<size_t>().swap(contact_surf_offsets);
  }

  if (in->verbose != 0) {
    std::vector<size_t> cells_per_surface(n_surfaces, 0);
    std::vector<size_t> surface_size(n_surfaces, 0);
    std::vector<uint8_t> shared_wall_surfaces(n_surfaces, 1);
    size_t n_sw_cells = 0;
    size_t n_fc_cells = 0;
    for (size_t c = 0; c < n_cells; ++c) {
      const size_t s = static_cast<size_t>(in->cell_surface[c]);
      surface_size[s]++;
      if (shared_wall_cells[c]) {
        ++n_sw_cells;
      } else {
        cells_per_surface[s]++;
        shared_wall_surfaces[s] = 0;
      }
      if (fully_covered_cells[c]) {
        ++n_fc_cells;
      }
    }
    size_t n_sw_surfaces = 0;
    for (size_t s = 0; s < n_surfaces; ++s) {
      if (shared_wall_surfaces[s]) {
        ++n_sw_surfaces;
      }
    }
    size_t n_invalid_cells = 0;
    for (size_t c = 0; c < n_cells; ++c) {
      if (!cell_is_valid[c]) {
        ++n_invalid_cells;
      }
    }

    const size_t n_pairs = n_cells * n_cells;
    const size_t removed_f1 = n_sw_cells * n_cells;
    size_t removed_f21 = 0;
    size_t removed_f22 = 0;
    size_t n_visible = 0;
    for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
      const size_t cps = cells_per_surface[orig_s];
      removed_f21 += cps * surface_size[orig_s];
      for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
        if (orig_s == obs_s) {
          continue;
        }
        if (visibility_mask[orig_s * n_surfaces + obs_s]) {
          n_visible += cps * surface_size[obs_s];
        } else {
          removed_f22 += cps * surface_size[obs_s];
        }
      }
    }
    const size_t removed_f23 = n_visible - passed_f1_cnt;
    const size_t remaining = candidates.size();

    auto print_pct = [n_pairs](size_t count) -> void {
      if (n_pairs > 0) {
        std::printf("(%6.2f%%)", 100.0 * static_cast<double>(count) / static_cast<double>(n_pairs));
      } else {
        std::printf("(    N/A)");
      }
    };

    std::printf("    [obstacle_precalculation] Surfaces: %zu (%zu made only of shared-wall cells); "
                "cells: %zu (%zu shared-wall cells, %zu of them fully covered; %zu cells with a "
                "contact cell, %zu of them opaque)\n",
                n_surfaces, n_sw_surfaces, n_cells, n_sw_cells, n_fc_cells,
                n_contact_cells, n_opaque_contact_cells);
    std::printf("    [obstacle_precalculation] Patches: %zu (%zu sky, %zu sink)\n",
                n_patches, n_sky_patches, n_patches - n_sky_patches);
    if (n_invalid_cells > 0) {
      std::printf("    [obstacle_precalculation] WARNING: %zu cell(s) have no valid centroid "
                  "(polygon not triangulated) and are excluded from every pair\n", n_invalid_cells);
    }
    std::printf("    [obstacle_precalculation] (origin cell, obstacle cell) pairs removed by each filter, "
                "each pair attributed to the first one that applies:\n");

    struct StatRow { const char* tag; const char* name; size_t count; bool is_neg; };
    const StatRow rows[] = {
      {"",     "All pairs:",                                  n_pairs,      false},
      {"F1",   "Origin cell is a shared wall:",               removed_f1,   true},
      {"F2.1", "Same surface:",                               removed_f21,  true},
      {"F2.2", "Surfaces not mutually visible:",              removed_f22,  true},
      {"F2.3", "Obstacle cell beyond max_distance:",          removed_f23,  true},
      {"F2.4", "Cells not mutually visible:",                 removed_f24,  true},
      {"F2.5", "Fully covered shared-wall cells:",            removed_f25,  true},
      {"F2.6", "View-factor bound below vf_limit:",           removed_f26,  true},
      {"F2.7", "Touching surfaces and opaque contact cells:", removed_f27,  true},
      {"",     "Remaining for ray tracing:",                  remaining,    false},
    };
    for (const StatRow& r : rows) {
      char num_buf[32];
      if (r.is_neg) {
        std::snprintf(num_buf, sizeof(num_buf), "-%zu", r.count);
      } else {
        std::snprintf(num_buf, sizeof(num_buf), "%zu", r.count);
      }
      std::printf("      %4s  %-48s%16s  ", r.tag, r.name, num_buf);
      print_pct(r.count);
      std::printf("\n");
    }
    std::printf("\n");
  }

  // Free precalculation temporary arrays not needed by ray tracing
  {
    std::vector<uint8_t>().swap(visibility_mask);
    std::vector<uint8_t>().swap(compare_surfaces);
    std::vector<size_t>().swap(surf_valid_cell_offsets);
    std::vector<size_t>().swap(surf_valid_cells);
    std::vector<size_t>().swap(comp_orig_surf_offsets);
    std::vector<size_t>().swap(comp_orig_surfs);
    std::vector<uint8_t>().swap(fully_covered_cells);
    std::vector<uint8_t>().swap(opaque_contact_cells);
  }

  const auto t_obs_end = std::chrono::steady_clock::now();
  out->obstacles_time_seconds = std::chrono::duration<double>(t_obs_end - t_prep_end).count();

  // =========================================================================
  // Stage 4: ray_tracing
  // =========================================================================
  std::vector<size_t> patch_order(n_patches);
  for (size_t p = 0; p < n_patches; ++p) {
    patch_order[p] = p;
  }
  std::stable_sort(patch_order.begin(), patch_order.end(), [&](size_t a, size_t b) {
    if (beta_all[a] != beta_all[b]) {
      return beta_all[a] < beta_all[b];
    }
    return phi_all[a] < phi_all[b];
  });

  std::vector<double> sorted_elevation(n_patches);
  std::vector<double> sorted_azimuth(n_patches);
  for (size_t q = 0; q < n_patches; ++q) {
    const size_t p = patch_order[q];
    sorted_elevation[q] = beta_all[p];
    sorted_azimuth[q] = phi_all[p];
  }

  std::vector<size_t> band_start;
  std::vector<size_t> band_end;
  std::vector<double> band_elevation;
  for (size_t q = 0; q < n_patches; ) {
    const double elev = sorted_elevation[q];
    size_t q_end = q + 1;
    while (q_end < n_patches && sorted_elevation[q_end] == elev) {
      ++q_end;
    }
    band_start.push_back(q);
    band_end.push_back(q_end);
    band_elevation.push_back(elev);
    q = q_end;
  }

  std::vector<double> band_key(n_patches);
  for (size_t b = 0; b < band_start.size(); ++b) {
    const double prefix = static_cast<double>(b) * 10.0;
    for (size_t q = band_start[b]; q < band_end[b]; ++q) {
      band_key[q] = prefix + sorted_azimuth[q];
    }
  }

  // Precompute barycentric CSR over real triangles of every cell
  const size_t total_tris = in->cell_tri_offsets[n_cells];
  std::vector<TriBaryCSR> tris_csr(total_tris);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t t = 0; t < total_tris; ++t) {
    const double* tri = in->cell_tris + t * 9;
    TriBaryCSR& tb = tris_csr[t];
    tb.ax = tri[0]; tb.ay = tri[1]; tb.az = tri[2];
    tb.ux = tri[3] - tb.ax; tb.uy = tri[4] - tb.ay; tb.uz = tri[5] - tb.az;
    tb.vx = tri[6] - tb.ax; tb.vy = tri[7] - tb.ay; tb.vz = tri[8] - tb.az;
    tb.uu = dot3(tb.ux, tb.uy, tb.uz, tb.ux, tb.uy, tb.uz);
    tb.uv = dot3(tb.ux, tb.uy, tb.uz, tb.vx, tb.vy, tb.vz);
    tb.vv = dot3(tb.vx, tb.vy, tb.vz, tb.vx, tb.vy, tb.vz);
    const double det = tb.uu * tb.vv - tb.uv * tb.uv;
    if (std::abs(det) >= 1e-10) {
      tb.denom = det;
      tb.valid = 1;
    } else {
      tb.denom = 1.0;
      tb.valid = 0;
    }
  }

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < n_cells; ++c) {
    out->is_shared_wall[c] = shared_wall_cells[c] ? 1 : 0;
  }

  size_t n_rt_candidates = 0;
  size_t n_rt_candidates_in_window = 0;
  size_t n_rt_checks = 0;
  size_t n_rt_hits = 0;

  auto trace_cell = [&](size_t origin_idx,
                        RtThreadScratch& sc,
                        size_t& loc_rt_cands,
                        size_t& loc_rt_in_win,
                        size_t& loc_rt_checks,
                        size_t& loc_rt_hits) {
    int32_t* lbl_row = out->viewed_labels + origin_idx * n_patches;
    float* tau_row = out->transmissivity_patches + origin_idx * n_patches;

    if (shared_wall_cells[origin_idx]) {
      for (size_t p = 0; p < n_patches; ++p) {
        lbl_row[p] = HIPATIA_LABEL_NONE;
        tau_row[p] = 0.0f;
      }
      return;
    }

    const bool has_contact = (contact_cell[origin_idx] >= 0);
    if (has_contact) {
      const int32_t touching = contact_cell[origin_idx];
      const double touch_tau = in->cell_tau[touching];
      for (size_t p = 0; p < n_patches; ++p) {
        if (lbl_row[p] != HIPATIA_LABEL_SELF) {
          lbl_row[p] = touching;
          tau_row[p] = static_cast<float>(static_cast<double>(tau_row[p]) * touch_tau);
        }
      }
    }

    const size_t c_start = cand_offsets[origin_idx];
    const size_t c_end = cand_offsets[origin_idx + 1];
    const size_t num_cands = c_end - c_start;
    loc_rt_cands += num_cands;
    if (num_cands == 0) {
      return;
    }

    const double ox = in->cell_centroids[origin_idx * 3 + 0];
    const double oy = in->cell_centroids[origin_idx * 3 + 1];
    const double oz = in->cell_centroids[origin_idx * 3 + 2];

    sc.cand_cache.resize(num_cands);
    if (in->verbose != 0) {
      sc.cand_in_win.assign(num_cands, 0);
    }
    sc.wrap_r1_end.clear();

    bool any_in_window = false;
    bool any_wrap = false;
    for (size_t ci = 0; ci < num_cands; ++ci) {
      const CandidateWindow& cw = candidates[c_start + ci];
      CandBandCache& cc = sc.cand_cache[ci];
      const double min_inc = static_cast<double>(cw.min_inc);
      const double max_inc = static_cast<double>(cw.max_inc);
      cc.b_first = static_cast<size_t>(
          std::lower_bound(band_elevation.begin(), band_elevation.end(), min_inc - kFrustumTol) -
          band_elevation.begin());
      cc.b_last = static_cast<size_t>(
          std::upper_bound(band_elevation.begin(), band_elevation.end(), max_inc + kFrustumTol) -
          band_elevation.begin());
      cc.obs_idx = cw.obs_idx;
      cc.obs_surf = in->cell_surface[cw.obs_idx];
      cc.az_min = cw.az_min;
      cc.az_max = cw.az_max;
      cc.az_wrap = cw.az_wrap;
      if (cw.az_wrap) {
        any_wrap = true;
      }
      const size_t os = static_cast<size_t>(cc.obs_surf);
      cc.h = dot3(in->surf_normals[os * 3 + 0],
                  in->surf_normals[os * 3 + 1],
                  in->surf_normals[os * 3 + 2],
                  ox, oy, oz) - plane_offset[os];
    }

    sc.hits.clear();

    auto process_patch_range = [&](size_t ci, const CandBandCache& cc, size_t r_start, size_t r_end) {
      const size_t os = static_cast<size_t>(cc.obs_surf);
      const double nx = in->surf_normals[os * 3 + 0];
      const double ny = in->surf_normals[os * 3 + 1];
      const double nz = in->surf_normals[os * 3 + 2];
      const size_t obs_tri0 = in->cell_tri_offsets[cc.obs_idx];
      const size_t obs_tri1 = in->cell_tri_offsets[cc.obs_idx + 1];
      const uint64_t hit_surf_offset = static_cast<uint64_t>(os);

      for (size_t q = r_start; q < r_end; ++q) {
        const size_t patch = patch_order[q];
        if (lbl_row[patch] == HIPATIA_LABEL_SELF) {
          continue;
        }
        any_in_window = true;
        if (in->verbose != 0) {
          sc.cand_in_win[ci] = 1;
        }

        const double ax = out->a_all[patch * 3 + 0];
        const double ay = out->a_all[patch * 3 + 1];
        const double az = out->a_all[patch * 3 + 2];
        const double a_dot_n = ax * nx + ay * ny + az * nz;
        if (!(a_dot_n < -1e-10)) {
          continue;
        }
        ++loc_rt_checks;

        const double t = cc.h / (-a_dot_n);
        const double px = ox + t * ax;
        const double py = oy + t * ay;
        const double pz = oz + t * az;

        bool inside = false;
        for (size_t tid = obs_tri0; tid < obs_tri1; ++tid) {
          const TriBaryCSR& tb = tris_csr[tid];
          if (!tb.valid) {
            continue;
          }
          const double wx = px - tb.ax;
          const double wy = py - tb.ay;
          const double wz = pz - tb.az;
          const double wu = wx * tb.ux + wy * tb.uy + wz * tb.uz;
          const double wv = wx * tb.vx + wy * tb.vy + wz * tb.vz;
          const double r = (tb.vv * wu - tb.uv * wv) / tb.denom;
          const double s = (tb.uu * wv - tb.uv * wu) / tb.denom;
          if (r >= -kTriEdgeTol && s >= -kTriEdgeTol && (r + s) <= 1.0 + kTriEdgeTol) {
            inside = true;
            break;
          }
        }
        if (inside) {
          const uint64_t key = static_cast<uint64_t>(patch) * static_cast<uint64_t>(n_surfaces) +
                               hit_surf_offset;
          sc.hits.push_back(RayHit{key, static_cast<int32_t>(patch), cc.obs_idx, t});
        }
      }
    };

    // Pass 1 (run1 for all candidates and their bands)
    for (size_t ci = 0; ci < num_cands; ++ci) {
      const CandBandCache& cc = sc.cand_cache[ci];
      const double az_min = static_cast<double>(cc.az_min);
      const double az_max = static_cast<double>(cc.az_max);
      const bool wrap = (cc.az_wrap != 0);
      for (size_t b = cc.b_first; b < cc.b_last; ++b) {
        const size_t b_s = band_start[b];
        const size_t b_e = band_end[b];
        const double prefix = static_cast<double>(b) * 10.0;
        const double k_min = prefix + az_min;
        const double k_max = prefix + az_max;

        size_t r1_s;
        size_t r1_e;
        if (wrap) {
          r1_s = b_s;
          r1_e = static_cast<size_t>(
              std::upper_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_min + kFrustumTol) -
              band_key.begin());
          sc.wrap_r1_end.push_back(r1_e);
        } else {
          r1_s = static_cast<size_t>(
              std::lower_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_min - kFrustumTol) -
              band_key.begin());
          r1_e = static_cast<size_t>(
              std::upper_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_max + kFrustumTol) -
              band_key.begin());
        }
        if (r1_s < r1_e) {
          process_patch_range(ci, cc, r1_s, r1_e);
        }
      }
    }

    // Pass 2 (run2 for wrapped azimuth candidates)
    if (any_wrap) {
      size_t wrap_pos = 0;
      for (size_t ci = 0; ci < num_cands; ++ci) {
        const CandBandCache& cc = sc.cand_cache[ci];
        if (!cc.az_wrap) {
          continue;
        }
        const double az_max = static_cast<double>(cc.az_max);
        for (size_t b = cc.b_first; b < cc.b_last; ++b) {
          const size_t b_s = band_start[b];
          const size_t b_e = band_end[b];
          const size_t r1_e = sc.wrap_r1_end[wrap_pos++];
          const double k_max = static_cast<double>(b) * 10.0 + az_max;
          size_t r2_s = static_cast<size_t>(
              std::lower_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_max - kFrustumTol) -
              band_key.begin());
          if (r2_s < r1_e) {
            r2_s = r1_e;
          }
          if (r2_s < b_e) {
            process_patch_range(ci, cc, r2_s, b_e);
          }
        }
      }
    }

    if (in->verbose != 0) {
      for (size_t ci = 0; ci < num_cands; ++ci) {
        if (sc.cand_in_win[ci]) {
          ++loc_rt_in_win;
        }
      }
    }

    if (!any_in_window || sc.hits.empty()) {
      return;
    }

    // Group by (patch, surface) preserving Pass-1-before-Pass-2 order on ties
    std::stable_sort(sc.hits.begin(), sc.hits.end(), [](const RayHit& a, const RayHit& b) {
      return a.key < b.key;
    });

    size_t idx = 0;
    while (idx < sc.hits.size()) {
      const int32_t patch = sc.hits[idx].patch;
      double best_t = std::numeric_limits<double>::infinity();
      int32_t best_obs = -1;

      while (idx < sc.hits.size() && sc.hits[idx].patch == patch) {
        const uint64_t cur_key = sc.hits[idx].key;
        const int32_t first_obs = sc.hits[idx].obs;
        const double first_t = sc.hits[idx].t;
        ++loc_rt_hits;

        const size_t p_idx = static_cast<size_t>(patch);
        tau_row[p_idx] = static_cast<float>(
            static_cast<double>(tau_row[p_idx]) * in->cell_tau[first_obs]);

        if (first_t < best_t) {
          best_t = first_t;
          best_obs = first_obs;
        }

        while (idx < sc.hits.size() && sc.hits[idx].key == cur_key) {
          ++idx;
        }
      }

      if (!has_contact && best_obs >= 0) {
        lbl_row[static_cast<size_t>(patch)] = best_obs;
      }
    }
  };

  if (n_threads <= 1) {
    RtThreadScratch sc;
    for (size_t origin_idx = 0; origin_idx < n_cells; ++origin_idx) {
      trace_cell(origin_idx, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
    }
  } else if (sched_mode == HIPATIA_OMP_SCHED_STATIC) {
    if (chunk_arg <= 0) {
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
      {
        RtThreadScratch sc;
#pragma omp for schedule(static)
        for (size_t origin_idx = 0; origin_idx < n_cells; ++origin_idx) {
          trace_cell(origin_idx, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
        }
      }
    } else {
      const int eff_chunk = chunk_arg;
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
      {
        RtThreadScratch sc;
#pragma omp for schedule(static, eff_chunk)
        for (size_t origin_idx = 0; origin_idx < n_cells; ++origin_idx) {
          trace_cell(origin_idx, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
        }
      }
    }
  } else if (sched_mode == HIPATIA_OMP_SCHED_GUIDED) {
    const int eff_chunk = (chunk_arg > 0) ? chunk_arg : 1;
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
    {
      RtThreadScratch sc;
#pragma omp for schedule(guided, eff_chunk)
      for (size_t origin_idx = 0; origin_idx < n_cells; ++origin_idx) {
        trace_cell(origin_idx, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
      }
    }
  } else {
    const int eff_chunk = (chunk_arg > 0) ? chunk_arg : kDefaultRtChunk;
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
    {
      RtThreadScratch sc;
#pragma omp for schedule(dynamic, eff_chunk)
      for (size_t origin_idx = 0; origin_idx < n_cells; ++origin_idx) {
        trace_cell(origin_idx, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
      }
    }
  }

  if (in->verbose != 0) {
    const size_t n_no_window = n_rt_candidates - n_rt_candidates_in_window;
    auto print_rt_pct = [n_rt_candidates](size_t val) -> void {
      if (n_rt_candidates > 0) {
        std::printf("(%6.2f%%)", 100.0 * static_cast<double>(val) / static_cast<double>(n_rt_candidates));
      } else {
        std::printf("(N/A)");
      }
    };
    char no_win_buf[32];
    std::snprintf(no_win_buf, sizeof(no_win_buf), "-%zu", n_no_window);
    std::printf("    [ray_tracing] Candidate (origin cell, obstacle cell) pairs, from obstacles_precalculation: %zu\n",
                n_rt_candidates);
    std::printf("      %4s  %-52s%12s  ", "F3", "No patch direction inside the window of the cell:", no_win_buf);
    print_rt_pct(n_no_window);
    std::printf("\n");
    std::printf("      %4s  %-52s%12zu  ", "", "Checked:", n_rt_candidates_in_window);
    print_rt_pct(n_rt_candidates_in_window);
    std::printf("\n");
    std::printf("    [ray_tracing] (origin cell, obstacle cell, patch) checks: %zu, of which hits: %zu\n\n",
                n_rt_checks, n_rt_hits);
  }

  // Free ray-tracing scratch arrays before view factors
  {
    std::vector<CandidateWindow>().swap(candidates);
    std::vector<size_t>().swap(cand_offsets);
    std::vector<TriBaryCSR>().swap(tris_csr);
    std::vector<size_t>().swap(patch_order);
    std::vector<double>().swap(sorted_elevation);
    std::vector<double>().swap(sorted_azimuth);
    std::vector<size_t>().swap(band_start);
    std::vector<size_t>().swap(band_end);
    std::vector<double>().swap(band_elevation);
    std::vector<double>().swap(band_key);
    std::vector<uint8_t>().swap(shared_wall_cells);
    std::vector<int32_t>().swap(contact_cell);
  }

  const auto t_rt_end = std::chrono::steady_clock::now();
  out->ray_tracing_time_seconds = std::chrono::duration<double>(t_rt_end - t_obs_end).count();

  // =========================================================================
  // Stage 5 & 6: Fused calculate_weights_sky_patches + calculate_view_factors
  // =========================================================================
  const size_t vf_stride = n_cells + 2;

  std::vector<size_t> sky_indices;
  sky_indices.reserve(n_sky_patches);
  for (size_t p = 0; p < n_patches; ++p) {
    if (out->patch_data[p * 4 + 2] > 0.0) {
      sky_indices.push_back(p);
    }
  }
  const size_t n_sky_actual = sky_indices.size();

  // Compute view_factors row-by-row in parallel (including first-touch zero initialization)
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < n_cells; ++c) {
    const double nx = in->cell_normals[c * 3 + 0];
    const double ny = in->cell_normals[c * 3 + 1];
    const double nz = in->cell_normals[c * 3 + 2];
    const int32_t* lbl_row = out->viewed_labels + c * n_patches;
    float* vf_row = out->view_factors + c * vf_stride;
    std::fill_n(vf_row, vf_stride, 0.0f);

    double sink_acc = 0.0;
    double sky_acc = 0.0;

    for (size_t p = 0; p < n_patches; ++p) {
      const int32_t lbl = lbl_row[p];
      if (lbl == HIPATIA_LABEL_SELF || lbl == HIPATIA_LABEL_NONE) {
        continue;
      }
      const double ax = out->a_all[p * 3 + 0];
      const double ay = out->a_all[p * 3 + 1];
      const double az = out->a_all[p * 3 + 2];
      const double dot_val = ax * nx + ay * ny + az * nz;
      const double cos_angle = (dot_val > 0.0) ? dot_val : 0.0;
      const double contrib = 4.0 * out->patch_data[p * 4 + 3] * cos_angle;

      if (lbl == HIPATIA_LABEL_SINK) {
        sink_acc += contrib;
      } else if (lbl == HIPATIA_LABEL_SKY) {
        sky_acc += contrib;
      } else if (lbl >= 0 && static_cast<size_t>(lbl) < n_cells) {
        const size_t col = static_cast<size_t>(lbl);
        vf_row[col] = static_cast<float>(static_cast<double>(vf_row[col]) + contrib);
      }
    }

    vf_row[n_cells] = static_cast<float>(sink_acc);
    vf_row[n_cells + 1] = static_cast<float>(sky_acc);
  }

  // Compute weights_sky_patches row-major (sky_idx * n_cells + cell_idx) with [E, U, -N] axes
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t sky_idx = 0; sky_idx < n_sky_actual; ++sky_idx) {
    const size_t p = sky_indices[sky_idx];
    const double px = out->a_all[p * 3 + 0];
    const double py = out->a_all[p * 3 + 2];
    const double pz = -out->a_all[p * 3 + 1];
    const double omega = out->patch_data[p * 4 + 3] * 4.0 * kPi;
    double* w_row = out->weights_sky_patches + sky_idx * n_cells;

    for (size_t c = 0; c < n_cells; ++c) {
      if (out->viewed_labels[c * n_patches + p] == HIPATIA_LABEL_SKY) {
        const double nx = in->cell_normals[c * 3 + 0];
        const double ny = in->cell_normals[c * 3 + 2];
        const double nz = -in->cell_normals[c * 3 + 1];
        const double d = nx * px + ny * py + nz * pz;
        w_row[c] = (d > 0.0) ? (d * omega) : 0.0;
      } else {
        w_row[c] = 0.0;
      }
    }
  }
  if (n_sky_actual < n_sky_patches) {
    std::fill(out->weights_sky_patches + n_sky_actual * n_cells,
              out->weights_sky_patches + n_sky_patches * n_cells,
              0.0);
  }

  const auto t_end = std::chrono::steady_clock::now();
  out->view_factors_weights_time_seconds = std::chrono::duration<double>(t_end - t_rt_end).count();
  out->proc_time_seconds = std::chrono::duration<double>(t_end - t_start).count();
  return 0;
}

static int bcast_view_outputs_world(HipatiaViewOutput* out,
                                    size_t n_cells,
                                    size_t n_patches,
                                    int world_rank,
                                    double& comm_time) {
  const size_t n_sky_patches = n_patches / 2;
  const size_t vf_stride = n_cells + 2;
  double timings[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  if (world_rank == 0 && out != nullptr) {
    timings[0] = out->proc_time_seconds;
    timings[1] = out->patches_prepare_time_seconds;
    timings[2] = out->obstacles_time_seconds;
    timings[3] = out->ray_tracing_time_seconds;
    timings[4] = out->view_factors_weights_time_seconds;
  }
  int rc = 0;
  rc = hipatia_mpi::mpi_bcast_bytes(out->patch_data, n_patches * 4 * sizeof(double), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->a_all, n_patches * 3 * sizeof(double), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->cosine_zenith_patches, n_patches * sizeof(double), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->is_shared_wall, n_cells * sizeof(uint8_t), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->viewed_labels, n_cells * n_patches * sizeof(int32_t), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->transmissivity_patches, n_cells * n_patches * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->weights_sky_patches, n_sky_patches * n_cells * sizeof(double), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->view_factors, n_cells * vf_stride * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(timings, sizeof(timings), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0 && world_rank != 0 && out != nullptr) {
    out->proc_time_seconds = timings[0];
    out->patches_prepare_time_seconds = timings[1];
    out->obstacles_time_seconds = timings[2];
    out->ray_tracing_time_seconds = timings[3];
    out->view_factors_weights_time_seconds = timings[4];
  }
  return rc;
}

int hipatia_view_run_mpi(const HipatiaViewInput* in,
                         HipatiaViewOutput* out,
                         int strategy,
                         int gather_to_all,
                         double* out_comm_seconds) {
  if (out_comm_seconds != nullptr) {
    *out_comm_seconds = 0.0;
  }

  hipatia_mpi::VrCommContext ctx;
  const int rc_comm = hipatia_mpi::acquire_vr_comm(strategy, ctx);
  if (rc_comm != 0) {
    return rc_comm;
  }

  if (ctx.world_size <= 1) {
    hipatia_mpi::release_vr_comm(ctx);
    return hipatia_view_run(in, out);
  }

  hipatia_mpi::MpiViewRadCache& cache = hipatia_mpi::view_rad_cache();
  cache.clear();

  const bool world_bcast_needed =
      (gather_to_all != 0) && (strategy == HIPATIA_MPI_STRATEGY_DAG_SPLIT) && (ctx.world_size > 1);
  double comm_time = 0.0;

  if (ctx.vr_rank < 0) {
    int rc = 0;
    if (world_bcast_needed) {
      if (in == nullptr || out == nullptr) {
        return -1;
      }
      if (out->patch_data == nullptr || out->a_all == nullptr ||
          out->cosine_zenith_patches == nullptr || out->is_shared_wall == nullptr ||
          out->viewed_labels == nullptr || out->transmissivity_patches == nullptr ||
          out->weights_sky_patches == nullptr || out->view_factors == nullptr) {
        return -3;
      }
      const size_t n_patches = hipatia_view_patch_count(in->n_bands, in->band_growth);
      rc = bcast_view_outputs_world(out, in->n_cells, n_patches, ctx.world_rank, comm_time);
    }
    if (out_comm_seconds != nullptr) {
      *out_comm_seconds = comm_time;
    }
    return rc;
  }

  if (ctx.vr_size == 1) {
    int rc = hipatia_view_run(in, out);
    if (rc == 0) {
      const size_t n_cells = in->n_cells;
      const size_t n_patches = hipatia_view_patch_count(in->n_bands, in->band_growth);
      const size_t vf_stride = n_cells + 2;
      cache.valid = true;
      cache.n_cells = n_cells;
      cache.n_patches = n_patches;
      cache.c_start = 0;
      cache.c_end = n_cells;
      cache.patch_data.assign(out->patch_data, out->patch_data + n_patches * 4);
      cache.a_all.assign(out->a_all, out->a_all + n_patches * 3);
      cache.transmissivity_local.assign(out->transmissivity_patches,
                                        out->transmissivity_patches + n_cells * n_patches);
      cache.view_factors.assign(out->view_factors, out->view_factors + n_cells * vf_stride);
      if (world_bcast_needed) {
        rc = bcast_view_outputs_world(out, n_cells, n_patches, ctx.world_rank, comm_time);
      }
    }
    hipatia_mpi::release_vr_comm(ctx);
    if (out_comm_seconds != nullptr) {
      *out_comm_seconds = comm_time;
    }
    return rc;
  }

  // Distributed execution over ctx.vr_size >= 2 ranks
  if (in == nullptr) {
    hipatia_mpi::release_vr_comm(ctx);
    return -1;
  }
  const bool use_world_gather_then_bcast = world_bcast_needed;
  const bool is_receiver =
      (ctx.vr_rank == 0) || ((gather_to_all != 0) && !use_world_gather_then_bcast);
  const bool need_out_ptrs = is_receiver || use_world_gather_then_bcast;

  if (need_out_ptrs && out == nullptr) {
    hipatia_mpi::release_vr_comm(ctx);
    return -1;
  }
  if (in->n_surfaces == 0 || in->n_cells == 0 || in->n_bands == 0 || in->band_growth == 0) {
    hipatia_mpi::release_vr_comm(ctx);
    return -2;
  }
  if (in->surf_centroids == nullptr || in->surf_normals == nullptr ||
      in->surf_azimuth == nullptr || in->surf_zenith == nullptr ||
      in->surf_vert_offsets == nullptr ||
      in->cell_surface == nullptr || in->cell_centroids == nullptr ||
      in->cell_normals == nullptr || in->cell_tau == nullptr ||
      in->cell_vert_offsets == nullptr || in->cell_tri_offsets == nullptr) {
    hipatia_mpi::release_vr_comm(ctx);
    return -3;
  }
  if (need_out_ptrs &&
      (out->patch_data == nullptr || out->a_all == nullptr ||
       out->cosine_zenith_patches == nullptr || out->is_shared_wall == nullptr ||
       out->viewed_labels == nullptr || out->transmissivity_patches == nullptr ||
       out->weights_sky_patches == nullptr || out->view_factors == nullptr)) {
    hipatia_mpi::release_vr_comm(ctx);
    return -3;
  }

  const size_t n_surfaces = in->n_surfaces;
  const size_t n_cells = in->n_cells;
  const size_t n_bands = in->n_bands;
  const size_t band_growth = in->band_growth;

  if (in->surf_vert_offsets[n_surfaces] > 0 && in->surf_verts == nullptr) {
    hipatia_mpi::release_vr_comm(ctx);
    return -4;
  }
  if (in->cell_vert_offsets[n_cells] > 0 && in->cell_verts == nullptr) {
    hipatia_mpi::release_vr_comm(ctx);
    return -5;
  }
  if (in->cell_tri_offsets[n_cells] > 0 && in->cell_tris == nullptr) {
    hipatia_mpi::release_vr_comm(ctx);
    return -6;
  }
  for (size_t c = 0; c < n_cells; ++c) {
    const int32_t s = in->cell_surface[c];
    if (s < 0 || static_cast<size_t>(s) >= n_surfaces) {
      hipatia_mpi::release_vr_comm(ctx);
      return -7;
    }
    if (c > 0 && s < in->cell_surface[c - 1]) {
      hipatia_mpi::release_vr_comm(ctx);
      return -8;
    }
  }

  const size_t n_patches = hipatia_view_patch_count(n_bands, band_growth);
  const size_t kMaxInt32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
  if (n_cells > kMaxInt32 || n_patches > kMaxInt32 || n_patches == 0) {
    hipatia_mpi::release_vr_comm(ctx);
    return -9;
  }

  const int n_threads = hipatia_mpi::resolve_safe_omp_threads(in->num_threads);
  int sched_mode = in->omp_schedule;
  if (sched_mode < HIPATIA_OMP_SCHED_DEFAULT || sched_mode > HIPATIA_OMP_SCHED_GUIDED) {
    sched_mode = HIPATIA_OMP_SCHED_DEFAULT;
  }
  const int chunk_arg = in->omp_chunk_size;

  size_t c_start = 0;
  size_t c_end = 0;
  hipatia_mpi::partition_range(n_cells, ctx.vr_rank, ctx.vr_size, c_start, c_end);
  const size_t n_local = c_end - c_start;

  std::vector<size_t> rank_cell_counts(static_cast<size_t>(ctx.vr_size), 0);
  for (int r = 0; r < ctx.vr_size; ++r) {
    size_t rb = 0;
    size_t re = 0;
    hipatia_mpi::partition_range(n_cells, r, ctx.vr_size, rb, re);
    rank_cell_counts[static_cast<size_t>(r)] = re - rb;
  }

  if (out != nullptr) {
    out->proc_time_seconds = 0.0;
    out->patches_prepare_time_seconds = 0.0;
    out->obstacles_time_seconds = 0.0;
    out->ray_tracing_time_seconds = 0.0;
    out->view_factors_weights_time_seconds = 0.0;
  }

  const auto t_start = std::chrono::steady_clock::now();

  // Stage 1: create_patches (replicated tiny metadata)
  const size_t n_sky_patches = n_patches / 2;
  const double h0 = 1.0 / (1.0 + 0.5 * static_cast<double>(band_growth) *
                                     static_cast<double>(n_bands) *
                                     static_cast<double>(n_bands - 1));

  std::vector<double> Hs(n_bands);
  double cum_h = 0.0;
  for (size_t k = 0; k < n_bands; ++k) {
    const double hk = (k > 0) ? (static_cast<double>(band_growth) * static_cast<double>(k) * h0) : h0;
    cum_h += hk;
    Hs[k] = cum_h;
  }

  std::vector<double> betas(n_bands + 1);
  betas[0] = std::asin(1.0);
  for (size_t k = 0; k < n_bands; ++k) {
    betas[k + 1] = std::asin(1.0 - Hs[k]);
  }

  std::vector<double> phi_all;
  std::vector<double> beta_all;
  phi_all.reserve(n_patches);
  beta_all.reserve(n_patches);

  for (int hemi = 0; hemi < 2; ++hemi) {
    const double hemi_sign = (hemi == 0) ? 1.0 : -1.0;
    for (size_t k = 0; k < n_bands; ++k) {
      if (k == 0) {
        phi_all.push_back(0.0);
        beta_all.push_back(hemi_sign * kHalfPi);
        continue;
      }
      const size_t n_div = band_growth * k;
      const double delta_phi = kTwoPi / static_cast<double>(n_div);
      const double beta_cen = hemi_sign * (betas[k] + betas[k + 1]) * 0.5;
      for (size_t j = 1; j <= n_div; ++j) {
        const double phi_cen = static_cast<double>(j - 1) * delta_phi + 0.5 * delta_phi;
        phi_all.push_back(phi_cen);
        beta_all.push_back(beta_cen);
      }
    }
  }

  std::vector<double> patch_data_vec(n_patches * 4);
  std::vector<double> a_all_vec(n_patches * 3);
  std::vector<double> cos_z_vec(n_patches);
  const double af_rounded = std::nearbyint((1.0 / static_cast<double>(n_patches)) * 1e6) * 1e-6;
  for (size_t p = 0; p < n_patches; ++p) {
    const double phi = phi_all[p];
    const double beta = beta_all[p];
    const double cos_b = std::cos(beta);
    const double sin_b = std::sin(beta);
    a_all_vec[p * 3 + 0] = std::sin(phi) * cos_b;
    a_all_vec[p * 3 + 1] = std::cos(phi) * cos_b;
    a_all_vec[p * 3 + 2] = sin_b;
    cos_z_vec[p] = sin_b;
    patch_data_vec[p * 4 + 0] = static_cast<double>(p + 1);
    patch_data_vec[p * 4 + 1] = phi;
    patch_data_vec[p * 4 + 2] = beta;
    patch_data_vec[p * 4 + 3] = af_rounded;
  }
  if (is_receiver) {
    std::copy(patch_data_vec.begin(), patch_data_vec.end(), out->patch_data);
    std::copy(a_all_vec.begin(), a_all_vec.end(), out->a_all);
    std::copy(cos_z_vec.begin(), cos_z_vec.end(), out->cosine_zenith_patches);
  }

  // Stage 2: prepare_cells (only local rows [c_start, c_end))
  std::vector<double> az_patches_rad(n_patches);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t p = 0; p < n_patches; ++p) {
    az_patches_rad[p] = py_fmod(kPi - phi_all[p], kTwoPi);
  }

  std::vector<uint8_t> self_mask(n_surfaces * n_patches, 0);
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) if(n_threads > 1)
  for (size_t s = 0; s < n_surfaces; ++s) {
    const double az_surf = py_fmod(kPi - in->surf_azimuth[s], kTwoPi);
    const double tan_theta = std::tan(in->surf_zenith[s]);
    uint8_t* s_mask = self_mask.data() + s * n_patches;
    for (size_t p = 0; p < n_patches; ++p) {
      const double az_diff = az_patches_rad[p] - az_surf;
      const double t = tan_theta * std::cos(az_diff);
      const double h = -t / std::sqrt(1.0 + t * t);
      const double beta_horizon = std::asin(h);
      s_mask[p] = (beta_all[p] < beta_horizon) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
    }
  }

  std::vector<uint8_t> is_shared_wall_local(n_local, 0);
  std::vector<int32_t> viewed_labels_local(n_local * n_patches);
  std::vector<float> tau_local(n_local * n_patches);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t ol = 0; ol < n_local; ++ol) {
    const size_t c = c_start + ol;
    const size_t s = static_cast<size_t>(in->cell_surface[c]);
    const uint8_t* s_mask = self_mask.data() + s * n_patches;
    int32_t* lbl_row = viewed_labels_local.data() + ol * n_patches;
    float* tau_row = tau_local.data() + ol * n_patches;
    for (size_t p = 0; p < n_patches; ++p) {
      if (s_mask[p]) {
        lbl_row[p] = HIPATIA_LABEL_SELF;
        tau_row[p] = 0.0f;
      } else if (p < n_sky_patches) {
        lbl_row[p] = HIPATIA_LABEL_SKY;
        tau_row[p] = 1.0f;
      } else {
        lbl_row[p] = HIPATIA_LABEL_SINK;
        tau_row[p] = 0.0f;
      }
    }
  }

  const auto t_prep_end = std::chrono::steady_clock::now();
  const double patches_prepare_s = std::chrono::duration<double>(t_prep_end - t_start).count();

  // Stage 3: obstacles_precalculation (origin cells restricted to [c_start, c_end))
  std::vector<double> cell_radii(n_cells, 0.0);
  std::vector<uint8_t> cell_is_valid(n_cells, 0);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < n_cells; ++c) {
    const double cx = in->cell_centroids[c * 3 + 0];
    const double cy = in->cell_centroids[c * 3 + 1];
    const double cz = in->cell_centroids[c * 3 + 2];
    const size_t v0 = in->cell_vert_offsets[c];
    const size_t v1 = in->cell_vert_offsets[c + 1];
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) || v1 <= v0) {
      cell_radii[c] = std::numeric_limits<double>::quiet_NaN();
      cell_is_valid[c] = 0;
      continue;
    }
    double max_r = 0.0;
    for (size_t v = v0; v < v1; ++v) {
      const double dx = in->cell_verts[v * 3 + 0] - cx;
      const double dy = in->cell_verts[v * 3 + 1] - cy;
      const double dz = in->cell_verts[v * 3 + 2] - cz;
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (r > max_r || !std::isfinite(r)) {
        max_r = r;
      }
    }
    const double rad = max_r * (1.0 + 1e-9) + 1e-9;
    cell_radii[c] = rad;
    cell_is_valid[c] = std::isfinite(rad) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  }

  std::vector<double> plane_offset(n_surfaces, 0.0);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t s = 0; s < n_surfaces; ++s) {
    plane_offset[s] = dot3(
        in->surf_centroids[s * 3 + 0], in->surf_centroids[s * 3 + 1], in->surf_centroids[s * 3 + 2],
        in->surf_normals[s * 3 + 0], in->surf_normals[s * 3 + 1], in->surf_normals[s * 3 + 2]);
  }

  std::vector<double> max_side(n_surfaces * n_surfaces, 0.0);
  std::vector<double> min_side(n_surfaces * n_surfaces, 0.0);
#pragma omp parallel for num_threads(n_threads) collapse(2) schedule(static) if(n_threads > 1)
  for (size_t s = 0; s < n_surfaces; ++s) {
    for (size_t k = 0; k < n_surfaces; ++k) {
      const size_t v0 = in->surf_vert_offsets[s];
      const size_t v1 = in->surf_vert_offsets[s + 1];
      const double nkx = in->surf_normals[k * 3 + 0];
      const double nky = in->surf_normals[k * 3 + 1];
      const double nkz = in->surf_normals[k * 3 + 2];
      const double pk = plane_offset[k];
      double mx = -std::numeric_limits<double>::infinity();
      double mn = std::numeric_limits<double>::infinity();
      for (size_t v = v0; v < v1; ++v) {
        const double side = in->surf_verts[v * 3 + 0] * nkx +
                            in->surf_verts[v * 3 + 1] * nky +
                            in->surf_verts[v * 3 + 2] * nkz - pk;
        if (side > mx) mx = side;
        if (side < mn) mn = side;
      }
      max_side[s * n_surfaces + k] = mx;
      min_side[s * n_surfaces + k] = mn;
    }
  }

  std::vector<uint8_t> visibility_mask(n_surfaces * n_surfaces, 0);
  std::vector<uint8_t> compare_surfaces(n_surfaces * n_surfaces, 0);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
    const double onx = in->surf_normals[orig_s * 3 + 0];
    const double ony = in->surf_normals[orig_s * 3 + 1];
    const double onz = in->surf_normals[orig_s * 3 + 2];
    for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
      if (orig_s == obs_s) continue;
      const double max_obs_to_orig = max_side[obs_s * n_surfaces + orig_s];
      const double min_obs_to_orig = min_side[obs_s * n_surfaces + orig_s];
      const double max_orig_to_obs = max_side[orig_s * n_surfaces + obs_s];
      const bool vis = (max_obs_to_orig > kPlaneTol) && (max_orig_to_obs > kPlaneTol);
      visibility_mask[orig_s * n_surfaces + obs_s] = vis ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
      const double ndot = dot3(onx, ony, onz,
                               in->surf_normals[obs_s * 3 + 0],
                               in->surf_normals[obs_s * 3 + 1],
                               in->surf_normals[obs_s * 3 + 2]);
      const bool sw_cand = (ndot < -0.99) &&
                           (max_obs_to_orig > -in->dist_tol) &&
                           (min_obs_to_orig < in->dist_tol);
      compare_surfaces[orig_s * n_surfaces + obs_s] = (vis || sw_cand) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
    }
  }
  {
    std::vector<double>().swap(max_side);
    std::vector<double>().swap(min_side);
  }

  // CSR: surface -> valid LOCAL origin cells in [c_start, c_end)
  std::vector<size_t> surf_valid_cell_offsets(n_surfaces + 1, 0);
  for (size_t c = c_start; c < c_end; ++c) {
    if (cell_is_valid[c]) {
      surf_valid_cell_offsets[static_cast<size_t>(in->cell_surface[c]) + 1]++;
    }
  }
  for (size_t s = 0; s < n_surfaces; ++s) {
    surf_valid_cell_offsets[s + 1] += surf_valid_cell_offsets[s];
  }
  std::vector<size_t> surf_valid_cells(surf_valid_cell_offsets[n_surfaces]);
  std::vector<size_t> surf_cursor = surf_valid_cell_offsets;
  for (size_t c = c_start; c < c_end; ++c) {
    if (cell_is_valid[c]) {
      const size_t s = static_cast<size_t>(in->cell_surface[c]);
      surf_valid_cells[surf_cursor[s]++] = c;
    }
  }

  std::vector<size_t> comp_orig_surf_offsets(n_surfaces + 1, 0);
  for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
    size_t cnt = 0;
    for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
      if (compare_surfaces[orig_s * n_surfaces + obs_s]) {
        ++cnt;
      }
    }
    comp_orig_surf_offsets[obs_s + 1] = comp_orig_surf_offsets[obs_s] + cnt;
  }
  std::vector<size_t> comp_orig_surfs(comp_orig_surf_offsets[n_surfaces]);
  {
    size_t pos = 0;
    for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
      for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
        if (compare_surfaces[orig_s * n_surfaces + obs_s]) {
          comp_orig_surfs[pos++] = orig_s;
        }
      }
    }
  }

  const size_t n_obs_blocks = (n_cells + kObsBlockSize - 1) / kObsBlockSize;
  std::vector<std::vector<CCPair>> block_cc(n_obs_blocks);
  std::vector<std::vector<AgainstPair>> block_against(n_obs_blocks);

#pragma omp parallel num_threads(n_threads) if(n_threads > 1)
  {
    std::vector<ObsTriCache> obs_tris_cache;
    std::vector<ObsEdge2D> obs_edges_2d;
    std::vector<double> az_buf;

#pragma omp for schedule(dynamic, 1)
    for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
      const size_t obs_begin = blk * kObsBlockSize;
      const size_t obs_end = std::min(obs_begin + kObsBlockSize, n_cells);
      std::vector<CCPair>& local_cc = block_cc[blk];
      std::vector<AgainstPair>& local_against = block_against[blk];

      for (size_t obs_idx = obs_begin; obs_idx < obs_end; ++obs_idx) {
        if (!cell_is_valid[obs_idx]) continue;
        const size_t obs_surf_idx = static_cast<size_t>(in->cell_surface[obs_idx]);
        const size_t cs0 = comp_orig_surf_offsets[obs_surf_idx];
        const size_t cs1 = comp_orig_surf_offsets[obs_surf_idx + 1];
        if (cs0 == cs1) continue;

        bool any_local_orig = false;
        for (size_t cs = cs0; cs < cs1; ++cs) {
          const size_t orig_surf = comp_orig_surfs[cs];
          if (surf_valid_cell_offsets[orig_surf] < surf_valid_cell_offsets[orig_surf + 1]) {
            any_local_orig = true;
            break;
          }
        }
        if (!any_local_orig) continue;

        const size_t v0 = in->cell_vert_offsets[obs_idx];
        const size_t v1 = in->cell_vert_offsets[obs_idx + 1];
        const size_t n_v = v1 - v0;
        const double* verts = in->cell_verts + v0 * 3;

        const double obs_cx = in->cell_centroids[obs_idx * 3 + 0];
        const double obs_cy = in->cell_centroids[obs_idx * 3 + 1];
        const double obs_cz = in->cell_centroids[obs_idx * 3 + 2];
        const double ball_thresh = in->max_distance + cell_radii[obs_idx];

        const double obs_scx = in->surf_centroids[obs_surf_idx * 3 + 0];
        const double obs_scy = in->surf_centroids[obs_surf_idx * 3 + 1];
        const double obs_scz = in->surf_centroids[obs_surf_idx * 3 + 2];
        const double obs_nx = in->surf_normals[obs_surf_idx * 3 + 0];
        const double obs_ny = in->surf_normals[obs_surf_idx * 3 + 1];
        const double obs_nz = in->surf_normals[obs_surf_idx * 3 + 2];

        const size_t t0 = in->cell_tri_offsets[obs_idx];
        const size_t t1 = in->cell_tri_offsets[obs_idx + 1];
        obs_tris_cache.resize(t1 - t0);
        for (size_t t = t0; t < t1; ++t) {
          ObsTriCache& tc = obs_tris_cache[t - t0];
          const double* tri = in->cell_tris + t * 9;
          tc.ax = tri[0]; tc.ay = tri[1]; tc.az = tri[2];
          tc.bx = tri[3]; tc.by = tri[4]; tc.bz = tri[5];
          tc.cx = tri[6]; tc.cy = tri[7]; tc.cz = tri[8];

          tc.abx = tc.bx - tc.ax; tc.aby = tc.by - tc.ay; tc.abz = tc.bz - tc.az;
          tc.acx = tc.cx - tc.ax; tc.acy = tc.cy - tc.ay; tc.acz = tc.cz - tc.az;
          cross3(tc.abx, tc.aby, tc.abz, tc.acx, tc.acy, tc.acz, tc.nx, tc.ny, tc.nz);
          tc.norm_len_sq = dot3(tc.nx, tc.ny, tc.nz, tc.nx, tc.ny, tc.nz);
          tc.norm_len = std::sqrt(tc.norm_len_sq);
          tc.dot_ab_ab = dot3(tc.abx, tc.aby, tc.abz, tc.abx, tc.aby, tc.abz);
          tc.dot_ab_ac = dot3(tc.abx, tc.aby, tc.abz, tc.acx, tc.acy, tc.acz);
          tc.dot_ac_ac = dot3(tc.acx, tc.acy, tc.acz, tc.acx, tc.acy, tc.acz);
          tc.det = tc.dot_ab_ab * tc.dot_ac_ac - tc.dot_ab_ac * tc.dot_ab_ac;
          tc.plane_valid = (tc.norm_len_sq >= kTriDistEps) && (std::abs(tc.det) >= kTriDistEps);

          tc.e_ab_x = tc.abx; tc.e_ab_y = tc.aby; tc.e_ab_z = tc.abz;
          tc.len_ab_sq = tc.dot_ab_ab;
          tc.e_bc_x = tc.cx - tc.bx; tc.e_bc_y = tc.cy - tc.by; tc.e_bc_z = tc.cz - tc.bz;
          tc.len_bc_sq = dot3(tc.e_bc_x, tc.e_bc_y, tc.e_bc_z, tc.e_bc_x, tc.e_bc_y, tc.e_bc_z);
          tc.e_ca_x = tc.ax - tc.cx; tc.e_ca_y = tc.ay - tc.cy; tc.e_ca_z = tc.az - tc.cz;
          tc.len_ca_sq = dot3(tc.e_ca_x, tc.e_ca_y, tc.e_ca_z, tc.e_ca_x, tc.e_ca_y, tc.e_ca_z);
        }

        double obs_max_z = -std::numeric_limits<double>::infinity();
        double obs_min_z = std::numeric_limits<double>::infinity();
        obs_edges_2d.resize(n_v);
        for (size_t i = 0; i < n_v; ++i) {
          const double vz = verts[i * 3 + 2];
          if (vz > obs_max_z) obs_max_z = vz;
          if (vz < obs_min_z) obs_min_z = vz;
          const size_t j = (i + 1 < n_v) ? (i + 1) : 0;
          const double ex = verts[j * 3 + 0] - verts[i * 3 + 0];
          const double ey = verts[j * 3 + 1] - verts[i * 3 + 1];
          obs_edges_2d[i] = ObsEdge2D{
            verts[i * 3 + 0], verts[i * 3 + 1],
            ex, ey,
            std::max(ex * ex + ey * ey, kTriDistEps)
          };
        }

        for (size_t cs = cs0; cs < cs1; ++cs) {
          const size_t orig_surf = comp_orig_surfs[cs];
          const bool vis_pair = (visibility_mask[orig_surf * n_surfaces + obs_surf_idx] != 0);
          const size_t oc0 = surf_valid_cell_offsets[orig_surf];
          const size_t oc1 = surf_valid_cell_offsets[orig_surf + 1];

          for (size_t oc = oc0; oc < oc1; ++oc) {
            const size_t orig_idx = surf_valid_cells[oc];
            const double ox = in->cell_centroids[orig_idx * 3 + 0];
            const double oy = in->cell_centroids[orig_idx * 3 + 1];
            const double oz = in->cell_centroids[orig_idx * 3 + 2];

            const double dx_c = ox - obs_cx;
            const double dy_c = oy - obs_cy;
            const double dz_c = oz - obs_cz;
            const double cent_dist = std::sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c);
            if (!(cent_dist < ball_thresh)) continue;

            double min_dist = std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < obs_tris_cache.size(); ++k) {
              const double td = point_to_tri_dist_3d(ox, oy, oz, obs_tris_cache[k]);
              if (td < min_dist) min_dist = td;
            }

            const double onx = in->cell_normals[orig_idx * 3 + 0];
            const double ony = in->cell_normals[orig_idx * 3 + 1];
            const double onz = in->cell_normals[orig_idx * 3 + 2];

            const double plane_gap = std::abs(dot3(ox - obs_scx, oy - obs_scy, oz - obs_scz,
                                                   obs_nx, obs_ny, obs_nz));
            const double in_plane_offset = std::sqrt(std::max(min_dist * min_dist - plane_gap * plane_gap, 0.0));
            if ((dot3(onx, ony, onz, obs_nx, obs_ny, obs_nz) < -0.99) &&
                (plane_gap < in->dist_tol) &&
                (in_plane_offset < kPlaneTol)) {
              local_against.push_back(AgainstPair{
                static_cast<int32_t>(orig_idx),
                static_cast<int32_t>(obs_idx),
                min_dist
              });
            }

            if (!(min_dist < in->max_distance && vis_pair)) continue;

            double max_proj = -std::numeric_limits<double>::infinity();
            double max_hypot = 0.0;
            az_buf.resize(n_v);
            for (size_t i = 0; i < n_v; ++i) {
              const double vx = verts[i * 3 + 0] - ox;
              const double vy = verts[i * 3 + 1] - oy;
              const double vz = verts[i * 3 + 2] - oz;
              const double proj = vx * onx + vy * ony + vz * onz;
              if (proj > max_proj) max_proj = proj;
              const double h_xy = std::hypot(vx, vy);
              if (h_xy > max_hypot) max_hypot = h_xy;
              az_buf[i] = py_fmod(kHalfPi - std::atan2(vy, vx), kTwoPi);
            }
            const bool in_front = (max_proj > kPlaneTol);
            const bool inside = wn_pnpoly_2d_strided(ox, oy, verts, n_v);

            double min_ed = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < n_v; ++i) {
              const ObsEdge2D& edge = obs_edges_2d[i];
              const double px = ox - edge.vx;
              const double py = oy - edge.vy;
              double s_m = (px * edge.ex + py * edge.ey) / edge.len_sq;
              if (s_m < 0.0) s_m = 0.0;
              else if (s_m > 1.0) s_m = 1.0;
              const double nx = edge.vx + s_m * edge.ex;
              const double ny = edge.vy + s_m * edge.ey;
              const double ed = std::hypot(ox - nx, oy - ny);
              if (ed < min_ed) min_ed = ed;
            }
            const double d_near = std::max(min_ed, kTriDistEps);
            const double d_far = std::max(max_hypot, kTriDistEps);

            const double dz_top = obs_max_z - oz;
            const double dz_bot = obs_min_z - oz;

            double max_inc_d;
            double min_inc_d;
            if (inside) {
              max_inc_d = (dz_top > 0.0) ? kHalfPi : std::atan(dz_top / d_far);
              min_inc_d = (dz_bot < 0.0) ? -kHalfPi : std::atan(dz_bot / d_far);
            } else {
              max_inc_d = (dz_top > 0.0) ? std::atan(dz_top / d_near) : std::atan(dz_top / d_far);
              min_inc_d = (dz_bot < 0.0) ? std::atan(dz_bot / d_near) : std::atan(dz_bot / d_far);
            }

            double az_min_d = 0.0;
            double az_max_d = kTwoPi;
            bool az_wrap = false;
            largest_gap_azimuth_window(az_buf, inside, az_min_d, az_max_d, az_wrap);

            local_cc.push_back(CCPair{
              static_cast<int32_t>(orig_idx),
              static_cast<int32_t>(obs_idx),
              static_cast<float>(min_inc_d),
              static_cast<float>(max_inc_d),
              static_cast<float>(az_min_d),
              static_cast<float>(az_max_d),
              in_front ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0),
              az_wrap ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0)
            });
          }
        }
      }
    }
  }

  std::vector<size_t> cc_offsets(n_local + 1, 0);
  for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
    const std::vector<CCPair>& local_cc = block_cc[blk];
    for (size_t k = 0; k < local_cc.size(); ++k) {
      const size_t ol = static_cast<size_t>(local_cc[k].orig_idx) - c_start;
      cc_offsets[ol + 1]++;
    }
  }
  for (size_t ol = 0; ol < n_local; ++ol) {
    cc_offsets[ol + 1] += cc_offsets[ol];
  }
  const size_t n_cc = cc_offsets[n_local];
  std::vector<CCPair> bucketed_cc(n_cc);
  {
    std::vector<size_t> cursor = cc_offsets;
    for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
      const std::vector<CCPair>& local_cc = block_cc[blk];
      for (size_t k = 0; k < local_cc.size(); ++k) {
        const size_t ol = static_cast<size_t>(local_cc[k].orig_idx) - c_start;
        bucketed_cc[cursor[ol]++] = local_cc[k];
      }
      std::vector<CCPair>().swap(block_cc[blk]);
    }
    std::vector<std::vector<CCPair>>().swap(block_cc);
  }

  std::vector<uint8_t> surface_is_opaque(n_surfaces, 1);
  for (size_t c = 0; c < n_cells; ++c) {
    if (in->cell_tau[c] > 0.0) {
      surface_is_opaque[static_cast<size_t>(in->cell_surface[c])] = 0;
    }
  }

  std::vector<uint8_t> shared_wall_local(n_local, 0);
  std::vector<int32_t> contact_cell_local(n_local, -1);
  std::vector<double> contact_best_dist(n_local, std::numeric_limits<double>::infinity());
  std::vector<uint64_t> shared_pair_keys;
  std::vector<uint64_t> contact_surf_keys;

  for (size_t blk = 0; blk < n_obs_blocks; ++blk) {
    const std::vector<AgainstPair>& local_against = block_against[blk];
    for (size_t k = 0; k < local_against.size(); ++k) {
      const AgainstPair& ap = local_against[k];
      const size_t orig = static_cast<size_t>(ap.orig_idx);
      const size_t ol = orig - c_start;
      const size_t obs_surf = static_cast<size_t>(in->cell_surface[ap.obs_idx]);
      const bool is_against_opaque = (in->cell_tau[orig] <= 0.0) && (surface_is_opaque[obs_surf] != 0);
      const uint64_t key = static_cast<uint64_t>(orig) * static_cast<uint64_t>(n_surfaces) +
                           static_cast<uint64_t>(obs_surf);
      if (is_against_opaque) {
        shared_wall_local[ol] = 1;
        shared_pair_keys.push_back(key);
      } else {
        if (ap.dist < contact_best_dist[ol] ||
            (ap.dist == contact_best_dist[ol] && (contact_cell_local[ol] < 0 || ap.obs_idx < contact_cell_local[ol]))) {
          contact_best_dist[ol] = ap.dist;
          contact_cell_local[ol] = ap.obs_idx;
        }
        contact_surf_keys.push_back(key);
      }
    }
    std::vector<AgainstPair>().swap(block_against[blk]);
  }
  {
    std::vector<std::vector<AgainstPair>>().swap(block_against);
    std::vector<double>().swap(contact_best_dist);
  }

  std::sort(shared_pair_keys.begin(), shared_pair_keys.end());
  shared_pair_keys.erase(std::unique(shared_pair_keys.begin(), shared_pair_keys.end()), shared_pair_keys.end());

  std::sort(contact_surf_keys.begin(), contact_surf_keys.end());
  contact_surf_keys.erase(std::unique(contact_surf_keys.begin(), contact_surf_keys.end()), contact_surf_keys.end());

  std::vector<uint8_t> fully_covered_local(n_local, 0);
  {
    std::vector<double> outline_2d;
    for (size_t k = 0; k < shared_pair_keys.size(); ++k) {
      const size_t cell_idx = static_cast<size_t>(shared_pair_keys[k] / n_surfaces);
      const size_t ol = cell_idx - c_start;
      const size_t surf_idx = static_cast<size_t>(shared_pair_keys[k] % n_surfaces);
      if (fully_covered_local[ol]) continue;

      const double nx = in->surf_normals[surf_idx * 3 + 0];
      const double ny = in->surf_normals[surf_idx * 3 + 1];
      const double nz = in->surf_normals[surf_idx * 3 + 2];
      const double scx = in->surf_centroids[surf_idx * 3 + 0];
      const double scy = in->surf_centroids[surf_idx * 3 + 1];
      const double scz = in->surf_centroids[surf_idx * 3 + 2];

      const size_t cv0 = in->cell_vert_offsets[cell_idx];
      const size_t cv1 = in->cell_vert_offsets[cell_idx + 1];
      bool is_near_plane = true;
      for (size_t v = cv0; v < cv1; ++v) {
        const double d = dot3(in->cell_verts[v * 3 + 0] - scx,
                              in->cell_verts[v * 3 + 1] - scy,
                              in->cell_verts[v * 3 + 2] - scz,
                              nx, ny, nz);
        if (!(std::abs(d) < in->dist_tol)) {
          is_near_plane = false;
          break;
        }
      }
      if (!is_near_plane) continue;

      double ux, uy, uz;
      cross3(nx, ny, nz, 0.0, 0.0, 1.0, ux, uy, uz);
      const double norm_u = std::sqrt(ux * ux + uy * uy + uz * uz);
      if (norm_u > 1e-9) {
        ux /= norm_u; uy /= norm_u; uz /= norm_u;
      } else {
        ux = 1.0; uy = 0.0; uz = 0.0;
      }
      double wx, wy, wz;
      cross3(nx, ny, nz, ux, uy, uz, wx, wy, wz);

      const size_t sv0 = in->surf_vert_offsets[surf_idx];
      const size_t sv1 = in->surf_vert_offsets[surf_idx + 1];
      const size_t n_sv = sv1 - sv0;
      outline_2d.resize(n_sv * 2);
      for (size_t i = 0; i < n_sv; ++i) {
        const double dx = in->surf_verts[(sv0 + i) * 3 + 0] - scx;
        const double dy = in->surf_verts[(sv0 + i) * 3 + 1] - scy;
        const double dz = in->surf_verts[(sv0 + i) * 3 + 2] - scz;
        outline_2d[i * 2 + 0] = dx * ux + dy * uy + dz * uz;
        outline_2d[i * 2 + 1] = dx * wx + dy * wy + dz * wz;
      }

      const size_t n_cv = cv1 - cv0;
      bool all_covered = true;
      for (size_t i = 0; i < n_cv; ++i) {
        const double dx = in->cell_verts[(cv0 + i) * 3 + 0] - scx;
        const double dy = in->cell_verts[(cv0 + i) * 3 + 1] - scy;
        const double dz = in->cell_verts[(cv0 + i) * 3 + 2] - scz;
        const double vx2 = dx * ux + dy * uy + dz * uz;
        const double vy2 = dx * wx + dy * wy + dz * wz;

        double min_edge_d = std::numeric_limits<double>::infinity();
        for (size_t e = 0; e < n_sv; ++e) {
          const size_t en = (e + 1 < n_sv) ? (e + 1) : 0;
          const double sx0 = outline_2d[e * 2 + 0];
          const double sy0 = outline_2d[e * 2 + 1];
          const double ex = outline_2d[en * 2 + 0] - sx0;
          const double ey = outline_2d[en * 2 + 1] - sy0;
          const double seg_len_sq = ex * ex + ey * ey;
          double d2;
          if (seg_len_sq < kTriDistEps) {
            d2 = std::hypot(vx2 - sx0, vy2 - sy0);
          } else {
            double frac = ((vx2 - sx0) * ex + (vy2 - sy0) * ey) / seg_len_sq;
            if (frac < 0.0) frac = 0.0;
            else if (frac > 1.0) frac = 1.0;
            d2 = std::hypot(vx2 - (sx0 + frac * ex), vy2 - (sy0 + frac * ey));
          }
          if (d2 < min_edge_d) min_edge_d = d2;
        }
        if (!(wn_pnpoly_2d_flat(vx2, vy2, outline_2d.data(), n_sv) || (min_edge_d < in->dist_tol))) {
          all_covered = false;
          break;
        }
      }
      if (all_covered) {
        fully_covered_local[ol] = 1;
      }
    }
  }
  std::vector<uint64_t>().swap(shared_pair_keys);

  // Global exchange of fully_covered_cells (N bytes) so F2.5 matches single-rank bit-for-bit
  std::vector<uint8_t> fully_covered_cells(n_cells, 0);
  const int rc_fc = hipatia_mpi::mpi_allgatherv_bytes(
      fully_covered_local.data(), n_local,
      fully_covered_cells.data(), rank_cell_counts, ctx.comm, comm_time);
  if (rc_fc != 0) {
    hipatia_mpi::release_vr_comm(ctx);
    return rc_fc;
  }

  std::vector<uint8_t> opaque_contact_local(n_local, 0);
  size_t n_contact_local = 0;
  size_t n_opaque_contact_local = 0;
  for (size_t ol = 0; ol < n_local; ++ol) {
    if (contact_cell_local[ol] >= 0) {
      ++n_contact_local;
      if (in->cell_tau[contact_cell_local[ol]] <= 0.0 && !shared_wall_local[ol]) {
        opaque_contact_local[ol] = 1;
        ++n_opaque_contact_local;
      }
    }
  }

  std::vector<size_t> contact_surf_offsets(n_local + 1, 0);
  for (size_t k = 0; k < contact_surf_keys.size(); ++k) {
    const size_t orig = static_cast<size_t>(contact_surf_keys[k] / n_surfaces);
    contact_surf_offsets[(orig - c_start) + 1]++;
  }
  for (size_t ol = 0; ol < n_local; ++ol) {
    contact_surf_offsets[ol + 1] += contact_surf_offsets[ol];
  }

  const size_t n_orig_blocks = (n_local + kOrigBlockSize - 1) / kOrigBlockSize;
  std::vector<std::vector<CandidateWindow>> block_cands(n_orig_blocks);
  std::vector<size_t> cand_counts(n_local, 0);

  size_t passed_f1_cnt = 0;
  size_t removed_f24 = 0;
  size_t removed_f25 = 0;
  size_t removed_f26 = 0;
  size_t removed_f27 = 0;

#pragma omp parallel num_threads(n_threads) reduction(+:passed_f1_cnt, removed_f24, removed_f25, removed_f26, removed_f27) if(n_threads > 1)
  {
    std::vector<double> local_az_buf;
    std::vector<uint8_t> local_f26_pass;

#pragma omp for schedule(dynamic, 1)
    for (size_t blk = 0; blk < n_orig_blocks; ++blk) {
      const size_t ol0 = blk * kOrigBlockSize;
      const size_t ol1 = std::min(ol0 + kOrigBlockSize, n_local);
      std::vector<CandidateWindow>& local_cands = block_cands[blk];

      for (size_t ol = ol0; ol < ol1; ++ol) {
        const size_t orig_idx = c_start + ol;
        const size_t cc0 = cc_offsets[ol];
        const size_t cc1 = cc_offsets[ol + 1];
        const bool pass_f1 = (shared_wall_local[ol] == 0);
        if (cc0 == cc1) continue;

        if (pass_f1) {
          passed_f1_cnt += (cc1 - cc0);
        }

        if (in->vf_limit > 0.0) {
          local_f26_pass.assign(cc1 - cc0, 1);
          size_t g_start = cc0;
          while (g_start < cc1) {
            const size_t obs_surf = static_cast<size_t>(in->cell_surface[bucketed_cc[g_start].obs_idx]);
            float g_min_inc = bucketed_cc[g_start].min_inc;
            float g_max_inc = bucketed_cc[g_start].max_inc;
            size_t g_end = g_start + 1;
            while (g_end < cc1 &&
                   static_cast<size_t>(in->cell_surface[bucketed_cc[g_end].obs_idx]) == obs_surf) {
              if (bucketed_cc[g_end].min_inc < g_min_inc) g_min_inc = bucketed_cc[g_end].min_inc;
              if (bucketed_cc[g_end].max_inc > g_max_inc) g_max_inc = bucketed_cc[g_end].max_inc;
              ++g_end;
            }
            const double ox = in->cell_centroids[orig_idx * 3 + 0];
            const double oy = in->cell_centroids[orig_idx * 3 + 1];
            const size_t sv0 = in->surf_vert_offsets[obs_surf];
            const size_t sv1 = in->surf_vert_offsets[obs_surf + 1];
            local_az_buf.resize(sv1 - sv0);
            for (size_t v = sv0; v < sv1; ++v) {
              const double vx = in->surf_verts[v * 3 + 0] - ox;
              const double vy = in->surf_verts[v * 3 + 1] - oy;
              local_az_buf[v - sv0] = py_fmod(kHalfPi - std::atan2(vy, vx), kTwoPi);
            }
            double gaz_min = 0.0;
            double gaz_max = kTwoPi;
            bool gaz_wrap = false;
            largest_gap_azimuth_window(local_az_buf, false, gaz_min, gaz_max, gaz_wrap);

            const double az_span = gaz_max - gaz_min;
            const bool is_full_circle = (gaz_min == 0.0) && (gaz_max == kTwoPi);
            const double delta_az = is_full_circle ? kTwoPi : ((az_span > kPi) ? (kTwoPi - az_span) : az_span);
            const double delta_sin_inc = std::sin(static_cast<double>(g_max_inc)) -
                                         std::sin(static_cast<double>(g_min_inc));
            const double vf_ub = std::max(delta_sin_inc, 0.0) * delta_az / kPi;
            const uint8_t g_pass = !(vf_ub < in->vf_limit) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
            for (size_t k = g_start; k < g_end; ++k) {
              local_f26_pass[k - cc0] = g_pass;
            }
            g_start = g_end;
          }
        }

        const double ocx = in->cell_centroids[orig_idx * 3 + 0];
        const double ocy = in->cell_centroids[orig_idx * 3 + 1];
        const double ocz = in->cell_centroids[orig_idx * 3 + 2];
        const size_t cs0 = contact_surf_offsets[ol];
        const size_t cs1 = contact_surf_offsets[ol + 1];
        const bool opq_contact = (opaque_contact_local[ol] != 0);
        const size_t prev_sz = local_cands.size();

        for (size_t k = cc0; k < cc1; ++k) {
          const CCPair& p = bucketed_cc[k];
          if (!pass_f1) continue;

          const size_t obs_surf = static_cast<size_t>(in->cell_surface[p.obs_idx]);
          const double obs_faces_orig = dot3(
              ocx - in->surf_centroids[obs_surf * 3 + 0],
              ocy - in->surf_centroids[obs_surf * 3 + 1],
              ocz - in->surf_centroids[obs_surf * 3 + 2],
              in->surf_normals[obs_surf * 3 + 0],
              in->surf_normals[obs_surf * 3 + 1],
              in->surf_normals[obs_surf * 3 + 2]);
          if (!((obs_faces_orig > kPlaneTol) && (p.in_front != 0))) {
            ++removed_f24;
            continue;
          }
          if (fully_covered_cells[p.obs_idx] != 0) {
            ++removed_f25;
            continue;
          }
          if (in->vf_limit > 0.0 && local_f26_pass[k - cc0] == 0) {
            ++removed_f26;
            continue;
          }

          bool is_touching_surf = false;
          if (cs0 < cs1) {
            const uint64_t key = static_cast<uint64_t>(orig_idx) * static_cast<uint64_t>(n_surfaces) +
                                 static_cast<uint64_t>(obs_surf);
            for (size_t ck = cs0; ck < cs1; ++ck) {
              if (contact_surf_keys[ck] == key) {
                is_touching_surf = true;
                break;
              }
            }
          }
          if (is_touching_surf || opq_contact) {
            ++removed_f27;
            continue;
          }

          local_cands.push_back(CandidateWindow{
            p.obs_idx, p.min_inc, p.max_inc, p.az_min, p.az_max, p.az_wrap
          });
        }
        cand_counts[ol] = local_cands.size() - prev_sz;
      }
    }
  }

  std::vector<size_t> cand_offsets(n_local + 1, 0);
  for (size_t ol = 0; ol < n_local; ++ol) {
    cand_offsets[ol + 1] = cand_offsets[ol] + cand_counts[ol];
  }
  std::vector<CandidateWindow> candidates(cand_offsets[n_local]);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t blk = 0; blk < n_orig_blocks; ++blk) {
    const size_t ol0 = blk * kOrigBlockSize;
    const std::vector<CandidateWindow>& local_cands = block_cands[blk];
    if (!local_cands.empty()) {
      std::copy(local_cands.begin(), local_cands.end(), candidates.begin() + cand_offsets[ol0]);
    }
  }
  {
    std::vector<std::vector<CandidateWindow>>().swap(block_cands);
    std::vector<size_t>().swap(cand_counts);
    std::vector<CCPair>().swap(bucketed_cc);
    std::vector<size_t>().swap(cc_offsets);
    std::vector<uint64_t>().swap(contact_surf_keys);
    std::vector<size_t>().swap(contact_surf_offsets);
  }

  if (in->verbose != 0) {
    std::vector<uint8_t> shared_wall_all(n_cells, 0);
    hipatia_mpi::mpi_allgatherv_bytes(
        shared_wall_local.data(), n_local, shared_wall_all.data(), rank_cell_counts, ctx.comm, comm_time);

    uint64_t local_stats[7] = {
      static_cast<uint64_t>(n_contact_local),
      static_cast<uint64_t>(n_opaque_contact_local),
      static_cast<uint64_t>(passed_f1_cnt),
      static_cast<uint64_t>(removed_f24),
      static_cast<uint64_t>(removed_f25),
      static_cast<uint64_t>(removed_f26),
      static_cast<uint64_t>(removed_f27),
    };
    uint64_t global_stats[7] = {0, 0, 0, 0, 0, 0, 0};
    const auto t_r0 = std::chrono::steady_clock::now();
    MPI_Reduce(local_stats, global_stats, 7, MPI_UINT64_T, MPI_SUM, 0, ctx.comm);
    comm_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();

    if (ctx.vr_rank == 0) {
      std::vector<size_t> cells_per_surface(n_surfaces, 0);
      std::vector<size_t> surface_size(n_surfaces, 0);
      std::vector<uint8_t> shared_wall_surfaces(n_surfaces, 1);
      size_t n_sw_cells = 0;
      size_t n_fc_cells = 0;
      size_t n_invalid_cells = 0;
      for (size_t c = 0; c < n_cells; ++c) {
        const size_t s = static_cast<size_t>(in->cell_surface[c]);
        surface_size[s]++;
        if (shared_wall_all[c]) {
          ++n_sw_cells;
        } else {
          cells_per_surface[s]++;
          shared_wall_surfaces[s] = 0;
        }
        if (fully_covered_cells[c]) ++n_fc_cells;
        if (!cell_is_valid[c]) ++n_invalid_cells;
      }
      size_t n_sw_surfaces = 0;
      for (size_t s = 0; s < n_surfaces; ++s) {
        if (shared_wall_surfaces[s]) ++n_sw_surfaces;
      }
      const size_t n_pairs = n_cells * n_cells;
      const size_t removed_f1 = n_sw_cells * n_cells;
      size_t removed_f21 = 0;
      size_t removed_f22 = 0;
      size_t n_visible = 0;
      for (size_t orig_s = 0; orig_s < n_surfaces; ++orig_s) {
        const size_t cps = cells_per_surface[orig_s];
        removed_f21 += cps * surface_size[orig_s];
        for (size_t obs_s = 0; obs_s < n_surfaces; ++obs_s) {
          if (orig_s == obs_s) continue;
          if (visibility_mask[orig_s * n_surfaces + obs_s]) n_visible += cps * surface_size[obs_s];
          else removed_f22 += cps * surface_size[obs_s];
        }
      }
      const size_t g_passed_f1 = static_cast<size_t>(global_stats[2]);
      const size_t g_f24 = static_cast<size_t>(global_stats[3]);
      const size_t g_f25 = static_cast<size_t>(global_stats[4]);
      const size_t g_f26 = static_cast<size_t>(global_stats[5]);
      const size_t g_f27 = static_cast<size_t>(global_stats[6]);
      const size_t removed_f23 = n_visible - g_passed_f1;
      const size_t remaining = g_passed_f1 - (g_f24 + g_f25 + g_f26 + g_f27);

      auto print_pct = [n_pairs](size_t count) -> void {
        if (n_pairs > 0) std::printf("(%6.2f%%)", 100.0 * static_cast<double>(count) / static_cast<double>(n_pairs));
        else std::printf("(    N/A)");
      };

      std::printf("    [obstacle_precalculation] Surfaces: %zu (%zu made only of shared-wall cells); "
                  "cells: %zu (%zu shared-wall cells, %zu of them fully covered; %zu cells with a "
                  "contact cell, %zu of them opaque)\n",
                  n_surfaces, n_sw_surfaces, n_cells, n_sw_cells, n_fc_cells,
                  static_cast<size_t>(global_stats[0]), static_cast<size_t>(global_stats[1]));
      std::printf("    [obstacle_precalculation] Patches: %zu (%zu sky, %zu sink)\n",
                  n_patches, n_sky_patches, n_patches - n_sky_patches);
      if (n_invalid_cells > 0) {
        std::printf("    [obstacle_precalculation] WARNING: %zu cell(s) have no valid centroid "
                    "(polygon not triangulated) and are excluded from every pair\n", n_invalid_cells);
      }
      std::printf("    [obstacle_precalculation] (origin cell, obstacle cell) pairs removed by each filter, "
                  "each pair attributed to the first one that applies:\n");

      struct StatRow { const char* tag; const char* name; size_t count; bool is_neg; };
      const StatRow rows[] = {
        {"",     "All pairs:",                                  n_pairs,     false},
        {"F1",   "Origin cell is a shared wall:",               removed_f1,  true},
        {"F2.1", "Same surface:",                               removed_f21, true},
        {"F2.2", "Surfaces not mutually visible:",              removed_f22, true},
        {"F2.3", "Obstacle cell beyond max_distance:",          removed_f23, true},
        {"F2.4", "Cells not mutually visible:",                 g_f24,       true},
        {"F2.5", "Fully covered shared-wall cells:",            g_f25,       true},
        {"F2.6", "View-factor bound below vf_limit:",           g_f26,       true},
        {"F2.7", "Touching surfaces and opaque contact cells:", g_f27,       true},
        {"",     "Remaining for ray tracing:",                  remaining,   false},
      };
      for (const StatRow& r : rows) {
        char num_buf[32];
        if (r.is_neg) std::snprintf(num_buf, sizeof(num_buf), "-%zu", r.count);
        else std::snprintf(num_buf, sizeof(num_buf), "%zu", r.count);
        std::printf("      %4s  %-48s%16s  ", r.tag, r.name, num_buf);
        print_pct(r.count);
        std::printf("\n");
      }
      std::printf("\n");
    }
  }

  {
    std::vector<uint8_t>().swap(visibility_mask);
    std::vector<uint8_t>().swap(compare_surfaces);
    std::vector<size_t>().swap(surf_valid_cell_offsets);
    std::vector<size_t>().swap(surf_valid_cells);
    std::vector<size_t>().swap(comp_orig_surf_offsets);
    std::vector<size_t>().swap(comp_orig_surfs);
    std::vector<uint8_t>().swap(fully_covered_cells);
    std::vector<uint8_t>().swap(fully_covered_local);
    std::vector<uint8_t>().swap(opaque_contact_local);
  }

  const auto t_obs_end = std::chrono::steady_clock::now();
  const double obs_comm_snapshot = comm_time;
  const double obstacles_s = std::max(0.0, std::chrono::duration<double>(t_obs_end - t_prep_end).count() - obs_comm_snapshot);

  // Stage 4: ray_tracing over local rows [c_start, c_end)
  std::vector<size_t> patch_order(n_patches);
  for (size_t p = 0; p < n_patches; ++p) patch_order[p] = p;
  std::stable_sort(patch_order.begin(), patch_order.end(), [&](size_t a, size_t b) {
    if (beta_all[a] != beta_all[b]) return beta_all[a] < beta_all[b];
    return phi_all[a] < phi_all[b];
  });

  std::vector<double> sorted_elevation(n_patches);
  std::vector<double> sorted_azimuth(n_patches);
  for (size_t q = 0; q < n_patches; ++q) {
    const size_t p = patch_order[q];
    sorted_elevation[q] = beta_all[p];
    sorted_azimuth[q] = phi_all[p];
  }

  std::vector<size_t> band_start;
  std::vector<size_t> band_end;
  std::vector<double> band_elevation;
  for (size_t q = 0; q < n_patches; ) {
    const double elev = sorted_elevation[q];
    size_t q_end = q + 1;
    while (q_end < n_patches && sorted_elevation[q_end] == elev) ++q_end;
    band_start.push_back(q);
    band_end.push_back(q_end);
    band_elevation.push_back(elev);
    q = q_end;
  }

  std::vector<double> band_key(n_patches);
  for (size_t b = 0; b < band_start.size(); ++b) {
    const double prefix = static_cast<double>(b) * 10.0;
    for (size_t q = band_start[b]; q < band_end[b]; ++q) {
      band_key[q] = prefix + sorted_azimuth[q];
    }
  }

  const size_t total_tris = in->cell_tri_offsets[n_cells];
  std::vector<TriBaryCSR> tris_csr(total_tris);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t t = 0; t < total_tris; ++t) {
    const double* tri = in->cell_tris + t * 9;
    TriBaryCSR& tb = tris_csr[t];
    tb.ax = tri[0]; tb.ay = tri[1]; tb.az = tri[2];
    tb.ux = tri[3] - tb.ax; tb.uy = tri[4] - tb.ay; tb.uz = tri[5] - tb.az;
    tb.vx = tri[6] - tb.ax; tb.vy = tri[7] - tb.ay; tb.vz = tri[8] - tb.az;
    tb.uu = dot3(tb.ux, tb.uy, tb.uz, tb.ux, tb.uy, tb.uz);
    tb.uv = dot3(tb.ux, tb.uy, tb.uz, tb.vx, tb.vy, tb.vz);
    tb.vv = dot3(tb.vx, tb.vy, tb.vz, tb.vx, tb.vy, tb.vz);
    const double det = tb.uu * tb.vv - tb.uv * tb.uv;
    if (std::abs(det) >= 1e-10) {
      tb.denom = det; tb.valid = 1;
    } else {
      tb.denom = 1.0; tb.valid = 0;
    }
  }

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t ol = 0; ol < n_local; ++ol) {
    is_shared_wall_local[ol] = shared_wall_local[ol] ? 1 : 0;
  }

  size_t n_rt_candidates = 0;
  size_t n_rt_candidates_in_window = 0;
  size_t n_rt_checks = 0;
  size_t n_rt_hits = 0;

  auto trace_cell_local = [&](size_t ol,
                              RtThreadScratch& sc,
                              size_t& loc_rt_cands,
                              size_t& loc_rt_in_win,
                              size_t& loc_rt_checks,
                              size_t& loc_rt_hits) {
    const size_t origin_idx = c_start + ol;
    int32_t* lbl_row = viewed_labels_local.data() + ol * n_patches;
    float* tau_row = tau_local.data() + ol * n_patches;

    if (shared_wall_local[ol]) {
      for (size_t p = 0; p < n_patches; ++p) {
        lbl_row[p] = HIPATIA_LABEL_NONE;
        tau_row[p] = 0.0f;
      }
      return;
    }

    const bool has_contact = (contact_cell_local[ol] >= 0);
    if (has_contact) {
      const int32_t touching = contact_cell_local[ol];
      const double touch_tau = in->cell_tau[touching];
      for (size_t p = 0; p < n_patches; ++p) {
        if (lbl_row[p] != HIPATIA_LABEL_SELF) {
          lbl_row[p] = touching;
          tau_row[p] = static_cast<float>(static_cast<double>(tau_row[p]) * touch_tau);
        }
      }
    }

    const size_t c_s = cand_offsets[ol];
    const size_t c_e = cand_offsets[ol + 1];
    const size_t num_cands = c_e - c_s;
    loc_rt_cands += num_cands;
    if (num_cands == 0) return;

    const double ox = in->cell_centroids[origin_idx * 3 + 0];
    const double oy = in->cell_centroids[origin_idx * 3 + 1];
    const double oz = in->cell_centroids[origin_idx * 3 + 2];

    sc.cand_cache.resize(num_cands);
    if (in->verbose != 0) sc.cand_in_win.assign(num_cands, 0);
    sc.wrap_r1_end.clear();

    bool any_in_window = false;
    bool any_wrap = false;
    for (size_t ci = 0; ci < num_cands; ++ci) {
      const CandidateWindow& cw = candidates[c_s + ci];
      CandBandCache& cc = sc.cand_cache[ci];
      const double min_inc = static_cast<double>(cw.min_inc);
      const double max_inc = static_cast<double>(cw.max_inc);
      cc.b_first = static_cast<size_t>(
          std::lower_bound(band_elevation.begin(), band_elevation.end(), min_inc - kFrustumTol) -
          band_elevation.begin());
      cc.b_last = static_cast<size_t>(
          std::upper_bound(band_elevation.begin(), band_elevation.end(), max_inc + kFrustumTol) -
          band_elevation.begin());
      cc.obs_idx = cw.obs_idx;
      cc.obs_surf = in->cell_surface[cw.obs_idx];
      cc.az_min = cw.az_min;
      cc.az_max = cw.az_max;
      cc.az_wrap = cw.az_wrap;
      if (cw.az_wrap) any_wrap = true;
      const size_t os = static_cast<size_t>(cc.obs_surf);
      cc.h = dot3(in->surf_normals[os * 3 + 0],
                  in->surf_normals[os * 3 + 1],
                  in->surf_normals[os * 3 + 2],
                  ox, oy, oz) - plane_offset[os];
    }

    sc.hits.clear();

    auto process_patch_range = [&](size_t ci, const CandBandCache& cc, size_t r_start, size_t r_end) {
      const size_t os = static_cast<size_t>(cc.obs_surf);
      const double nx = in->surf_normals[os * 3 + 0];
      const double ny = in->surf_normals[os * 3 + 1];
      const double nz = in->surf_normals[os * 3 + 2];
      const size_t obs_tri0 = in->cell_tri_offsets[cc.obs_idx];
      const size_t obs_tri1 = in->cell_tri_offsets[cc.obs_idx + 1];
      const uint64_t hit_surf_offset = static_cast<uint64_t>(os);

      for (size_t q = r_start; q < r_end; ++q) {
        const size_t patch = patch_order[q];
        if (lbl_row[patch] == HIPATIA_LABEL_SELF) continue;
        any_in_window = true;
        if (in->verbose != 0) sc.cand_in_win[ci] = 1;

        const double ax = a_all_vec[patch * 3 + 0];
        const double ay = a_all_vec[patch * 3 + 1];
        const double az = a_all_vec[patch * 3 + 2];
        const double a_dot_n = ax * nx + ay * ny + az * nz;
        if (!(a_dot_n < -1e-10)) continue;
        ++loc_rt_checks;

        const double t = cc.h / (-a_dot_n);
        const double px = ox + t * ax;
        const double py = oy + t * ay;
        const double pz = oz + t * az;

        bool inside = false;
        for (size_t tid = obs_tri0; tid < obs_tri1; ++tid) {
          const TriBaryCSR& tb = tris_csr[tid];
          if (!tb.valid) continue;
          const double wx = px - tb.ax;
          const double wy = py - tb.ay;
          const double wz = pz - tb.az;
          const double wu = wx * tb.ux + wy * tb.uy + wz * tb.uz;
          const double wv = wx * tb.vx + wy * tb.vy + wz * tb.vz;
          const double r = (tb.vv * wu - tb.uv * wv) / tb.denom;
          const double s = (tb.uu * wv - tb.uv * wu) / tb.denom;
          if (r >= -kTriEdgeTol && s >= -kTriEdgeTol && (r + s) <= 1.0 + kTriEdgeTol) {
            inside = true;
            break;
          }
        }
        if (inside) {
          const uint64_t key = static_cast<uint64_t>(patch) * static_cast<uint64_t>(n_surfaces) +
                               hit_surf_offset;
          sc.hits.push_back(RayHit{key, static_cast<int32_t>(patch), cc.obs_idx, t});
        }
      }
    };

    for (size_t ci = 0; ci < num_cands; ++ci) {
      const CandBandCache& cc = sc.cand_cache[ci];
      const double az_min = static_cast<double>(cc.az_min);
      const double az_max = static_cast<double>(cc.az_max);
      const bool wrap = (cc.az_wrap != 0);
      for (size_t b = cc.b_first; b < cc.b_last; ++b) {
        const size_t b_s = band_start[b];
        const size_t b_e = band_end[b];
        const double prefix = static_cast<double>(b) * 10.0;
        const double k_min = prefix + az_min;
        const double k_max = prefix + az_max;

        size_t r1_s;
        size_t r1_e;
        if (wrap) {
          r1_s = b_s;
          r1_e = static_cast<size_t>(
              std::upper_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_min + kFrustumTol) -
              band_key.begin());
          sc.wrap_r1_end.push_back(r1_e);
        } else {
          r1_s = static_cast<size_t>(
              std::lower_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_min - kFrustumTol) -
              band_key.begin());
          r1_e = static_cast<size_t>(
              std::upper_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_max + kFrustumTol) -
              band_key.begin());
        }
        if (r1_s < r1_e) process_patch_range(ci, cc, r1_s, r1_e);
      }
    }

    if (any_wrap) {
      size_t wrap_pos = 0;
      for (size_t ci = 0; ci < num_cands; ++ci) {
        const CandBandCache& cc = sc.cand_cache[ci];
        if (!cc.az_wrap) continue;
        const double az_max = static_cast<double>(cc.az_max);
        for (size_t b = cc.b_first; b < cc.b_last; ++b) {
          const size_t b_s = band_start[b];
          const size_t b_e = band_end[b];
          const size_t r1_e = sc.wrap_r1_end[wrap_pos++];
          const double k_max = static_cast<double>(b) * 10.0 + az_max;
          size_t r2_s = static_cast<size_t>(
              std::lower_bound(band_key.begin() + b_s, band_key.begin() + b_e, k_max - kFrustumTol) -
              band_key.begin());
          if (r2_s < r1_e) r2_s = r1_e;
          if (r2_s < b_e) process_patch_range(ci, cc, r2_s, b_e);
        }
      }
    }

    if (in->verbose != 0) {
      for (size_t ci = 0; ci < num_cands; ++ci) {
        if (sc.cand_in_win[ci]) ++loc_rt_in_win;
      }
    }
    if (!any_in_window || sc.hits.empty()) return;

    std::stable_sort(sc.hits.begin(), sc.hits.end(), [](const RayHit& a, const RayHit& b) {
      return a.key < b.key;
    });

    size_t idx = 0;
    while (idx < sc.hits.size()) {
      const int32_t patch = sc.hits[idx].patch;
      double best_t = std::numeric_limits<double>::infinity();
      int32_t best_obs = -1;

      while (idx < sc.hits.size() && sc.hits[idx].patch == patch) {
        const uint64_t cur_key = sc.hits[idx].key;
        const int32_t first_obs = sc.hits[idx].obs;
        const double first_t = sc.hits[idx].t;
        ++loc_rt_hits;

        const size_t p_idx = static_cast<size_t>(patch);
        tau_row[p_idx] = static_cast<float>(static_cast<double>(tau_row[p_idx]) * in->cell_tau[first_obs]);
        if (first_t < best_t) {
          best_t = first_t;
          best_obs = first_obs;
        }
        while (idx < sc.hits.size() && sc.hits[idx].key == cur_key) ++idx;
      }
      if (!has_contact && best_obs >= 0) {
        lbl_row[static_cast<size_t>(patch)] = best_obs;
      }
    }
  };

  if (n_threads <= 1) {
    RtThreadScratch sc;
    for (size_t ol = 0; ol < n_local; ++ol) {
      trace_cell_local(ol, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
    }
  } else if (sched_mode == HIPATIA_OMP_SCHED_STATIC) {
    if (chunk_arg <= 0) {
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
      {
        RtThreadScratch sc;
#pragma omp for schedule(static)
        for (size_t ol = 0; ol < n_local; ++ol) {
          trace_cell_local(ol, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
        }
      }
    } else {
      const int eff_chunk = chunk_arg;
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
      {
        RtThreadScratch sc;
#pragma omp for schedule(static, eff_chunk)
        for (size_t ol = 0; ol < n_local; ++ol) {
          trace_cell_local(ol, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
        }
      }
    }
  } else if (sched_mode == HIPATIA_OMP_SCHED_GUIDED) {
    const int eff_chunk = (chunk_arg > 0) ? chunk_arg : 1;
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
    {
      RtThreadScratch sc;
#pragma omp for schedule(guided, eff_chunk)
      for (size_t ol = 0; ol < n_local; ++ol) {
        trace_cell_local(ol, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
      }
    }
  } else {
    const int eff_chunk = (chunk_arg > 0) ? chunk_arg : kDefaultRtChunk;
#pragma omp parallel num_threads(n_threads) reduction(+:n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits)
    {
      RtThreadScratch sc;
#pragma omp for schedule(dynamic, eff_chunk)
      for (size_t ol = 0; ol < n_local; ++ol) {
        trace_cell_local(ol, sc, n_rt_candidates, n_rt_candidates_in_window, n_rt_checks, n_rt_hits);
      }
    }
  }

  if (in->verbose != 0) {
    uint64_t rt_local[4] = {
      static_cast<uint64_t>(n_rt_candidates),
      static_cast<uint64_t>(n_rt_candidates_in_window),
      static_cast<uint64_t>(n_rt_checks),
      static_cast<uint64_t>(n_rt_hits),
    };
    uint64_t rt_global[4] = {0, 0, 0, 0};
    const auto t_r0 = std::chrono::steady_clock::now();
    MPI_Reduce(rt_local, rt_global, 4, MPI_UINT64_T, MPI_SUM, 0, ctx.comm);
    comm_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
    if (ctx.vr_rank == 0) {
      const size_t g_cands = static_cast<size_t>(rt_global[0]);
      const size_t g_in_win = static_cast<size_t>(rt_global[1]);
      const size_t n_no_window = g_cands - g_in_win;
      auto print_rt_pct = [g_cands](size_t val) -> void {
        if (g_cands > 0) std::printf("(%6.2f%%)", 100.0 * static_cast<double>(val) / static_cast<double>(g_cands));
        else std::printf("(N/A)");
      };
      char no_win_buf[32];
      std::snprintf(no_win_buf, sizeof(no_win_buf), "-%zu", n_no_window);
      std::printf("    [ray_tracing] Candidate (origin cell, obstacle cell) pairs, from obstacles_precalculation: %zu\n",
                  g_cands);
      std::printf("      %4s  %-52s%12s  ", "F3", "No patch direction inside the window of the cell:", no_win_buf);
      print_rt_pct(n_no_window);
      std::printf("\n");
      std::printf("      %4s  %-52s%12zu  ", "", "Checked:", g_in_win);
      print_rt_pct(g_in_win);
      std::printf("\n");
      std::printf("    [ray_tracing] (origin cell, obstacle cell, patch) checks: %zu, of which hits: %zu\n\n",
                  static_cast<size_t>(rt_global[2]), static_cast<size_t>(rt_global[3]));
    }
  }

  {
    std::vector<CandidateWindow>().swap(candidates);
    std::vector<size_t>().swap(cand_offsets);
    std::vector<TriBaryCSR>().swap(tris_csr);
    std::vector<size_t>().swap(patch_order);
    std::vector<double>().swap(sorted_elevation);
    std::vector<double>().swap(sorted_azimuth);
    std::vector<size_t>().swap(band_start);
    std::vector<size_t>().swap(band_end);
    std::vector<double>().swap(band_elevation);
    std::vector<double>().swap(band_key);
    std::vector<uint8_t>().swap(shared_wall_local);
    std::vector<int32_t>().swap(contact_cell_local);
  }

  const auto t_rt_end = std::chrono::steady_clock::now();
  const double rt_comm_delta = comm_time - obs_comm_snapshot;
  const double ray_tracing_s = std::max(0.0, std::chrono::duration<double>(t_rt_end - t_obs_end).count() - rt_comm_delta);

  // Stage 5 & 6: local view_factors and cell-major weights_sky_patches
  const size_t vf_stride = n_cells + 2;
  std::vector<size_t> sky_indices;
  sky_indices.reserve(n_sky_patches);
  for (size_t p = 0; p < n_patches; ++p) {
    if (patch_data_vec[p * 4 + 2] > 0.0) {
      sky_indices.push_back(p);
    }
  }
  const size_t n_sky_actual = sky_indices.size();

  std::vector<float> vf_local(n_local * vf_stride);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t ol = 0; ol < n_local; ++ol) {
    const size_t c = c_start + ol;
    const double nx = in->cell_normals[c * 3 + 0];
    const double ny = in->cell_normals[c * 3 + 1];
    const double nz = in->cell_normals[c * 3 + 2];
    const int32_t* lbl_row = viewed_labels_local.data() + ol * n_patches;
    float* vf_row = vf_local.data() + ol * vf_stride;
    std::fill_n(vf_row, vf_stride, 0.0f);

    double sink_acc = 0.0;
    double sky_acc = 0.0;
    for (size_t p = 0; p < n_patches; ++p) {
      const int32_t lbl = lbl_row[p];
      if (lbl == HIPATIA_LABEL_SELF || lbl == HIPATIA_LABEL_NONE) continue;
      const double ax = a_all_vec[p * 3 + 0];
      const double ay = a_all_vec[p * 3 + 1];
      const double az = a_all_vec[p * 3 + 2];
      const double dot_val = ax * nx + ay * ny + az * nz;
      const double cos_angle = (dot_val > 0.0) ? dot_val : 0.0;
      const double contrib = 4.0 * patch_data_vec[p * 4 + 3] * cos_angle;

      if (lbl == HIPATIA_LABEL_SINK) {
        sink_acc += contrib;
      } else if (lbl == HIPATIA_LABEL_SKY) {
        sky_acc += contrib;
      } else if (lbl >= 0 && static_cast<size_t>(lbl) < n_cells) {
        const size_t col = static_cast<size_t>(lbl);
        vf_row[col] = static_cast<float>(static_cast<double>(vf_row[col]) + contrib);
      }
    }
    vf_row[n_cells] = static_cast<float>(sink_acc);
    vf_row[n_cells + 1] = static_cast<float>(sky_acc);
  }

  // Cell-major weights for contiguous MPI Gatherv: ol * n_sky_patches + sky_idx
  std::vector<double> weights_cm_local(n_local * n_sky_patches, 0.0);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t ol = 0; ol < n_local; ++ol) {
    const size_t c = c_start + ol;
    const double nx = in->cell_normals[c * 3 + 0];
    const double ny = in->cell_normals[c * 3 + 2];
    const double nz = -in->cell_normals[c * 3 + 1];
    const int32_t* lbl_row = viewed_labels_local.data() + ol * n_patches;
    double* w_cell = weights_cm_local.data() + ol * n_sky_patches;
    for (size_t sky_idx = 0; sky_idx < n_sky_actual; ++sky_idx) {
      const size_t p = sky_indices[sky_idx];
      if (lbl_row[p] == HIPATIA_LABEL_SKY) {
        const double px = a_all_vec[p * 3 + 0];
        const double py = a_all_vec[p * 3 + 2];
        const double pz = -a_all_vec[p * 3 + 1];
        const double omega = patch_data_vec[p * 4 + 3] * 4.0 * kPi;
        const double d = nx * px + ny * py + nz * pz;
        w_cell[sky_idx] = (d > 0.0) ? (d * omega) : 0.0;
      }
    }
  }

  // Collective exchanges (all timed in comm_time)
  std::vector<size_t> all_vf_bytes(static_cast<size_t>(ctx.vr_size));
  std::vector<size_t> all_lbl_bytes(static_cast<size_t>(ctx.vr_size));
  std::vector<size_t> all_tau_bytes(static_cast<size_t>(ctx.vr_size));
  std::vector<size_t> all_w_bytes(static_cast<size_t>(ctx.vr_size));
  for (int r = 0; r < ctx.vr_size; ++r) {
    const size_t rc_cnt = rank_cell_counts[static_cast<size_t>(r)];
    all_vf_bytes[static_cast<size_t>(r)] = rc_cnt * vf_stride * sizeof(float);
    all_lbl_bytes[static_cast<size_t>(r)] = rc_cnt * n_patches * sizeof(int32_t);
    all_tau_bytes[static_cast<size_t>(r)] = rc_cnt * n_patches * sizeof(float);
    all_w_bytes[static_cast<size_t>(r)] = rc_cnt * n_sky_patches * sizeof(double);
  }

  // View factors needed globally on every VR rank for Rad's LU factorization
  cache.view_factors.resize(n_cells * vf_stride);
  int rc = hipatia_mpi::mpi_allgatherv_bytes(
      vf_local.data(), n_local * vf_stride * sizeof(float),
      cache.view_factors.data(), all_vf_bytes, ctx.comm, comm_time);
  std::vector<float>().swap(vf_local);
  if (rc == 0 && is_receiver) {
    std::copy(cache.view_factors.begin(), cache.view_factors.end(), out->view_factors);
  }

  const bool vr_allgather = (gather_to_all != 0) && !use_world_gather_then_bcast;
  if (rc == 0) {
    if (vr_allgather) {
      rc = hipatia_mpi::mpi_allgatherv_bytes(
          is_shared_wall_local.data(), n_local * sizeof(uint8_t),
          out->is_shared_wall, rank_cell_counts, ctx.comm, comm_time);
    } else {
      rc = hipatia_mpi::mpi_gatherv_bytes(
          is_shared_wall_local.data(), n_local * sizeof(uint8_t),
          is_receiver ? out->is_shared_wall : nullptr, rank_cell_counts, 0, ctx.comm, comm_time);
    }
  }
  if (rc == 0) {
    if (vr_allgather) {
      rc = hipatia_mpi::mpi_allgatherv_bytes(
          viewed_labels_local.data(), n_local * n_patches * sizeof(int32_t),
          out->viewed_labels, all_lbl_bytes, ctx.comm, comm_time);
    } else {
      rc = hipatia_mpi::mpi_gatherv_bytes(
          viewed_labels_local.data(), n_local * n_patches * sizeof(int32_t),
          is_receiver ? out->viewed_labels : nullptr, all_lbl_bytes, 0, ctx.comm, comm_time);
    }
  }
  std::vector<int32_t>().swap(viewed_labels_local);

  if (rc == 0) {
    if (vr_allgather) {
      rc = hipatia_mpi::mpi_allgatherv_bytes(
          tau_local.data(), n_local * n_patches * sizeof(float),
          out->transmissivity_patches, all_tau_bytes, ctx.comm, comm_time);
    } else {
      rc = hipatia_mpi::mpi_gatherv_bytes(
          tau_local.data(), n_local * n_patches * sizeof(float),
          is_receiver ? out->transmissivity_patches : nullptr, all_tau_bytes, 0, ctx.comm, comm_time);
    }
  }

  std::vector<double> weights_cm_full;
  if (rc == 0) {
    if (is_receiver) {
      weights_cm_full.resize(n_cells * n_sky_patches);
    }
    if (vr_allgather) {
      rc = hipatia_mpi::mpi_allgatherv_bytes(
          weights_cm_local.data(), n_local * n_sky_patches * sizeof(double),
          weights_cm_full.data(), all_w_bytes, ctx.comm, comm_time);
    } else {
      rc = hipatia_mpi::mpi_gatherv_bytes(
          weights_cm_local.data(), n_local * n_sky_patches * sizeof(double),
          is_receiver ? weights_cm_full.data() : nullptr, all_w_bytes, 0, ctx.comm, comm_time);
    }
  }
  std::vector<double>().swap(weights_cm_local);

  if (rc == 0 && is_receiver) {
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t sky_idx = 0; sky_idx < n_sky_patches; ++sky_idx) {
      double* w_row = out->weights_sky_patches + sky_idx * n_cells;
      for (size_t c = 0; c < n_cells; ++c) {
        w_row[c] = weights_cm_full[c * n_sky_patches + sky_idx];
      }
    }
  }
  std::vector<double>().swap(weights_cm_full);

  if (rc == 0) {
    cache.valid = true;
    cache.n_cells = n_cells;
    cache.n_patches = n_patches;
    cache.c_start = c_start;
    cache.c_end = c_end;
    cache.patch_data = std::move(patch_data_vec);
    cache.a_all = std::move(a_all_vec);
    cache.transmissivity_local = std::move(tau_local);
  }

  const auto t_end = std::chrono::steady_clock::now();
  const double total_elapsed = std::chrono::duration<double>(t_end - t_start).count();
  const double vf_w_comm_delta = comm_time - (obs_comm_snapshot + rt_comm_delta);
  const double vf_w_s = std::max(0.0, std::chrono::duration<double>(t_end - t_rt_end).count() - vf_w_comm_delta);

  if (is_receiver && out != nullptr) {
    out->patches_prepare_time_seconds = patches_prepare_s;
    out->obstacles_time_seconds = obstacles_s;
    out->ray_tracing_time_seconds = ray_tracing_s;
    out->view_factors_weights_time_seconds = vf_w_s;
    out->proc_time_seconds = std::max(0.0, total_elapsed - comm_time);
  }

  if (rc == 0 && use_world_gather_then_bcast) {
    rc = bcast_view_outputs_world(out, n_cells, n_patches, ctx.world_rank, comm_time);
  }

  hipatia_mpi::release_vr_comm(ctx);
  if (out_comm_seconds != nullptr) {
    *out_comm_seconds = comm_time;
  }
  return rc;
}

}  // extern "C"
