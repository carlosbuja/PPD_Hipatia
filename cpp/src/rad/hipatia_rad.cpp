#include "hipatia_rad.h"
#include "../common/omp_utils.h"
#include "../mpi/hipatia_mpi.h"

#define FORCE_OPENBLAS_COMPLEX_STRUCT
#define LAPACK_COMPLEX_STRUCTURE
#include <cblas.h>
#include <lapacke.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

extern "C" void openblas_set_num_threads(int num_threads) __attribute__((weak));

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr float kDegToRadF = static_cast<float>(kPi / 180.0);
constexpr double kSolarConstant = 1367.0;

constexpr double kPerezEpsBins[8] = {
  1.0, 1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2
};

constexpr double kPerezCoeffs[8][20] = {
  { 1.3525,  -0.2576,  -0.2690,  -1.4366,  -0.7670,   0.0007,   1.2734,  -0.1233,
    2.8000,   0.6004,   1.2375,   1.0000,   1.8734,   0.6297,   0.9738,   0.2809,
    0.0356,  -0.1246,  -0.5718,   0.9938},
  {-1.2219,  -0.7730,   1.4148,   1.1016,  -0.2054,   0.0367,  -3.9128,   0.9156,
    6.9750,   0.1774,   6.4477,  -0.1239,  -1.5798,  -0.5081,  -1.7812,   0.1080,
    0.2624,   0.0672,  -0.2190,  -0.4285},
  {-1.1000,  -0.2515,   0.8952,   0.0156,   0.2782,  -0.1812,  -4.5000,   1.1766,
   24.7219, -13.0812, -37.7000,  34.8438,  -5.0000,   1.5218,   3.9229,  -2.6204,
   -0.0156,   0.1597,   0.4199,  -0.5562},
  {-0.5484,  -0.6654,  -0.2672,   0.7117,   0.7234,  -0.6219,  -5.6812,   2.6297,
   33.3389, -18.3000, -62.2500,  52.0781,  -3.5000,   0.0016,   1.1477,   0.1062,
    0.4659,  -0.3296,  -0.0876,  -0.0329},
  {-0.6000,  -0.3566,  -2.5000,   2.3250,   0.2937,   0.0496,  -5.6812,   1.8415,
   21.0000,  -4.7656, -21.5906,   7.2492,  -3.5000,  -0.1554,   1.4062,   0.3988,
    0.0032,   0.0766,  -0.0656,  -0.1294},
  {-1.0156,  -0.3670,   1.0078,   1.4051,   0.2875,  -0.5328,  -3.8500,   3.3750,
   14.0000,  -0.9999,  -7.1406,   7.5469,  -3.4000,  -0.1078,  -1.0750,   1.5702,
   -0.0672,   0.4016,   0.3017,  -0.4844},
  {-1.0000,   0.0211,   0.5025,  -0.5119,  -0.3000,   0.1922,   0.7023,  -1.6317,
   19.0000,  -5.0000,   1.2438,  -1.9094,  -4.0000,   0.0250,   0.3844,   0.2656,
    1.0468,  -0.3788,  -2.4517,   1.4656},
  {-1.0500,   0.0289,   0.4260,   0.3590,  -0.3250,   0.1156,   0.7781,   0.0025,
   31.0625, -14.5000, -46.1148,  55.3750,  -7.2312,   0.4050,  13.3500,   0.6234,
    1.5000,  -0.6426,   1.8564,   0.5636}
};

int validate_rad_contract(const HipatiaRadInput* in, const HipatiaRadOutput* out) {
  if (in == nullptr || out == nullptr) {
    return -1;
  }
  if (in->n_surfaces == 0 || in->n_cells == 0 || in->n_patches == 0 || in->n_timesteps == 0) {
    return -2;
  }
  if ((in->beam_mode != HIPATIA_BEAM_EUCLIDEAN &&
       in->beam_mode != HIPATIA_BEAM_ANGULAR &&
       in->beam_mode != HIPATIA_BEAM_AVERAGE) ||
      (in->sky_model != HIPATIA_SKY_ISOTROPIC &&
       in->sky_model != HIPATIA_SKY_ANISOTROPIC_PEREZ)) {
    return -3;
  }
  if (in->surf_zenith == nullptr || in->cell_surface == nullptr || in->cell_normals == nullptr ||
      in->cell_areas == nullptr || in->cell_rho == nullptr || in->cell_tau == nullptr ||
      in->patch_data == nullptr || in->a_all == nullptr ||
      in->transmissivity_patches == nullptr || in->view_factors == nullptr ||
      in->solar_az_deg == nullptr || in->solar_elev_deg == nullptr ||
      in->beam_horiz == nullptr || in->diffuse_horiz == nullptr ||
      (in->n_months > 0 && in->month_hour_offsets == nullptr)) {
    return -4;
  }
  if (out->beam_irradiance == nullptr || out->diffuse_irradiance == nullptr ||
      out->reflected_irradiance == nullptr || out->global_irradiance == nullptr ||
      out->unoccluded_beam_irradiance == nullptr || out->unoccluded_diffuse_irradiance == nullptr ||
      out->surf_unoccluded_reflected == nullptr || out->annual_metrics == nullptr ||
      (in->n_months > 0 && out->monthly_metrics == nullptr)) {
    return -5;
  }
  if (in->n_months > 0) {
    if (in->month_hour_offsets[0] != 0 ||
        in->month_hour_offsets[in->n_months] != in->n_timesteps) {
      return -6;
    }
    for (size_t m = 0; m < in->n_months; ++m) {
      if (in->month_hour_offsets[m + 1] < in->month_hour_offsets[m]) {
        return -6;
      }
    }
  }
  if (in->terrain_first_cell_idx < -1 ||
      in->terrain_first_cell_idx >= static_cast<int32_t>(in->n_cells)) {
    return -7;
  }
  for (size_t c = 0; c < in->n_cells; ++c) {
    const int32_t s = in->cell_surface[c];
    if (s < 0 || static_cast<size_t>(s) >= in->n_surfaces) {
      return -7;
    }
  }
  const size_t max_lapack = static_cast<size_t>(std::numeric_limits<lapack_int>::max());
  const size_t max_int = static_cast<size_t>(std::numeric_limits<int>::max());
  if (in->n_cells > max_lapack || in->n_timesteps > max_lapack ||
      in->n_patches > max_int || in->n_cells > max_int) {
    return -8;
  }
  if (!std::isfinite(in->min_solar_elevation) || !std::isfinite(in->aperture_area) ||
      !std::isfinite(in->hour_to_seconds) || !std::isfinite(in->hourly_tol_pct) ||
      !std::isfinite(in->terrain_reflectivity) ||
      in->hour_to_seconds <= 0.0 || in->aperture_area < 0.0) {
    return -9;
  }
  return 0;
}

void compute_beam_irradiance(const HipatiaRadInput* in,
                             HipatiaRadOutput* out,
                             const std::vector<double>& cell_ezs_e,
                             const std::vector<double>& cell_ezs_z,
                             const std::vector<double>& cell_ezs_s,
                             int n_threads) {
  const size_t N = in->n_cells;
  const size_t P = in->n_patches;
  const size_t T = in->n_timesteps;

  std::vector<size_t> act_t;
  act_t.reserve(T);
  for (size_t t = 0; t < T; ++t) {
    if ((in->solar_elev_deg[t] >= in->min_solar_elevation) && (in->beam_horiz[t] > 0.0)) {
      act_t.push_back(t);
    }
  }
  const size_t K = act_t.size();
  if (K == 0) {
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t c = 0; c < N; ++c) {
      std::fill_n(out->beam_irradiance + c * T, T, 0.0f);
      std::fill_n(out->unoccluded_beam_irradiance + c * T, T, 0.0f);
    }
    return;
  }

  std::vector<double> patch_az(P);
  std::vector<double> patch_el(P);
  std::vector<double> sin_patch_el;
  std::vector<double> cos_patch_el;
  double min_patch_el = std::numeric_limits<double>::infinity();
  double max_patch_el = -std::numeric_limits<double>::infinity();

  for (size_t p = 0; p < P; ++p) {
    patch_az[p] = in->patch_data[p * 4 + 1];
    patch_el[p] = in->patch_data[p * 4 + 2];
    if (patch_el[p] < min_patch_el) {
      min_patch_el = patch_el[p];
    }
    if (patch_el[p] > max_patch_el) {
      max_patch_el = patch_el[p];
    }
  }
  if (in->beam_mode == HIPATIA_BEAM_ANGULAR) {
    sin_patch_el.resize(P);
    cos_patch_el.resize(P);
    for (size_t p = 0; p < P; ++p) {
      sin_patch_el[p] = std::sin(patch_el[p]);
      cos_patch_el[p] = std::cos(patch_el[p]);
    }
  }

  std::vector<double> sun_e(K);
  std::vector<double> sun_z(K);
  std::vector<double> sun_s(K);
  std::vector<double> direct_val(K);
  std::vector<double> sin_el_val(K);
  std::vector<int32_t> idx0(K, -1);
  std::vector<int32_t> idx1;
  std::vector<int32_t> idx2;
  std::vector<int32_t> idx3;
  if (in->beam_mode == HIPATIA_BEAM_AVERAGE) {
    idx1.assign(K, -1);
    idx2.assign(K, -1);
    idx3.assign(K, -1);
  }

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t k = 0; k < K; ++k) {
    const size_t t = act_t[k];
    const double s_az = in->solar_az_deg[t] * kDegToRad;
    const double s_el = in->solar_elev_deg[t] * kDegToRad;
    const double cos_el = std::cos(s_el);
    const double sin_el = std::sin(s_el);

    sun_e[k] = cos_el * std::sin(s_az);
    sun_z[k] = sin_el;
    sun_s[k] = -cos_el * std::cos(s_az);
    direct_val[k] = in->beam_horiz[t];
    sin_el_val[k] = sin_el;

    if (in->beam_mode == HIPATIA_BEAM_EUCLIDEAN) {
      double best_d = std::numeric_limits<double>::infinity();
      size_t best_p = 0;
      for (size_t p = 0; p < P; ++p) {
        const double daz = std::abs(patch_az[p] - s_az);
        const double del = std::abs(patch_el[p] - s_el);
        const double d = std::sqrt(daz * daz + del * del);
        if (d < best_d) {
          best_d = d;
          best_p = p;
        }
      }
      idx0[k] = static_cast<int32_t>(best_p);
    } else if (in->beam_mode == HIPATIA_BEAM_ANGULAR) {
      double best_theta = std::numeric_limits<double>::infinity();
      size_t best_p = 0;
      for (size_t p = 0; p < P; ++p) {
        double cos_th = sin_el * sin_patch_el[p] +
                        cos_el * cos_patch_el[p] * std::cos(s_az - patch_az[p]);
        cos_th = std::clamp(cos_th, -1.0, 1.0);
        const double theta = std::acos(cos_th);
        if (theta < best_theta) {
          best_theta = theta;
          best_p = p;
        }
      }
      idx0[k] = static_cast<int32_t>(best_p);
    } else {
      double higher_el = max_patch_el;
      bool found_hi = false;
      double lower_el = min_patch_el;
      bool found_lo = false;
      for (size_t p = 0; p < P; ++p) {
        const double pe = patch_el[p];
        if (pe >= s_el) {
          if (!found_hi || pe < higher_el) {
            higher_el = pe;
            found_hi = true;
          }
        }
        if (pe <= s_el) {
          if (!found_lo || pe > lower_el) {
            lower_el = pe;
            found_lo = true;
          }
        }
      }

      int32_t le_ha = -1;
      int32_t le_la = -1;
      int32_t he_ha = -1;
      int32_t he_la = -1;
      for (size_t p = 0; p < P; ++p) {
        const double pe = patch_el[p];
        const double pa = patch_az[p];
        if (pe == lower_el) {
          if (pa >= s_az && le_ha < 0) {
            le_ha = static_cast<int32_t>(p);
          }
          if (pa <= s_az) {
            le_la = static_cast<int32_t>(p);
          }
        }
        if (pe == higher_el) {
          if (pa >= s_az && he_ha < 0) {
            he_ha = static_cast<int32_t>(p);
          }
          if (pa <= s_az) {
            he_la = static_cast<int32_t>(p);
          }
        }
      }
      idx0[k] = le_ha;
      idx1[k] = he_ha;
      idx2[k] = he_la;
      idx3[k] = le_la;
    }
  }

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < N; ++c) {
    const double ce = cell_ezs_e[c];
    const double cz = cell_ezs_z[c];
    const double cs = cell_ezs_s[c];
    const float* tau_row = in->transmissivity_patches + c * P;
    float* beam_row = out->beam_irradiance + c * T;
    float* unocc_row = out->unoccluded_beam_irradiance + c * T;
    std::fill_n(beam_row, T, 0.0f);
    std::fill_n(unocc_row, T, 0.0f);

    if (in->beam_mode != HIPATIA_BEAM_AVERAGE) {
      for (size_t k = 0; k < K; ++k) {
        const size_t t = act_t[k];
        const double dot_val = ce * sun_e[k] + cz * sun_z[k] + cs * sun_s[k];
        const double cos_sc = (dot_val > 0.0) ? dot_val : 0.0;
        const float unocc = static_cast<float>((cos_sc * direct_val[k]) / sin_el_val[k]);
        const float occ = tau_row[idx0[k]];
        unocc_row[t] = unocc;
        beam_row[t] = unocc * occ;
      }
    } else {
      for (size_t k = 0; k < K; ++k) {
        const size_t t = act_t[k];
        const double dot_val = ce * sun_e[k] + cz * sun_z[k] + cs * sun_s[k];
        const double cos_sc = (dot_val > 0.0) ? dot_val : 0.0;
        const float unocc = static_cast<float>((cos_sc * direct_val[k]) / sin_el_val[k]);
        const double oa = (idx0[k] >= 0) ? static_cast<double>(tau_row[idx0[k]]) : 0.0;
        const double ob = (idx1[k] >= 0) ? static_cast<double>(tau_row[idx1[k]]) : 0.0;
        const double oc = (idx2[k] >= 0) ? static_cast<double>(tau_row[idx2[k]]) : 0.0;
        const double od = (idx3[k] >= 0) ? static_cast<double>(tau_row[idx3[k]]) : 0.0;
        const double occ_avg = (oa + ob + oc + od) / 4.0;
        unocc_row[t] = unocc;
        beam_row[t] = static_cast<float>(static_cast<double>(unocc) * occ_avg);
      }
    }
  }
}

void compute_diffuse_isotropic(const HipatiaRadInput* in,
                               HipatiaRadOutput* out,
                               int n_threads) {
  const size_t N = in->n_cells;
  const size_t P = in->n_patches;
  const size_t T = in->n_timesteps;

  std::vector<float> omega_f(P);
  std::vector<uint8_t> sky_elev_mask(P);
  for (size_t p = 0; p < P; ++p) {
    omega_f[p] = 4.0f * static_cast<float>(in->patch_data[p * 4 + 3]);
    sky_elev_mask[p] = (in->patch_data[p * 4 + 2] > 0.0) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
  }

  std::vector<float> dh_used(T, 0.0f);
  const float min_el_f = static_cast<float>(in->min_solar_elevation);
  for (size_t t = 0; t < T; ++t) {
    const float elev_f = static_cast<float>(in->solar_elev_deg[t]);
    if (elev_f >= min_el_f) {
      dh_used[t] = static_cast<float>(in->diffuse_horiz[t]);
    }
  }

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < N; ++c) {
    const double nx = static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 0]));
    const double ny = static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 1]));
    const double nz = static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 2]));
    const float* tau_row = in->transmissivity_patches + c * P;

    double occ_sum = 0.0;
    double unocc_sum = 0.0;
    for (size_t p = 0; p < P; ++p) {
      const double d = in->a_all[p * 3 + 0] * nx +
                       in->a_all[p * 3 + 1] * ny +
                       in->a_all[p * 3 + 2] * nz;
      const float cos_a = (d > 0.0) ? static_cast<float>(d) : 0.0f;
      const float base_w = cos_a * omega_f[p];
      occ_sum += static_cast<double>(base_w * tau_row[p]);
      if (sky_elev_mask[p] != 0) {
        unocc_sum += static_cast<double>(base_w);
      }
    }
    const float v_occ = static_cast<float>(occ_sum);
    const float v_unocc = static_cast<float>(unocc_sum);
    float* diff_row = out->diffuse_irradiance + c * T;
    float* unocc_row = out->unoccluded_diffuse_irradiance + c * T;
    for (size_t t = 0; t < T; ++t) {
      const float d_t = dh_used[t];
      diff_row[t] = v_occ * d_t;
      unocc_row[t] = v_unocc * d_t;
    }
  }
}

void compute_diffuse_anisotropic_perez(const HipatiaRadInput* in,
                                       HipatiaRadOutput* out,
                                       const std::vector<double>& cell_ezs_e,
                                       const std::vector<double>& cell_ezs_z,
                                       const std::vector<double>& cell_ezs_s,
                                       int n_threads) {
  const size_t N = in->n_cells;
  const size_t P = in->n_patches;
  const size_t T = in->n_timesteps;

  auto zero_diffuse_outputs = [&]() {
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t c = 0; c < N; ++c) {
      std::fill_n(out->diffuse_irradiance + c * T, T, 0.0f);
      std::fill_n(out->unoccluded_diffuse_irradiance + c * T, T, 0.0f);
    }
  };

  const float min_el_f = static_cast<float>(in->min_solar_elevation);
  std::vector<size_t> act_t;
  act_t.reserve(T);
  for (size_t t = 0; t < T; ++t) {
    const float sel_f = static_cast<float>(in->solar_elev_deg[t]);
    const float dh_f = static_cast<float>(in->diffuse_horiz[t]);
    if ((sel_f >= min_el_f) && (dh_f > 0.0f)) {
      act_t.push_back(t);
    }
  }
  const size_t K = act_t.size();
  if (K == 0) {
    zero_diffuse_outputs();
    return;
  }

  // Classify patches: sky patches (elev > 0) always active; include any non-sky patch only if tau != 0
  std::vector<uint8_t> patch_is_sky(P, 0);
  std::vector<uint8_t> patch_need_occ(P, 0);
  size_t n_sky = 0;
  for (size_t p = 0; p < P; ++p) {
    if (in->patch_data[p * 4 + 2] > 0.0) {
      patch_is_sky[p] = 1;
      patch_need_occ[p] = 1;
      ++n_sky;
    }
  }
  if (n_threads <= 1) {
    for (size_t c = 0; c < N; ++c) {
      const float* tau_row = in->transmissivity_patches + c * P;
      for (size_t p = 0; p < P; ++p) {
        if (patch_need_occ[p] == 0 && tau_row[p] != 0.0f) {
          patch_need_occ[p] = 1;
        }
      }
    }
  } else {
    std::vector<uint8_t> thread_need(static_cast<size_t>(n_threads) * P, 0);
#pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      uint8_t* loc = thread_need.data() + static_cast<size_t>(tid) * P;
#pragma omp for schedule(static)
      for (size_t c = 0; c < N; ++c) {
        const float* tau_row = in->transmissivity_patches + c * P;
        for (size_t p = 0; p < P; ++p) {
          if (loc[p] == 0 && tau_row[p] != 0.0f) {
            loc[p] = 1;
          }
        }
      }
    }
    for (int tid = 0; tid < n_threads; ++tid) {
      const uint8_t* loc = thread_need.data() + static_cast<size_t>(tid) * P;
      for (size_t p = 0; p < P; ++p) {
        if (loc[p] != 0) {
          patch_need_occ[p] = 1;
        }
      }
    }
  }

  std::vector<size_t> act_p;
  act_p.reserve(P);
  for (size_t p = 0; p < P; ++p) {
    if (patch_is_sky[p] != 0) {
      act_p.push_back(p);
    }
  }
  for (size_t p = 0; p < P; ++p) {
    if (patch_is_sky[p] == 0 && patch_need_occ[p] != 0) {
      act_p.push_back(p);
    }
  }
  const size_t P_act = act_p.size();
  const size_t P_sky = n_sky;
  if (P_act == 0 || P_sky == 0) {
    zero_diffuse_outputs();
    return;
  }

  double af_sum = 0.0;
  for (size_t p = 0; p < P; ++p) {
    af_sum += in->patch_data[p * 4 + 3];
  }
  const double fallback_omega = 4.0 * kPi / static_cast<double>(P);

  std::vector<double> p_dir_e(P_act);
  std::vector<double> p_dir_z(P_act);
  std::vector<double> p_dir_s(P_act);
  std::vector<double> omega_act(P_act);
  std::vector<double> cos_zeta_act(P_act);
  std::vector<double> cos_zeta_safe(P_act);

  for (size_t pi = 0; pi < P_act; ++pi) {
    const size_t p = act_p[pi];
    const double p_az = in->patch_data[p * 4 + 1];
    const double p_el = in->patch_data[p * 4 + 2];
    const double cos_el = std::cos(p_el);
    p_dir_e[pi] = cos_el * std::sin(p_az);
    p_dir_z[pi] = std::sin(p_el);
    p_dir_s[pi] = -cos_el * std::cos(p_az);

    const double cz = std::cos(0.5 * kPi - p_el);
    cos_zeta_act[pi] = cz;
    cos_zeta_safe[pi] = (cz > 0.017) ? cz : 0.017;

    if (af_sum > 0.0) {
      omega_act[pi] = 4.0 * kPi * (in->patch_data[p * 4 + 3] / af_sum);
    } else {
      omega_act[pi] = fallback_omega;
    }
  }

  // Per active hour Perez atmospheric parameters (preserving Python's float32 1D input chain)
  const bool use_spencer = (in->n_months > 0 && in->hours_per_day > 0);
  const double days_in_year = use_spencer ? static_cast<double>(T / in->hours_per_day) : 1.0;

  std::vector<double> a_c(K);
  std::vector<double> b_c(K);
  std::vector<double> c_c(K);
  std::vector<double> d_c(K);
  std::vector<double> e_c(K);
  std::vector<double> s_dir_e(K);
  std::vector<double> s_dir_z(K);
  std::vector<double> s_dir_s(K);
  std::vector<double> dh_act(K);

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t k = 0; k < K; ++k) {
    const size_t t = act_t[k];
    const float dh_f = static_cast<float>(in->diffuse_horiz[t]);
    const float bh_f = static_cast<float>(in->beam_horiz[t]);
    const float saz_f = static_cast<float>(in->solar_az_deg[t]);
    const float sel_f = static_cast<float>(in->solar_elev_deg[t]);
    dh_act[k] = static_cast<double>(dh_f);

    double eps0 = 1.0;
    if (use_spencer) {
      const size_t day_idx = t / in->hours_per_day;
      const double gamma_doy = 2.0 * kPi * static_cast<double>(day_idx) / days_in_year;
      eps0 = 1.000110 +
             0.034221 * std::cos(gamma_doy) +
             0.001280 * std::sin(gamma_doy) +
             0.000719 * std::cos(2.0 * gamma_doy) +
             0.000077 * std::sin(2.0 * gamma_doy);
    }

    const float sel_rad_f = sel_f * kDegToRadF;
    const float sz_deg_f = 90.0f - sel_f;
    const float sz_rad_f = sz_deg_f * kDegToRadF;
    const float saz_rad_f = saz_f * kDegToRadF;

    const float sin_el_f = std::sin(sel_rad_f);
    const float dni_f = (sin_el_f != 0.0f) ? (bh_f / sin_el_f) : 0.0f;

    const double cos_z_ky = static_cast<double>(std::cos(sz_rad_f));
    const double sz_deg_d = static_cast<double>(sz_deg_f);
    const double am = (sz_deg_f < 90.0f)
                          ? (1.0 / (cos_z_ky + 0.50572 * std::pow(96.07995 - sz_deg_d, -1.6364)))
                          : 0.0;

    const double ktz3 = 1.041 * static_cast<double>(sz_rad_f * sz_rad_f * sz_rad_f);
    const double dh_d = static_cast<double>(dh_f);
    const double dhi_safe = (dh_f > 1e-3f) ? dh_d : 1.0;
    const double eps = (dh_f > 1e-3f)
                           ? (((dh_d + static_cast<double>(dni_f)) / dhi_safe + ktz3) / (1.0 + ktz3))
                           : 1.0;
    const double delta = (dh_d * am) / (kSolarConstant * eps0);

    int bin = 0;
    while (bin < 7 && eps >= kPerezEpsBins[bin + 1]) {
      ++bin;
    }
    const double* cf = kPerezCoeffs[bin];
    const double Z = static_cast<double>(sz_rad_f);
    const double deff = (eps > 1.065 && eps < 2.8) ? std::max(0.2, delta) : delta;

    a_c[k] = cf[0] + cf[1] * Z + deff * (cf[2] + cf[3] * Z);
    b_c[k] = cf[4] + cf[5] * Z + deff * (cf[6] + cf[7] * Z);
    e_c[k] = cf[16] + cf[17] * Z + deff * (cf[18] + cf[19] * Z);

    if (bin == 0) {
      const double c_base = deff * (cf[8] + cf[9] * Z);
      c_c[k] = std::exp(std::pow(c_base, cf[10])) - cf[11];
      d_c[k] = -std::exp(deff * (cf[12] + cf[13] * Z)) + cf[14] + deff * cf[15];
    } else {
      c_c[k] = cf[8] + cf[9] * Z + deff * (cf[10] + cf[11] * Z);
      d_c[k] = cf[12] + cf[13] * Z + deff * (cf[14] + cf[15] * Z);
    }

    const float c_el_f = std::cos(sel_rad_f);
    const float c_az_f = std::cos(saz_rad_f);
    const float s_az_f = std::sin(saz_rad_f);
    s_dir_e[k] = static_cast<double>(c_el_f * s_az_f);
    s_dir_z[k] = static_cast<double>(sin_el_f);
    s_dir_s[k] = static_cast<double>(-c_el_f * c_az_f);
  }

  // Evaluate relative sky luminance l_vi on (P_act, K) and normalize by K(t) over P_sky
  std::vector<double> l_scaled(P_act * K);
  std::vector<double> norm_sum(K, 0.0);

  if (n_threads <= 1) {
    for (size_t pi = 0; pi < P_act; ++pi) {
      const double pe = p_dir_e[pi];
      const double pz = p_dir_z[pi];
      const double ps = p_dir_s[pi];
      const double inv_cz = 1.0 / cos_zeta_safe[pi];
      const double sky_w = (pi < P_sky) ? (cos_zeta_act[pi] * omega_act[pi]) : 0.0;
      double* l_row = l_scaled.data() + pi * K;

      for (size_t k = 0; k < K; ++k) {
        double cos_g = pe * s_dir_e[k] + pz * s_dir_z[k] + ps * s_dir_s[k];
        cos_g = std::clamp(cos_g, -1.0, 1.0);
        const double gam = std::acos(cos_g);
        const double exp_arg = std::clamp(b_c[k] * inv_cz, -50.0, 50.0);
        const double phi = std::max(0.0, 1.0 + a_c[k] * std::exp(exp_arg));
        const double psi = std::max(0.0, 1.0 + c_c[k] * std::exp(d_c[k] * gam) + e_c[k] * (cos_g * cos_g));
        const double rad = phi * psi;
        l_row[k] = rad;
        if (pi < P_sky) {
          norm_sum[k] += rad * sky_w;
        }
      }
    }

    for (size_t k = 0; k < K; ++k) {
      norm_sum[k] = (norm_sum[k] > 1e-6) ? (dh_act[k] / norm_sum[k]) : 0.0;
    }
    for (size_t pi = 0; pi < P_act; ++pi) {
      double* l_row = l_scaled.data() + pi * K;
      for (size_t k = 0; k < K; ++k) {
        l_row[k] *= norm_sum[k];
      }
    }
  } else {
    int actual_threads = 1;
    std::vector<double> thread_norm(static_cast<size_t>(n_threads) * K, 0.0);
#pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#pragma omp single
      {
        actual_threads = omp_get_num_threads();
      }
#else
      const int tid = 0;
#endif
      double* loc_norm = thread_norm.data() + static_cast<size_t>(tid) * K;
#pragma omp for schedule(static)
      for (size_t pi = 0; pi < P_act; ++pi) {
        const double pe = p_dir_e[pi];
        const double pz = p_dir_z[pi];
        const double ps = p_dir_s[pi];
        const double inv_cz = 1.0 / cos_zeta_safe[pi];
        const double sky_w = (pi < P_sky) ? (cos_zeta_act[pi] * omega_act[pi]) : 0.0;
        double* l_row = l_scaled.data() + pi * K;

        for (size_t k = 0; k < K; ++k) {
          double cos_g = pe * s_dir_e[k] + pz * s_dir_z[k] + ps * s_dir_s[k];
          cos_g = std::clamp(cos_g, -1.0, 1.0);
          const double gam = std::acos(cos_g);
          const double exp_arg = std::clamp(b_c[k] * inv_cz, -50.0, 50.0);
          const double phi = std::max(0.0, 1.0 + a_c[k] * std::exp(exp_arg));
          const double psi = std::max(0.0, 1.0 + c_c[k] * std::exp(d_c[k] * gam) + e_c[k] * (cos_g * cos_g));
          const double rad = phi * psi;
          l_row[k] = rad;
          if (pi < P_sky) {
            loc_norm[k] += rad * sky_w;
          }
        }
      }

#pragma omp for schedule(static)
      for (size_t k = 0; k < K; ++k) {
        double sum_k = 0.0;
        for (int t_id = 0; t_id < actual_threads; ++t_id) {
          sum_k += thread_norm[static_cast<size_t>(t_id) * K + k];
        }
        norm_sum[k] = (sum_k > 1e-6) ? (dh_act[k] / sum_k) : 0.0;
      }

#pragma omp for schedule(static)
      for (size_t pi = 0; pi < P_act; ++pi) {
        double* l_row = l_scaled.data() + pi * K;
        for (size_t k = 0; k < K; ++k) {
          l_row[k] *= norm_sum[k];
        }
      }
    }
  }

  // Blocked DGEMM over cell chunks (single-threaded OpenBLAS per OpenMP thread to avoid oversubscription)
  const size_t cell_block = (n_threads > 1) ? std::min<size_t>(64, N) : std::min<size_t>(256, N);
  const size_t n_blocks = (N + cell_block - 1) / cell_block;

#pragma omp parallel num_threads(n_threads) if(n_threads > 1)
  {
    std::vector<double> w_occ_blk(cell_block * P_act);
    std::vector<double> w_unocc_blk(cell_block * P_sky);
    std::vector<double> e_occ_blk(cell_block * K);
    std::vector<double> e_unocc_blk(cell_block * K);

#pragma omp for schedule(dynamic, 1)
    for (size_t blk = 0; blk < n_blocks; ++blk) {
      const size_t c_start = blk * cell_block;
      const size_t n_blk = std::min(cell_block, N - c_start);

      for (size_t bc = 0; bc < n_blk; ++bc) {
        const size_t c = c_start + bc;
        const double ce = cell_ezs_e[c];
        const double cz = cell_ezs_z[c];
        const double cs = cell_ezs_s[c];
        const float* tau_row = in->transmissivity_patches + c * P;
        double* wo_row = w_occ_blk.data() + bc * P_act;
        double* wu_row = w_unocc_blk.data() + bc * P_sky;

        for (size_t pi = 0; pi < P_sky; ++pi) {
          const double d = ce * p_dir_e[pi] + cz * p_dir_z[pi] + cs * p_dir_s[pi];
          const double base_w = (d > 0.0) ? (d * omega_act[pi]) : 0.0;
          wu_row[pi] = base_w;
          wo_row[pi] = base_w * static_cast<double>(tau_row[act_p[pi]]);
        }
        for (size_t pi = P_sky; pi < P_act; ++pi) {
          const double d = ce * p_dir_e[pi] + cz * p_dir_z[pi] + cs * p_dir_s[pi];
          const double base_w = (d > 0.0) ? (d * omega_act[pi]) : 0.0;
          wo_row[pi] = base_w * static_cast<double>(tau_row[act_p[pi]]);
        }
      }

      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  static_cast<int>(n_blk), static_cast<int>(K), static_cast<int>(P_act),
                  1.0, w_occ_blk.data(), static_cast<int>(P_act),
                  l_scaled.data(), static_cast<int>(K),
                  0.0, e_occ_blk.data(), static_cast<int>(K));

      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                  static_cast<int>(n_blk), static_cast<int>(K), static_cast<int>(P_sky),
                  1.0, w_unocc_blk.data(), static_cast<int>(P_sky),
                  l_scaled.data(), static_cast<int>(K),
                  0.0, e_unocc_blk.data(), static_cast<int>(K));

      for (size_t bc = 0; bc < n_blk; ++bc) {
        const size_t c = c_start + bc;
        const double* eo_row = e_occ_blk.data() + bc * K;
        const double* eu_row = e_unocc_blk.data() + bc * K;
        float* diff_row = out->diffuse_irradiance + c * T;
        float* unocc_row = out->unoccluded_diffuse_irradiance + c * T;
        std::fill_n(diff_row, T, 0.0f);
        std::fill_n(unocc_row, T, 0.0f);
        for (size_t k = 0; k < K; ++k) {
          const size_t t = act_t[k];
          diff_row[t] = static_cast<float>(std::max(0.0, eo_row[k]));
          unocc_row[t] = static_cast<float>(std::max(0.0, eu_row[k]));
        }
      }
    }
  }
}

}  // namespace

extern "C" {

int hipatia_rad_run(const HipatiaRadInput* in, HipatiaRadOutput* out) {
  const int rc_contract = validate_rad_contract(in, out);
  if (rc_contract != 0) {
    return rc_contract;
  }

  const int n_threads = hipatia_detail::resolve_omp_threads(in->num_threads);
  if (openblas_set_num_threads != nullptr) {
    openblas_set_num_threads(1);
  }

  const auto t_total_0 = std::chrono::steady_clock::now();

  const size_t S = in->n_surfaces;
  const size_t N = in->n_cells;
  const size_t P = in->n_patches;
  const size_t T = in->n_timesteps;

  // Quantize cell_normals through float to match Python's float32 polygon-normal conversion
  std::vector<double> cell_ezs_e(N);
  std::vector<double> cell_ezs_z(N);
  std::vector<double> cell_ezs_s(N);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t c = 0; c < N; ++c) {
    cell_ezs_e[c] = static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 0]));
    cell_ezs_z[c] = static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 2]));
    cell_ezs_s[c] = -static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 1]));
  }

  // Stage 1: beam_irradiance
  const auto t_beam_0 = std::chrono::steady_clock::now();
  compute_beam_irradiance(in, out, cell_ezs_e, cell_ezs_z, cell_ezs_s, n_threads);
  const auto t_beam_1 = std::chrono::steady_clock::now();
  out->beam_time_seconds = std::chrono::duration<double>(t_beam_1 - t_beam_0).count();

  // Stage 2: diffuse_irradiance
  const auto t_diff_0 = std::chrono::steady_clock::now();
  if (in->sky_model == HIPATIA_SKY_ISOTROPIC) {
    compute_diffuse_isotropic(in, out, n_threads);
  } else {
    compute_diffuse_anisotropic_perez(in, out, cell_ezs_e, cell_ezs_z, cell_ezs_s, n_threads);
  }
  const auto t_diff_1 = std::chrono::steady_clock::now();
  out->diffuse_time_seconds = std::chrono::duration<double>(t_diff_1 - t_diff_0).count();

  {
    std::vector<double>().swap(cell_ezs_e);
    std::vector<double>().swap(cell_ezs_z);
    std::vector<double>().swap(cell_ezs_s);
  }

  // Stage 3: reflected_irradiance (Single O(N^3) LU in LAPACK_COL_MAJOR + active columns solve)
  const size_t vf_stride = N + 2;
  const lapack_int n_lap = static_cast<lapack_int>(N);

  const auto t_lu_0 = std::chrono::steady_clock::now();
  std::vector<double> A_col(N * N);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t col = 0; col < N; ++col) {
    double* a_col_ptr = A_col.data() + col * N;
    for (size_t row = 0; row < N; ++row) {
      const double vf_val = static_cast<double>(in->view_factors[row * vf_stride + col]);
      a_col_ptr[row] = ((row == col) ? 1.0 : 0.0) - in->cell_rho[row] * vf_val;
    }
  }
  std::vector<lapack_int> ipiv(N);
  if (openblas_set_num_threads != nullptr && n_threads > 1 && N >= 1024) {
    openblas_set_num_threads(n_threads);
  }
  const lapack_int lu_info = LAPACKE_dgetrf(LAPACK_COL_MAJOR, n_lap, n_lap, A_col.data(), n_lap, ipiv.data());
  if (openblas_set_num_threads != nullptr) {
    openblas_set_num_threads(1);
  }
  const auto t_lu_1 = std::chrono::steady_clock::now();
  out->reflected_lu_time_seconds = std::chrono::duration<double>(t_lu_1 - t_lu_0).count();
  if (lu_info != 0) {
    return -10;
  }

  const auto t_solve_0 = std::chrono::steady_clock::now();
  std::vector<uint8_t> rad_active_mask(T, 0);
  if (n_threads <= 1) {
    for (size_t c = 0; c < N; ++c) {
      if (in->cell_rho[c] == 0.0) {
        continue;
      }
      const float* beam_row = out->beam_irradiance + c * T;
      const float* diff_row = out->diffuse_irradiance + c * T;
      for (size_t t = 0; t < T; ++t) {
        if (beam_row[t] != 0.0f || diff_row[t] != 0.0f) {
          rad_active_mask[t] = 1;
        }
      }
    }
  } else {
    std::vector<uint8_t> thread_mask(static_cast<size_t>(n_threads) * T, 0);
#pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      uint8_t* loc = thread_mask.data() + static_cast<size_t>(tid) * T;
#pragma omp for schedule(static)
      for (size_t c = 0; c < N; ++c) {
        if (in->cell_rho[c] == 0.0) {
          continue;
        }
        const float* beam_row = out->beam_irradiance + c * T;
        const float* diff_row = out->diffuse_irradiance + c * T;
        for (size_t t = 0; t < T; ++t) {
          if (beam_row[t] != 0.0f || diff_row[t] != 0.0f) {
            loc[t] = 1;
          }
        }
      }
    }
    for (int tid = 0; tid < n_threads; ++tid) {
      const uint8_t* loc = thread_mask.data() + static_cast<size_t>(tid) * T;
      for (size_t t = 0; t < T; ++t) {
        if (loc[t] != 0) {
          rad_active_mask[t] = 1;
        }
      }
    }
  }
  std::vector<size_t> rad_act_t;
  rad_act_t.reserve(T);
  for (size_t t = 0; t < T; ++t) {
    if (rad_active_mask[t] != 0) {
      rad_act_t.push_back(t);
    }
  }
  const size_t K_rad = rad_act_t.size();

  std::vector<double> refl_act;
  if (K_rad > 0) {
    std::vector<double> rhs_J(N * K_rad);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t k = 0; k < K_rad; ++k) {
      const size_t t = rad_act_t[k];
      double* col_ptr = rhs_J.data() + k * N;
      for (size_t c = 0; c < N; ++c) {
        const double b_plus_d = static_cast<double>(out->beam_irradiance[c * T + t]) +
                                static_cast<double>(out->diffuse_irradiance[c * T + t]);
        col_ptr[c] = in->cell_rho[c] * b_plus_d;
      }
    }

    if (n_threads <= 1 || K_rad <= 1) {
      const lapack_int solve_info = LAPACKE_dgetrs(
          LAPACK_COL_MAJOR, 'N', n_lap, static_cast<lapack_int>(K_rad),
          A_col.data(), n_lap, ipiv.data(), rhs_J.data(), n_lap);
      if (solve_info != 0) {
        return -11;
      }
    } else {
      int solve_err = 0;
#pragma omp parallel num_threads(n_threads) reduction(|:solve_err)
      {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
#else
        const int tid = 0;
        const int nthr = 1;
#endif
        const size_t k_begin = (K_rad * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
        const size_t k_end = (K_rad * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
        if (k_end > k_begin) {
          const lapack_int nrhs_loc = static_cast<lapack_int>(k_end - k_begin);
          const lapack_int info = LAPACKE_dgetrs(
              LAPACK_COL_MAJOR, 'N', n_lap, nrhs_loc,
              A_col.data(), n_lap, ipiv.data(), rhs_J.data() + k_begin * N, n_lap);
          if (info != 0) {
            solve_err = 1;
          }
        }
      }
      if (solve_err != 0) {
        return -11;
      }
    }

    // Free LU matrix and pivots before allocating dense view_factors double buffer
    {
      std::vector<double>().swap(A_col);
      std::vector<lapack_int>().swap(ipiv);
    }

    std::vector<double> vf_f64(N * N);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t row = 0; row < N; ++row) {
      const float* vf_src = in->view_factors + row * vf_stride;
      double* vf_dst = vf_f64.data() + row * N;
      for (size_t col = 0; col < N; ++col) {
        vf_dst[col] = static_cast<double>(vf_src[col]);
      }
    }

    refl_act.resize(N * K_rad);
    if (n_threads <= 1 || N < 64) {
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  static_cast<int>(N), static_cast<int>(K_rad), static_cast<int>(N),
                  1.0, vf_f64.data(), static_cast<int>(N),
                  rhs_J.data(), static_cast<int>(N),
                  0.0, refl_act.data(), static_cast<int>(K_rad));
    } else {
#pragma omp parallel num_threads(n_threads)
      {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nthr = omp_get_num_threads();
#else
        const int tid = 0;
        const int nthr = 1;
#endif
        const size_t r_begin = (N * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
        const size_t r_end = (N * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
        if (r_end > r_begin) {
          cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                      static_cast<int>(r_end - r_begin), static_cast<int>(K_rad), static_cast<int>(N),
                      1.0, vf_f64.data() + r_begin * N, static_cast<int>(N),
                      rhs_J.data(), static_cast<int>(N),
                      0.0, refl_act.data() + r_begin * K_rad, static_cast<int>(K_rad));
        }
      }
    }
  } else {
    std::vector<double>().swap(A_col);
    std::vector<lapack_int>().swap(ipiv);
  }

  // Unoccluded reflected irradiance shared per parent surface (S x T)
  if (in->terrain_first_cell_idx >= 0) {
    const size_t tfc = static_cast<size_t>(in->terrain_first_cell_idx);
    const float* ub_tfc = out->unoccluded_beam_irradiance + tfc * T;
    const float* ud_tfc = out->unoccluded_diffuse_irradiance + tfc * T;
    std::vector<double> terrain_ghi(T);
    for (size_t t = 0; t < T; ++t) {
      terrain_ghi[t] = static_cast<double>(ub_tfc[t] + ud_tfc[t]);
    }
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t s = 0; s < S; ++s) {
      const double gvf = 0.5 * (1.0 - std::cos(in->surf_zenith[s]));
      const double tr = in->terrain_reflectivity;
      float* dst = out->surf_unoccluded_reflected + s * T;
      for (size_t t = 0; t < T; ++t) {
        dst[t] = static_cast<float>((tr * terrain_ghi[t]) * gvf);
      }
    }
  } else {
    std::fill_n(out->surf_unoccluded_reflected, S * T, 0.0f);
  }

  const auto t_solve_1 = std::chrono::steady_clock::now();
  out->reflected_solve_time_seconds = std::chrono::duration<double>(t_solve_1 - t_solve_0).count();

  // Stages 4 + 5 + 6: Fused global_irradiance + cell shading metrics + energy_balance
  const auto t_epi_0 = std::chrono::steady_clock::now();

  std::vector<double> eb_abs(T, 0.0);
  std::vector<double> eb_sky(T, 0.0);
  std::vector<double> eb_sink(T, 0.0);
  std::vector<double> eb_lost(T, 0.0);

  const size_t n_months = in->n_months;
  const size_t seg_count = (n_months > 0) ? n_months : 1;

  auto process_epilogue_cell = [&](size_t c,
                                   double* loc_abs,
                                   double* loc_sky,
                                   double* loc_sink,
                                   double* loc_lost) {
    const float* beam_row = out->beam_irradiance + c * T;
    const float* diff_row = out->diffuse_irradiance + c * T;
    float* refl_row = out->reflected_irradiance + c * T;
    float* glob_row = out->global_irradiance + c * T;
    const float* ubeam_row = out->unoccluded_beam_irradiance + c * T;
    const float* udiff_row = out->unoccluded_diffuse_irradiance + c * T;
    const float* urefl_row = out->surf_unoccluded_reflected + static_cast<size_t>(in->cell_surface[c]) * T;

    std::fill_n(refl_row, T, 0.0f);
    if (K_rad > 0) {
      const double* refl_c = refl_act.data() + c * K_rad;
      for (size_t k = 0; k < K_rad; ++k) {
        refl_row[rad_act_t[k]] = static_cast<float>(refl_c[k]);
      }
    }

    const double area = static_cast<double>(static_cast<float>(in->cell_areas[c]));
    const double rho = static_cast<double>(static_cast<float>(in->cell_rho[c]));
    const double tau = static_cast<double>(static_cast<float>(in->cell_tau[c]));
    const double f_sink = static_cast<double>(in->view_factors[c * vf_stride + N]);
    const double f_sky = static_cast<double>(in->view_factors[c * vf_stride + N + 1]);
    const double w_abs = area * (1.0 - rho - tau);
    const double w_sky = area * rho * f_sky;
    const double w_sink = area * rho * f_sink;
    const double w_lost = area * tau;

    double ba = 0.0;
    double dfa = 0.0;
    double rfa = 0.0;
    double gla = 0.0;
    double uba = 0.0;
    double udfa = 0.0;
    double urfa = 0.0;
    size_t bsha_cnt = 0;

    for (size_t m = 0; m < seg_count; ++m) {
      const size_t h0 = (n_months > 0) ? in->month_hour_offsets[m] : 0;
      const size_t h1 = (n_months > 0) ? in->month_hour_offsets[m + 1] : T;

      double bm = 0.0;
      double dfm = 0.0;
      double rfm = 0.0;
      double glm = 0.0;
      double ubm = 0.0;
      double udfm = 0.0;
      double urfm = 0.0;
      size_t bshm_cnt = 0;

      for (size_t t = h0; t < h1; ++t) {
        const float b_f = beam_row[t];
        const float d_f = diff_row[t];
        const float r_f = refl_row[t];
        const float g_f = b_f + d_f + r_f;
        glob_row[t] = g_f;

        const double b_d = static_cast<double>(b_f);
        const double d_d = static_cast<double>(d_f);
        const double r_d = static_cast<double>(r_f);
        const double g_d = static_cast<double>(g_f);

        bm += b_d;
        dfm += d_d;
        rfm += r_d;
        glm += g_d;
        ubm += static_cast<double>(ubeam_row[t]);
        udfm += static_cast<double>(udiff_row[t]);
        urfm += static_cast<double>(urefl_row[t]);
        if (b_f > 0.0f) {
          ++bshm_cnt;
        }

        loc_abs[t] += w_abs * g_d;
        loc_sky[t] += w_sky * g_d;
        loc_sink[t] += w_sink * g_d;
        loc_lost[t] += w_lost * r_d;
      }

      ba += bm;
      dfa += dfm;
      rfa += rfm;
      gla += glm;
      uba += ubm;
      udfa += udfm;
      urfa += urfm;
      bsha_cnt += bshm_cnt;

      if (n_months > 0) {
        const float bm_f = static_cast<float>(bm);
        const float dfm_f = static_cast<float>(dfm);
        const float rfm_f = static_cast<float>(rfm);
        const float glm_f = static_cast<float>(glm);
        const float ubm_f = static_cast<float>(ubm);
        const float udfm_f = static_cast<float>(udfm);
        const float urfm_f = static_cast<float>(urfm);
        const float ogm_f = bm_f + dfm_f;
        const float ugm_f = ubm_f + udfm_f;

        float* m_base = out->monthly_metrics + (c * HIPATIA_RAD_METRIC_COUNT) * n_months;
        m_base[HIPATIA_METRIC_BEAM_IRRADIANCE * n_months + m] = bm_f;
        m_base[HIPATIA_METRIC_DIFFUSE_IRRADIANCE * n_months + m] = dfm_f;
        m_base[HIPATIA_METRIC_REFLECTED_IRRADIANCE * n_months + m] = rfm_f;
        m_base[HIPATIA_METRIC_GLOBAL_IRRADIANCE * n_months + m] = glm_f;
        m_base[HIPATIA_METRIC_BSR * n_months + m] = (ubm_f > 0.0f) ? (bm_f / ubm_f) : 0.0f;
        m_base[HIPATIA_METRIC_DSR * n_months + m] = (udfm_f > 0.0f) ? (dfm_f / udfm_f) : 0.0f;
        m_base[HIPATIA_METRIC_GSR * n_months + m] = (ugm_f > 0.0f) ? (ogm_f / ugm_f) : 0.0f;
        m_base[HIPATIA_METRIC_RR * n_months + m] = (urfm_f > 0.0f) ? (rfm_f / urfm_f) : 0.0f;
        m_base[HIPATIA_METRIC_SSR * n_months + m] = (ugm_f > 0.0f) ? (glm_f / ugm_f) : 0.0f;
        m_base[HIPATIA_METRIC_BEAM_SUN_HOURS * n_months + m] = static_cast<float>(bshm_cnt);
      }
    }

    const double oga = ba + dfa;
    const double uga = uba + udfa;
    double* a_dst = out->annual_metrics + c * HIPATIA_RAD_METRIC_COUNT;
    a_dst[HIPATIA_METRIC_BEAM_IRRADIANCE] = ba;
    a_dst[HIPATIA_METRIC_DIFFUSE_IRRADIANCE] = dfa;
    a_dst[HIPATIA_METRIC_REFLECTED_IRRADIANCE] = rfa;
    a_dst[HIPATIA_METRIC_GLOBAL_IRRADIANCE] = gla;
    a_dst[HIPATIA_METRIC_BSR] = (uba > 0.0) ? (ba / uba) : 0.0;
    a_dst[HIPATIA_METRIC_DSR] = (udfa > 0.0) ? (dfa / udfa) : 0.0;
    a_dst[HIPATIA_METRIC_GSR] = (uga > 0.0) ? (oga / uga) : 0.0;
    a_dst[HIPATIA_METRIC_RR] = (urfa > 0.0) ? (rfa / urfa) : 0.0;
    a_dst[HIPATIA_METRIC_SSR] = (uga > 0.0) ? (gla / uga) : 0.0;
    a_dst[HIPATIA_METRIC_BEAM_SUN_HOURS] = static_cast<double>(bsha_cnt);
  };

  if (n_threads <= 1) {
    for (size_t c = 0; c < N; ++c) {
      process_epilogue_cell(c, eb_abs.data(), eb_sky.data(), eb_sink.data(), eb_lost.data());
    }
  } else {
    int actual_threads = 1;
    std::vector<double> eb_abs_all(static_cast<size_t>(n_threads) * T, 0.0);
    std::vector<double> eb_sky_all(static_cast<size_t>(n_threads) * T, 0.0);
    std::vector<double> eb_sink_all(static_cast<size_t>(n_threads) * T, 0.0);
    std::vector<double> eb_lost_all(static_cast<size_t>(n_threads) * T, 0.0);

#pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#pragma omp single
      {
        actual_threads = omp_get_num_threads();
      }
#else
      const int tid = 0;
#endif
      const size_t t_off = static_cast<size_t>(tid) * T;
      double* loc_abs = eb_abs_all.data() + t_off;
      double* loc_sky = eb_sky_all.data() + t_off;
      double* loc_sink = eb_sink_all.data() + t_off;
      double* loc_lost = eb_lost_all.data() + t_off;

#pragma omp for schedule(static)
      for (size_t c = 0; c < N; ++c) {
        process_epilogue_cell(c, loc_abs, loc_sky, loc_sink, loc_lost);
      }

#pragma omp for schedule(static)
      for (size_t t = 0; t < T; ++t) {
        double a = 0.0;
        double k = 0.0;
        double s = 0.0;
        double l = 0.0;
        for (int t_id = 0; t_id < actual_threads; ++t_id) {
          const size_t idx = static_cast<size_t>(t_id) * T + t;
          a += eb_abs_all[idx];
          k += eb_sky_all[idx];
          s += eb_sink_all[idx];
          l += eb_lost_all[idx];
        }
        eb_abs[t] = a;
        eb_sky[t] = k;
        eb_sink[t] = s;
        eb_lost[t] = l;
      }
    }
  }

  // Finalize district energy balance scalars
  double sum_input = 0.0;
  double sum_abs = 0.0;
  double sum_sky = 0.0;
  double sum_sink = 0.0;
  double sum_lost = 0.0;
  double sum_abs_eta = 0.0;
  double worst_abs_eta = -1.0;
  double worst_eta = 0.0;
  double worst_elev = 0.0;
  size_t active_eb_hours = 0;
  size_t over_tol_count = 0;

  const float min_el_f = static_cast<float>(in->min_solar_elevation);
  for (size_t t = 0; t < T; ++t) {
    const float bh_f = static_cast<float>(in->beam_horiz[t]);
    const float dh_f = static_cast<float>(in->diffuse_horiz[t]);
    const float sel_f = static_cast<float>(in->solar_elev_deg[t]);
    const double e_sky_t = static_cast<double>(bh_f + dh_f) * in->aperture_area;

    if ((sel_f >= min_el_f) && (e_sky_t > 0.0)) {
      const double a_t = eb_abs[t];
      const double k_t = eb_sky[t];
      const double s_t = eb_sink[t];
      const double l_t = eb_lost[t];
      const double model_t = a_t + k_t + s_t + l_t;

      sum_input += e_sky_t;
      sum_abs += a_t;
      sum_sky += k_t;
      sum_sink += s_t;
      sum_lost += l_t;

      const double eta_t = (model_t - e_sky_t) / e_sky_t * 100.0;
      const double abs_eta_t = std::abs(eta_t);
      sum_abs_eta += abs_eta_t;
      ++active_eb_hours;
      if (abs_eta_t > in->hourly_tol_pct) {
        ++over_tol_count;
      }
      if (abs_eta_t > worst_abs_eta) {
        worst_abs_eta = abs_eta_t;
        worst_eta = eta_t;
        worst_elev = static_cast<double>(sel_f);
      }
    }
  }

  const double h2s = in->hour_to_seconds;
  const double annual_input = sum_input * h2s;
  const double annual_abs = sum_abs * h2s;
  const double annual_sky = sum_sky * h2s;
  const double annual_sink = sum_sink * h2s;
  const double annual_lost = sum_lost * h2s;
  const double annual_model = (sum_abs + sum_sky + sum_sink + sum_lost) * h2s;

  out->energy_input = annual_input;
  out->energy_absorbed = annual_abs;
  out->energy_to_sky = annual_sky;
  out->energy_to_sink = annual_sink;
  out->uncomputed_energy = annual_lost;
  out->energy_balance = annual_model - annual_input;

  out->eta_annual_pct = (annual_input > 0.0)
                            ? ((annual_model - annual_input) / annual_input * 100.0)
                            : 0.0;
  out->eta_hourly_mean_abs_pct = (active_eb_hours > 0)
                                     ? (sum_abs_eta / static_cast<double>(active_eb_hours))
                                     : 0.0;
  out->eta_hourly_worst_pct = worst_eta;
  out->worst_solar_elev_deg = worst_elev;
  out->n_hours_over_tol = over_tol_count;

  const auto t_epi_1 = std::chrono::steady_clock::now();
  out->epilogue_time_seconds = std::chrono::duration<double>(t_epi_1 - t_epi_0).count();
  out->proc_time_seconds = std::chrono::duration<double>(t_epi_1 - t_total_0).count();

  (void)P;
  return 0;
}

static int bcast_rad_outputs_world(HipatiaRadOutput* out,
                                   size_t N,
                                   size_t S,
                                   size_t T,
                                   size_t n_months,
                                   int world_rank,
                                   double& comm_time) {
  double scalars[17] = {};
  uint64_t hours_over = 0;
  if (world_rank == 0 && out != nullptr) {
    scalars[0] = out->energy_input;
    scalars[1] = out->energy_absorbed;
    scalars[2] = out->energy_to_sky;
    scalars[3] = out->energy_to_sink;
    scalars[4] = out->uncomputed_energy;
    scalars[5] = out->energy_balance;
    scalars[6] = out->eta_annual_pct;
    scalars[7] = out->eta_hourly_mean_abs_pct;
    scalars[8] = out->eta_hourly_worst_pct;
    scalars[9] = out->worst_solar_elev_deg;
    scalars[10] = out->proc_time_seconds;
    scalars[11] = out->beam_time_seconds;
    scalars[12] = out->diffuse_time_seconds;
    scalars[13] = out->reflected_lu_time_seconds;
    scalars[14] = out->reflected_solve_time_seconds;
    scalars[15] = out->epilogue_time_seconds;
    scalars[16] = 0.0;
    hours_over = static_cast<uint64_t>(out->n_hours_over_tol);
  }
  int rc = 0;
  rc = hipatia_mpi::mpi_bcast_bytes(out->beam_irradiance, N * T * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->diffuse_irradiance, N * T * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->reflected_irradiance, N * T * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->global_irradiance, N * T * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->unoccluded_beam_irradiance, N * T * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->unoccluded_diffuse_irradiance, N * T * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->surf_unoccluded_reflected, S * T * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0 && n_months > 0) {
    rc = hipatia_mpi::mpi_bcast_bytes(
        out->monthly_metrics, N * HIPATIA_RAD_METRIC_COUNT * n_months * sizeof(float), 0, MPI_COMM_WORLD, comm_time);
  }
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(out->annual_metrics, N * HIPATIA_RAD_METRIC_COUNT * sizeof(double), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(scalars, sizeof(scalars), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0) rc = hipatia_mpi::mpi_bcast_bytes(&hours_over, sizeof(hours_over), 0, MPI_COMM_WORLD, comm_time);
  if (rc == 0 && world_rank != 0 && out != nullptr) {
    out->energy_input = scalars[0];
    out->energy_absorbed = scalars[1];
    out->energy_to_sky = scalars[2];
    out->energy_to_sink = scalars[3];
    out->uncomputed_energy = scalars[4];
    out->energy_balance = scalars[5];
    out->eta_annual_pct = scalars[6];
    out->eta_hourly_mean_abs_pct = scalars[7];
    out->eta_hourly_worst_pct = scalars[8];
    out->worst_solar_elev_deg = scalars[9];
    out->proc_time_seconds = scalars[10];
    out->beam_time_seconds = scalars[11];
    out->diffuse_time_seconds = scalars[12];
    out->reflected_lu_time_seconds = scalars[13];
    out->reflected_solve_time_seconds = scalars[14];
    out->epilogue_time_seconds = scalars[15];
    out->n_hours_over_tol = static_cast<size_t>(hours_over);
  }
  return rc;
}

int hipatia_rad_run_mpi(const HipatiaRadInput* in,
                        HipatiaRadOutput* out,
                        int strategy,
                        int use_view_cache,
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

  hipatia_mpi::MpiViewRadCache& cache = hipatia_mpi::view_rad_cache();

  if (ctx.world_size <= 1) {
    hipatia_mpi::release_vr_comm(ctx);
    cache.clear();
    return hipatia_rad_run(in, out);
  }

  const bool world_bcast_needed =
      (gather_to_all != 0) && (strategy == HIPATIA_MPI_STRATEGY_DAG_SPLIT) && (ctx.world_size > 1);
  double comm_time = 0.0;

  if (ctx.vr_rank < 0) {
    cache.clear();
    int rc = 0;
    if (world_bcast_needed) {
      if (in == nullptr || out == nullptr) {
        return -1;
      }
      if (out->beam_irradiance == nullptr || out->diffuse_irradiance == nullptr ||
          out->reflected_irradiance == nullptr || out->global_irradiance == nullptr ||
          out->unoccluded_beam_irradiance == nullptr || out->unoccluded_diffuse_irradiance == nullptr ||
          out->surf_unoccluded_reflected == nullptr || out->annual_metrics == nullptr ||
          (in->n_months > 0 && out->monthly_metrics == nullptr)) {
        return -5;
      }
      rc = bcast_rad_outputs_world(out, in->n_cells, in->n_surfaces, in->n_timesteps, in->n_months,
                                   ctx.world_rank, comm_time);
    }
    if (out_comm_seconds != nullptr) {
      *out_comm_seconds = comm_time;
    }
    return rc;
  }

  if (ctx.vr_size == 1) {
    int rc = 0;
    if (use_view_cache != 0 && cache.valid &&
        cache.n_cells == in->n_cells && cache.n_patches == in->n_patches &&
        cache.c_start == 0 && cache.c_end == in->n_cells) {
      HipatiaRadInput tmp_in = *in;
      tmp_in.patch_data = cache.patch_data.data();
      tmp_in.a_all = cache.a_all.data();
      tmp_in.transmissivity_patches = cache.transmissivity_local.data();
      tmp_in.view_factors = cache.view_factors.data();
      rc = hipatia_rad_run(&tmp_in, out);
    } else {
      rc = hipatia_rad_run(in, out);
    }
    cache.clear();
    if (rc == 0 && world_bcast_needed) {
      rc = bcast_rad_outputs_world(out, in->n_cells, in->n_surfaces, in->n_timesteps, in->n_months,
                                   ctx.world_rank, comm_time);
    }
    hipatia_mpi::release_vr_comm(ctx);
    if (out_comm_seconds != nullptr) {
      *out_comm_seconds = comm_time;
    }
    return rc;
  }

  // Distributed execution over ctx.vr_size >= 2 ranks
  if (in == nullptr) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -1;
  }

  const size_t S = in->n_surfaces;
  const size_t N = in->n_cells;
  const size_t P = in->n_patches;
  const size_t T = in->n_timesteps;
  const size_t n_months = in->n_months;

  size_t c_start = 0;
  size_t c_end = 0;
  hipatia_mpi::partition_range(N, ctx.vr_rank, ctx.vr_size, c_start, c_end);
  const size_t N_r = c_end - c_start;

  const bool use_world_gather_then_bcast = world_bcast_needed;
  const bool is_receiver =
      (ctx.vr_rank == 0) || ((gather_to_all != 0) && !use_world_gather_then_bcast);
  const bool need_out_ptrs = is_receiver || use_world_gather_then_bcast;

  if (need_out_ptrs && out == nullptr) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -1;
  }
  if (S == 0 || N == 0 || P == 0 || T == 0) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -2;
  }
  if ((in->beam_mode != HIPATIA_BEAM_EUCLIDEAN &&
       in->beam_mode != HIPATIA_BEAM_ANGULAR &&
       in->beam_mode != HIPATIA_BEAM_AVERAGE) ||
      (in->sky_model != HIPATIA_SKY_ISOTROPIC &&
       in->sky_model != HIPATIA_SKY_ANISOTROPIC_PEREZ)) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -3;
  }

  const bool using_cache =
      (use_view_cache != 0) && cache.valid &&
      cache.n_cells == N && cache.n_patches == P &&
      cache.c_start == c_start && cache.c_end == c_end &&
      cache.transmissivity_local.size() == N_r * P &&
      cache.view_factors.size() == N * (N + 2);

  const double* patch_data_ptr = using_cache ? cache.patch_data.data() : in->patch_data;
  const double* a_all_ptr = using_cache ? cache.a_all.data() : in->a_all;
  const float* tau_local_ptr = using_cache
                                   ? cache.transmissivity_local.data()
                                   : ((in->transmissivity_patches != nullptr)
                                          ? (in->transmissivity_patches + c_start * P)
                                          : nullptr);
  const float* vf_full_ptr = using_cache ? cache.view_factors.data() : in->view_factors;

  if (in->surf_zenith == nullptr || in->cell_surface == nullptr || in->cell_normals == nullptr ||
      in->cell_areas == nullptr || in->cell_rho == nullptr || in->cell_tau == nullptr ||
      patch_data_ptr == nullptr || a_all_ptr == nullptr ||
      (N_r > 0 && tau_local_ptr == nullptr) || vf_full_ptr == nullptr ||
      in->solar_az_deg == nullptr || in->solar_elev_deg == nullptr ||
      in->beam_horiz == nullptr || in->diffuse_horiz == nullptr ||
      (n_months > 0 && in->month_hour_offsets == nullptr)) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -4;
  }
  if (need_out_ptrs &&
      (out->beam_irradiance == nullptr || out->diffuse_irradiance == nullptr ||
       out->reflected_irradiance == nullptr || out->global_irradiance == nullptr ||
       out->unoccluded_beam_irradiance == nullptr || out->unoccluded_diffuse_irradiance == nullptr ||
       out->surf_unoccluded_reflected == nullptr || out->annual_metrics == nullptr ||
       (n_months > 0 && out->monthly_metrics == nullptr))) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -5;
  }
  if (n_months > 0) {
    if (in->month_hour_offsets[0] != 0 || in->month_hour_offsets[n_months] != T) {
      cache.clear();
      hipatia_mpi::release_vr_comm(ctx);
      return -6;
    }
    for (size_t m = 0; m < n_months; ++m) {
      if (in->month_hour_offsets[m + 1] < in->month_hour_offsets[m]) {
        cache.clear();
        hipatia_mpi::release_vr_comm(ctx);
        return -6;
      }
    }
  }
  if (in->terrain_first_cell_idx < -1 ||
      in->terrain_first_cell_idx >= static_cast<int32_t>(N)) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -7;
  }
  for (size_t c = 0; c < N; ++c) {
    const int32_t s = in->cell_surface[c];
    if (s < 0 || static_cast<size_t>(s) >= S) {
      cache.clear();
      hipatia_mpi::release_vr_comm(ctx);
      return -7;
    }
  }
  const size_t max_lapack = static_cast<size_t>(std::numeric_limits<lapack_int>::max());
  const size_t max_int = static_cast<size_t>(std::numeric_limits<int>::max());
  if (N > max_lapack || T > max_lapack || P > max_int || N > max_int) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -8;
  }
  if (!std::isfinite(in->min_solar_elevation) || !std::isfinite(in->aperture_area) ||
      !std::isfinite(in->hour_to_seconds) || !std::isfinite(in->hourly_tol_pct) ||
      !std::isfinite(in->terrain_reflectivity) ||
      in->hour_to_seconds <= 0.0 || in->aperture_area < 0.0) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -9;
  }

  const int n_threads = hipatia_mpi::resolve_safe_omp_threads(in->num_threads);
  if (openblas_set_num_threads != nullptr) {
    openblas_set_num_threads(1);
  }

  const auto t_total_0 = std::chrono::steady_clock::now();

  std::vector<size_t> rank_cell_counts(static_cast<size_t>(ctx.vr_size), 0);
  std::vector<size_t> rank_c_starts(static_cast<size_t>(ctx.vr_size), 0);
  std::vector<size_t> rank_c_ends(static_cast<size_t>(ctx.vr_size), 0);
  for (int r = 0; r < ctx.vr_size; ++r) {
    hipatia_mpi::partition_range(N, r, ctx.vr_size,
                                 rank_c_starts[static_cast<size_t>(r)],
                                 rank_c_ends[static_cast<size_t>(r)]);
    rank_cell_counts[static_cast<size_t>(r)] =
        rank_c_ends[static_cast<size_t>(r)] - rank_c_starts[static_cast<size_t>(r)];
  }

  std::vector<double> local_ezs_e(N_r);
  std::vector<double> local_ezs_z(N_r);
  std::vector<double> local_ezs_s(N_r);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t cl = 0; cl < N_r; ++cl) {
    const size_t c = c_start + cl;
    local_ezs_e[cl] = static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 0]));
    local_ezs_z[cl] = static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 2]));
    local_ezs_s[cl] = -static_cast<double>(static_cast<float>(in->cell_normals[c * 3 + 1]));
  }

  std::vector<float> beam_local(N_r * T);
  std::vector<float> diff_local(N_r * T);
  std::vector<float> refl_local(N_r * T);
  std::vector<float> glob_local(N_r * T);
  std::vector<float> ubeam_local(N_r * T);
  std::vector<float> udiff_local(N_r * T);
  std::vector<float> surf_urefl_local(S * T);
  std::vector<double> annual_local(N_r * HIPATIA_RAD_METRIC_COUNT);
  std::vector<float> monthly_local(N_r * HIPATIA_RAD_METRIC_COUNT * n_months);

  HipatiaRadInput loc_in = *in;
  loc_in.n_cells = N_r;
  loc_in.patch_data = patch_data_ptr;
  loc_in.a_all = a_all_ptr;
  loc_in.transmissivity_patches = tau_local_ptr;
  loc_in.cell_normals = in->cell_normals + c_start * 3;
  loc_in.cell_surface = in->cell_surface + c_start;
  loc_in.cell_areas = in->cell_areas + c_start;
  loc_in.cell_rho = in->cell_rho + c_start;
  loc_in.cell_tau = in->cell_tau + c_start;

  HipatiaRadOutput loc_out = {};
  loc_out.beam_irradiance = beam_local.data();
  loc_out.diffuse_irradiance = diff_local.data();
  loc_out.reflected_irradiance = refl_local.data();
  loc_out.global_irradiance = glob_local.data();
  loc_out.unoccluded_beam_irradiance = ubeam_local.data();
  loc_out.unoccluded_diffuse_irradiance = udiff_local.data();
  loc_out.surf_unoccluded_reflected = surf_urefl_local.data();
  loc_out.monthly_metrics = (n_months > 0) ? monthly_local.data() : nullptr;
  loc_out.annual_metrics = annual_local.data();

  // Stage 1: beam_irradiance on local cells
  const auto t_beam_0 = std::chrono::steady_clock::now();
  if (N_r > 0) {
    compute_beam_irradiance(&loc_in, &loc_out, local_ezs_e, local_ezs_z, local_ezs_s, n_threads);
  }
  const auto t_beam_1 = std::chrono::steady_clock::now();
  const double beam_s = std::chrono::duration<double>(t_beam_1 - t_beam_0).count();

  // Stage 2: diffuse_irradiance on local cells (global patch_need_occ reduction in Perez)
  const auto t_diff_0 = std::chrono::steady_clock::now();
  const double diff_comm_before = comm_time;
  if (in->sky_model == HIPATIA_SKY_ISOTROPIC) {
    if (N_r > 0) {
      compute_diffuse_isotropic(&loc_in, &loc_out, n_threads);
    }
  } else {
    const float min_el_f = static_cast<float>(in->min_solar_elevation);
    std::vector<size_t> act_t;
    act_t.reserve(T);
    for (size_t t = 0; t < T; ++t) {
      if ((static_cast<float>(in->solar_elev_deg[t]) >= min_el_f) &&
          (static_cast<float>(in->diffuse_horiz[t]) > 0.0f)) {
        act_t.push_back(t);
      }
    }
    const size_t K = act_t.size();
    if (K == 0) {
      std::fill(diff_local.begin(), diff_local.end(), 0.0f);
      std::fill(udiff_local.begin(), udiff_local.end(), 0.0f);
    } else {
      std::vector<uint8_t> patch_is_sky(P, 0);
      std::vector<uint8_t> patch_need_occ(P, 0);
      size_t n_sky = 0;
      for (size_t p = 0; p < P; ++p) {
        if (patch_data_ptr[p * 4 + 2] > 0.0) {
          patch_is_sky[p] = 1;
          patch_need_occ[p] = 1;
          ++n_sky;
        }
      }
      if (n_threads <= 1) {
        for (size_t cl = 0; cl < N_r; ++cl) {
          const float* tau_row = tau_local_ptr + cl * P;
          for (size_t p = 0; p < P; ++p) {
            if (patch_need_occ[p] == 0 && tau_row[p] != 0.0f) {
              patch_need_occ[p] = 1;
            }
          }
        }
      } else {
        std::vector<uint8_t> thread_need(static_cast<size_t>(n_threads) * P, 0);
#pragma omp parallel num_threads(n_threads)
        {
#ifdef _OPENMP
          const int tid = omp_get_thread_num();
#else
          const int tid = 0;
#endif
          uint8_t* loc = thread_need.data() + static_cast<size_t>(tid) * P;
#pragma omp for schedule(static)
          for (size_t cl = 0; cl < N_r; ++cl) {
            const float* tau_row = tau_local_ptr + cl * P;
            for (size_t p = 0; p < P; ++p) {
              if (loc[p] == 0 && tau_row[p] != 0.0f) loc[p] = 1;
            }
          }
        }
        for (int tid = 0; tid < n_threads; ++tid) {
          const uint8_t* loc = thread_need.data() + static_cast<size_t>(tid) * P;
          for (size_t p = 0; p < P; ++p) {
            if (loc[p] != 0) patch_need_occ[p] = 1;
          }
        }
      }

      const auto t_ar0 = std::chrono::steady_clock::now();
      const int rc_p = MPI_Allreduce(MPI_IN_PLACE, patch_need_occ.data(), static_cast<int>(P),
                                     MPI_UINT8_T, MPI_MAX, ctx.comm);
      comm_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ar0).count();
      if (rc_p != MPI_SUCCESS) {
        cache.clear();
        hipatia_mpi::release_vr_comm(ctx);
        return -26;
      }

      std::vector<size_t> act_p;
      act_p.reserve(P);
      for (size_t p = 0; p < P; ++p) {
        if (patch_is_sky[p] != 0) act_p.push_back(p);
      }
      for (size_t p = 0; p < P; ++p) {
        if (patch_is_sky[p] == 0 && patch_need_occ[p] != 0) act_p.push_back(p);
      }
      const size_t P_act = act_p.size();
      const size_t P_sky = n_sky;
      if (P_act == 0 || P_sky == 0) {
        std::fill(diff_local.begin(), diff_local.end(), 0.0f);
        std::fill(udiff_local.begin(), udiff_local.end(), 0.0f);
      } else {
        double af_sum = 0.0;
        for (size_t p = 0; p < P; ++p) af_sum += patch_data_ptr[p * 4 + 3];
        const double fallback_omega = 4.0 * kPi / static_cast<double>(P);

        std::vector<double> p_dir_e(P_act);
        std::vector<double> p_dir_z(P_act);
        std::vector<double> p_dir_s(P_act);
        std::vector<double> omega_act(P_act);
        std::vector<double> cos_zeta_act(P_act);
        std::vector<double> cos_zeta_safe(P_act);
        for (size_t pi = 0; pi < P_act; ++pi) {
          const size_t p = act_p[pi];
          const double p_az = patch_data_ptr[p * 4 + 1];
          const double p_el = patch_data_ptr[p * 4 + 2];
          const double cos_el = std::cos(p_el);
          p_dir_e[pi] = cos_el * std::sin(p_az);
          p_dir_z[pi] = std::sin(p_el);
          p_dir_s[pi] = -cos_el * std::cos(p_az);
          const double cz = std::cos(0.5 * kPi - p_el);
          cos_zeta_act[pi] = cz;
          cos_zeta_safe[pi] = (cz > 0.017) ? cz : 0.017;
          omega_act[pi] = (af_sum > 0.0) ? (4.0 * kPi * (patch_data_ptr[p * 4 + 3] / af_sum)) : fallback_omega;
        }

        const bool use_spencer = (n_months > 0 && in->hours_per_day > 0);
        const double days_in_year = use_spencer ? static_cast<double>(T / in->hours_per_day) : 1.0;
        std::vector<double> a_c(K), b_c(K), c_c(K), d_c(K), e_c(K);
        std::vector<double> s_dir_e(K), s_dir_z(K), s_dir_s(K), dh_act(K);

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
        for (size_t k = 0; k < K; ++k) {
          const size_t t = act_t[k];
          const float dh_f = static_cast<float>(in->diffuse_horiz[t]);
          const float bh_f = static_cast<float>(in->beam_horiz[t]);
          const float saz_f = static_cast<float>(in->solar_az_deg[t]);
          const float sel_f = static_cast<float>(in->solar_elev_deg[t]);
          dh_act[k] = static_cast<double>(dh_f);

          double eps0 = 1.0;
          if (use_spencer) {
            const size_t day_idx = t / in->hours_per_day;
            const double gamma_doy = 2.0 * kPi * static_cast<double>(day_idx) / days_in_year;
            eps0 = 1.000110 +
                   0.034221 * std::cos(gamma_doy) +
                   0.001280 * std::sin(gamma_doy) +
                   0.000719 * std::cos(2.0 * gamma_doy) +
                   0.000077 * std::sin(2.0 * gamma_doy);
          }
          const float sel_rad_f = sel_f * kDegToRadF;
          const float sz_deg_f = 90.0f - sel_f;
          const float sz_rad_f = sz_deg_f * kDegToRadF;
          const float saz_rad_f = saz_f * kDegToRadF;
          const float sin_el_f = std::sin(sel_rad_f);
          const float dni_f = (sin_el_f != 0.0f) ? (bh_f / sin_el_f) : 0.0f;
          const double cos_z_ky = static_cast<double>(std::cos(sz_rad_f));
          const double sz_deg_d = static_cast<double>(sz_deg_f);
          const double am = (sz_deg_f < 90.0f)
                                ? (1.0 / (cos_z_ky + 0.50572 * std::pow(96.07995 - sz_deg_d, -1.6364)))
                                : 0.0;
          const double ktz3 = 1.041 * static_cast<double>(sz_rad_f * sz_rad_f * sz_rad_f);
          const double dh_d = static_cast<double>(dh_f);
          const double dhi_safe = (dh_f > 1e-3f) ? dh_d : 1.0;
          const double eps = (dh_f > 1e-3f)
                                 ? (((dh_d + static_cast<double>(dni_f)) / dhi_safe + ktz3) / (1.0 + ktz3))
                                 : 1.0;
          const double delta = (dh_d * am) / (kSolarConstant * eps0);
          int bin = 0;
          while (bin < 7 && eps >= kPerezEpsBins[bin + 1]) ++bin;
          const double* cf = kPerezCoeffs[bin];
          const double Z = static_cast<double>(sz_rad_f);
          const double deff = (eps > 1.065 && eps < 2.8) ? std::max(0.2, delta) : delta;
          a_c[k] = cf[0] + cf[1] * Z + deff * (cf[2] + cf[3] * Z);
          b_c[k] = cf[4] + cf[5] * Z + deff * (cf[6] + cf[7] * Z);
          e_c[k] = cf[16] + cf[17] * Z + deff * (cf[18] + cf[19] * Z);
          if (bin == 0) {
            const double c_base = deff * (cf[8] + cf[9] * Z);
            c_c[k] = std::exp(std::pow(c_base, cf[10])) - cf[11];
            d_c[k] = -std::exp(deff * (cf[12] + cf[13] * Z)) + cf[14] + cf[15] * deff;
          } else {
            c_c[k] = cf[8] + cf[9] * Z + deff * (cf[10] + cf[11] * Z);
            d_c[k] = cf[12] + cf[13] * Z + deff * (cf[14] + cf[15] * Z);
          }
          const float c_el_f = std::cos(sel_rad_f);
          const float c_az_f = std::cos(saz_rad_f);
          const float s_az_f = std::sin(saz_rad_f);
          s_dir_e[k] = static_cast<double>(c_el_f * s_az_f);
          s_dir_z[k] = static_cast<double>(sin_el_f);
          s_dir_s[k] = static_cast<double>(-c_el_f * c_az_f);
        }

        std::vector<double> l_scaled(P_act * K);
        std::vector<double> norm_sum(K, 0.0);
        if (n_threads <= 1) {
          for (size_t pi = 0; pi < P_act; ++pi) {
            const double pe = p_dir_e[pi];
            const double pz = p_dir_z[pi];
            const double ps = p_dir_s[pi];
            const double inv_cz = 1.0 / cos_zeta_safe[pi];
            const double sky_w = (pi < P_sky) ? (cos_zeta_act[pi] * omega_act[pi]) : 0.0;
            double* l_row = l_scaled.data() + pi * K;
            for (size_t k = 0; k < K; ++k) {
              double cos_g = pe * s_dir_e[k] + pz * s_dir_z[k] + ps * s_dir_s[k];
              cos_g = std::clamp(cos_g, -1.0, 1.0);
              const double gam = std::acos(cos_g);
              const double exp_arg = std::clamp(b_c[k] * inv_cz, -50.0, 50.0);
              const double phi = std::max(0.0, 1.0 + a_c[k] * std::exp(exp_arg));
              const double psi = std::max(0.0, 1.0 + c_c[k] * std::exp(d_c[k] * gam) + e_c[k] * (cos_g * cos_g));
              const double rad = phi * psi;
              l_row[k] = rad;
              if (pi < P_sky) norm_sum[k] += rad * sky_w;
            }
          }
          for (size_t k = 0; k < K; ++k) norm_sum[k] = (norm_sum[k] > 1e-6) ? (dh_act[k] / norm_sum[k]) : 0.0;
          for (size_t pi = 0; pi < P_act; ++pi) {
            double* l_row = l_scaled.data() + pi * K;
            for (size_t k = 0; k < K; ++k) l_row[k] *= norm_sum[k];
          }
        } else {
          int actual_threads = 1;
          std::vector<double> thread_norm(static_cast<size_t>(n_threads) * K, 0.0);
#pragma omp parallel num_threads(n_threads)
          {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#pragma omp single
            { actual_threads = omp_get_num_threads(); }
#else
            const int tid = 0;
#endif
            double* loc_norm = thread_norm.data() + static_cast<size_t>(tid) * K;
#pragma omp for schedule(static)
            for (size_t pi = 0; pi < P_act; ++pi) {
              const double pe = p_dir_e[pi];
              const double pz = p_dir_z[pi];
              const double ps = p_dir_s[pi];
              const double inv_cz = 1.0 / cos_zeta_safe[pi];
              const double sky_w = (pi < P_sky) ? (cos_zeta_act[pi] * omega_act[pi]) : 0.0;
              double* l_row = l_scaled.data() + pi * K;
              for (size_t k = 0; k < K; ++k) {
                double cos_g = pe * s_dir_e[k] + pz * s_dir_z[k] + ps * s_dir_s[k];
                cos_g = std::clamp(cos_g, -1.0, 1.0);
                const double gam = std::acos(cos_g);
                const double exp_arg = std::clamp(b_c[k] * inv_cz, -50.0, 50.0);
                const double phi = std::max(0.0, 1.0 + a_c[k] * std::exp(exp_arg));
                const double psi = std::max(0.0, 1.0 + c_c[k] * std::exp(d_c[k] * gam) + e_c[k] * (cos_g * cos_g));
                const double rad = phi * psi;
                l_row[k] = rad;
                if (pi < P_sky) loc_norm[k] += rad * sky_w;
              }
            }
#pragma omp for schedule(static)
            for (size_t k = 0; k < K; ++k) {
              double sum_k = 0.0;
              for (int t_id = 0; t_id < actual_threads; ++t_id) {
                sum_k += thread_norm[static_cast<size_t>(t_id) * K + k];
              }
              norm_sum[k] = (sum_k > 1e-6) ? (dh_act[k] / sum_k) : 0.0;
            }
#pragma omp for schedule(static)
            for (size_t pi = 0; pi < P_act; ++pi) {
              double* l_row = l_scaled.data() + pi * K;
              for (size_t k = 0; k < K; ++k) l_row[k] *= norm_sum[k];
            }
          }
        }

        if (N_r > 0) {
          const size_t cell_block = (n_threads > 1) ? std::min<size_t>(64, N_r) : std::min<size_t>(256, N_r);
          const size_t n_blocks = (N_r + cell_block - 1) / cell_block;
#pragma omp parallel num_threads(n_threads) if(n_threads > 1)
          {
            std::vector<double> w_occ_blk(cell_block * P_act);
            std::vector<double> w_unocc_blk(cell_block * P_sky);
            std::vector<double> e_occ_blk(cell_block * K);
            std::vector<double> e_unocc_blk(cell_block * K);
#pragma omp for schedule(dynamic, 1)
            for (size_t blk = 0; blk < n_blocks; ++blk) {
              const size_t c_s = blk * cell_block;
              const size_t n_blk = std::min(cell_block, N_r - c_s);
              for (size_t bc = 0; bc < n_blk; ++bc) {
                const size_t cl = c_s + bc;
                const double ce = local_ezs_e[cl];
                const double cz = local_ezs_z[cl];
                const double cs = local_ezs_s[cl];
                const float* tau_row = tau_local_ptr + cl * P;
                double* wo_row = w_occ_blk.data() + bc * P_act;
                double* wu_row = w_unocc_blk.data() + bc * P_sky;
                for (size_t pi = 0; pi < P_sky; ++pi) {
                  const double d = ce * p_dir_e[pi] + cz * p_dir_z[pi] + cs * p_dir_s[pi];
                  const double base_w = (d > 0.0) ? (d * omega_act[pi]) : 0.0;
                  wu_row[pi] = base_w;
                  wo_row[pi] = base_w * static_cast<double>(tau_row[act_p[pi]]);
                }
                for (size_t pi = P_sky; pi < P_act; ++pi) {
                  const double d = ce * p_dir_e[pi] + cz * p_dir_z[pi] + cs * p_dir_s[pi];
                  const double base_w = (d > 0.0) ? (d * omega_act[pi]) : 0.0;
                  wo_row[pi] = base_w * static_cast<double>(tau_row[act_p[pi]]);
                }
              }
              cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                          static_cast<int>(n_blk), static_cast<int>(K), static_cast<int>(P_act),
                          1.0, w_occ_blk.data(), static_cast<int>(P_act),
                          l_scaled.data(), static_cast<int>(K),
                          0.0, e_occ_blk.data(), static_cast<int>(K));
              cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                          static_cast<int>(n_blk), static_cast<int>(K), static_cast<int>(P_sky),
                          1.0, w_unocc_blk.data(), static_cast<int>(P_sky),
                          l_scaled.data(), static_cast<int>(K),
                          0.0, e_unocc_blk.data(), static_cast<int>(K));
              for (size_t bc = 0; bc < n_blk; ++bc) {
                const size_t cl = c_s + bc;
                const double* eo_row = e_occ_blk.data() + bc * K;
                const double* eu_row = e_unocc_blk.data() + bc * K;
                float* diff_row = diff_local.data() + cl * T;
                float* unocc_row = udiff_local.data() + cl * T;
                std::fill_n(diff_row, T, 0.0f);
                std::fill_n(unocc_row, T, 0.0f);
                for (size_t k = 0; k < K; ++k) {
                  const size_t t = act_t[k];
                  diff_row[t] = static_cast<float>(std::max(0.0, eo_row[k]));
                  unocc_row[t] = static_cast<float>(std::max(0.0, eu_row[k]));
                }
              }
            }
          }
        }
      }
    }
  }
  const auto t_diff_1 = std::chrono::steady_clock::now();
  const double diffuse_s = std::max(0.0, std::chrono::duration<double>(t_diff_1 - t_diff_0).count() - (comm_time - diff_comm_before));

  // Free cached transmissivity immediately to lower peak RAM before LU allocation
  if (using_cache) {
    cache.release_transmissivity();
  }
  {
    std::vector<double>().swap(local_ezs_e);
    std::vector<double>().swap(local_ezs_z);
    std::vector<double>().swap(local_ezs_s);
  }

  // Stage 3: reflected_irradiance distributed across active RHS columns
  const size_t vf_stride = N + 2;
  const lapack_int n_lap = static_cast<lapack_int>(N);

  const auto t_lu_0 = std::chrono::steady_clock::now();
  std::vector<double> A_col(N * N);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
  for (size_t col = 0; col < N; ++col) {
    double* a_col_ptr = A_col.data() + col * N;
    for (size_t row = 0; row < N; ++row) {
      const double vf_val = static_cast<double>(vf_full_ptr[row * vf_stride + col]);
      a_col_ptr[row] = ((row == col) ? 1.0 : 0.0) - in->cell_rho[row] * vf_val;
    }
  }
  std::vector<lapack_int> ipiv(N);
  if (openblas_set_num_threads != nullptr && n_threads > 1 && N >= 1024) {
    openblas_set_num_threads(n_threads);
  }
  const lapack_int lu_info = LAPACKE_dgetrf(LAPACK_COL_MAJOR, n_lap, n_lap, A_col.data(), n_lap, ipiv.data());
  if (openblas_set_num_threads != nullptr) {
    openblas_set_num_threads(1);
  }
  const auto t_lu_1 = std::chrono::steady_clock::now();
  const double lu_s = std::chrono::duration<double>(t_lu_1 - t_lu_0).count();
  if (lu_info != 0) {
    cache.clear();
    hipatia_mpi::release_vr_comm(ctx);
    return -10;
  }

  const auto t_solve_0 = std::chrono::steady_clock::now();
  const double solve_comm_before = comm_time;

  std::vector<uint8_t> rad_active_mask(T, 0);
  if (n_threads <= 1) {
    for (size_t cl = 0; cl < N_r; ++cl) {
      if (in->cell_rho[c_start + cl] == 0.0) continue;
      const float* beam_row = beam_local.data() + cl * T;
      const float* diff_row = diff_local.data() + cl * T;
      for (size_t t = 0; t < T; ++t) {
        if (beam_row[t] != 0.0f || diff_row[t] != 0.0f) rad_active_mask[t] = 1;
      }
    }
  } else {
    std::vector<uint8_t> thread_mask(static_cast<size_t>(n_threads) * T, 0);
#pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      uint8_t* loc = thread_mask.data() + static_cast<size_t>(tid) * T;
#pragma omp for schedule(static)
      for (size_t cl = 0; cl < N_r; ++cl) {
        if (in->cell_rho[c_start + cl] == 0.0) continue;
        const float* beam_row = beam_local.data() + cl * T;
        const float* diff_row = diff_local.data() + cl * T;
        for (size_t t = 0; t < T; ++t) {
          if (beam_row[t] != 0.0f || diff_row[t] != 0.0f) loc[t] = 1;
        }
      }
    }
    for (int tid = 0; tid < n_threads; ++tid) {
      const uint8_t* loc = thread_mask.data() + static_cast<size_t>(tid) * T;
      for (size_t t = 0; t < T; ++t) {
        if (loc[t] != 0) rad_active_mask[t] = 1;
      }
    }
  }

  {
    const auto t_ar0 = std::chrono::steady_clock::now();
    const int rc_r = MPI_Allreduce(MPI_IN_PLACE, rad_active_mask.data(), static_cast<int>(T),
                                   MPI_UINT8_T, MPI_MAX, ctx.comm);
    comm_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ar0).count();
    if (rc_r != MPI_SUCCESS) {
      cache.clear();
      hipatia_mpi::release_vr_comm(ctx);
      return -27;
    }
  }

  std::vector<size_t> rad_act_t;
  rad_act_t.reserve(T);
  for (size_t t = 0; t < T; ++t) {
    if (rad_active_mask[t] != 0) rad_act_t.push_back(t);
  }
  const size_t K_rad = rad_act_t.size();

  std::vector<float> refl_recv_f32;
  std::vector<size_t> k_starts(static_cast<size_t>(ctx.vr_size), 0);
  std::vector<size_t> k_counts(static_cast<size_t>(ctx.vr_size), 0);
  for (int r = 0; r < ctx.vr_size; ++r) {
    size_t kb = 0;
    size_t ke = 0;
    hipatia_mpi::partition_range(K_rad, r, ctx.vr_size, kb, ke);
    k_starts[static_cast<size_t>(r)] = kb;
    k_counts[static_cast<size_t>(r)] = ke - kb;
  }
  const size_t k_start = k_starts[static_cast<size_t>(ctx.vr_rank)];
  const size_t K_r = k_counts[static_cast<size_t>(ctx.vr_rank)];

  // Save local Sink/Sky view factors before freeing cached view_factors in either branch
  std::vector<double> f_sink_local(N_r, 0.0);
  std::vector<double> f_sky_local(N_r, 0.0);
  for (size_t cl = 0; cl < N_r; ++cl) {
    const size_t c = c_start + cl;
    f_sink_local[cl] = static_cast<double>(vf_full_ptr[c * vf_stride + N]);
    f_sky_local[cl] = static_cast<double>(vf_full_ptr[c * vf_stride + N + 1]);
  }

  if (K_rad > 0) {
    // Pack local RHS B_local (N_r x K_rad) grouped by destination rank column block [kb, ke)
    std::vector<double> rhs_send_buf(N_r * K_rad);
    std::vector<size_t> rhs_send_counts(static_cast<size_t>(ctx.vr_size), 0);
    std::vector<size_t> rhs_send_off(static_cast<size_t>(ctx.vr_size), 0);
    std::vector<size_t> rhs_recv_counts(static_cast<size_t>(ctx.vr_size), 0);
    std::vector<size_t> rhs_recv_off(static_cast<size_t>(ctx.vr_size), 0);

    size_t s_acc = 0;
    size_t r_acc = 0;
    for (int d = 0; d < ctx.vr_size; ++d) {
      const size_t di = static_cast<size_t>(d);
      rhs_send_off[di] = s_acc;
      rhs_send_counts[di] = N_r * k_counts[di];
      s_acc += rhs_send_counts[di];
      rhs_recv_off[di] = r_acc;
      rhs_recv_counts[di] = rank_cell_counts[di] * K_r;
      r_acc += rhs_recv_counts[di];
    }

#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t k = 0; k < K_rad; ++k) {
      const size_t t = rad_act_t[k];
      double* col_dst = rhs_send_buf.data() + k * N_r;
      for (size_t cl = 0; cl < N_r; ++cl) {
        const double b_plus_d = static_cast<double>(beam_local[cl * T + t]) +
                                static_cast<double>(diff_local[cl * T + t]);
        col_dst[cl] = in->cell_rho[c_start + cl] * b_plus_d;
      }
    }

    std::vector<double> rhs_recv_buf(N * K_r);
    const int rc_a1 = hipatia_mpi::mpi_alltoallv_f64(
        rhs_send_buf.data(), rhs_send_counts,
        rhs_recv_buf.data(), rhs_recv_counts, ctx.comm, comm_time);
    std::vector<double>().swap(rhs_send_buf);
    if (rc_a1 != 0) {
      cache.clear();
      hipatia_mpi::release_vr_comm(ctx);
      return rc_a1;
    }

    // Reassemble rhs_J_local (N x K_r, column-major) from per-source-rank blocks
    std::vector<double> rhs_J_local(N * K_r);
    if (K_r > 0) {
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
      for (size_t kl = 0; kl < K_r; ++kl) {
        double* dst_col = rhs_J_local.data() + kl * N;
        for (int src = 0; src < ctx.vr_size; ++src) {
          const size_t si = static_cast<size_t>(src);
          const size_t src_nr = rank_cell_counts[si];
          if (src_nr == 0) continue;
          const double* src_ptr = rhs_recv_buf.data() + rhs_recv_off[si] + kl * src_nr;
          std::memcpy(dst_col + rank_c_starts[si], src_ptr, src_nr * sizeof(double));
        }
      }
    }
    std::vector<double>().swap(rhs_recv_buf);

    if (K_r > 0) {
      if (n_threads <= 1 || K_r <= 1) {
        const lapack_int solve_info = LAPACKE_dgetrs(
            LAPACK_COL_MAJOR, 'N', n_lap, static_cast<lapack_int>(K_r),
            A_col.data(), n_lap, ipiv.data(), rhs_J_local.data(), n_lap);
        if (solve_info != 0) {
          cache.clear();
          hipatia_mpi::release_vr_comm(ctx);
          return -11;
        }
      } else {
        int solve_err = 0;
#pragma omp parallel num_threads(n_threads) reduction(|:solve_err)
        {
#ifdef _OPENMP
          const int tid = omp_get_thread_num();
          const int nthr = omp_get_num_threads();
#else
          const int tid = 0;
          const int nthr = 1;
#endif
          const size_t kb = (K_r * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
          const size_t ke = (K_r * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
          if (ke > kb) {
            const lapack_int info = LAPACKE_dgetrs(
                LAPACK_COL_MAJOR, 'N', n_lap, static_cast<lapack_int>(ke - kb),
                A_col.data(), n_lap, ipiv.data(), rhs_J_local.data() + kb * N, n_lap);
            if (info != 0) solve_err = 1;
          }
        }
        if (solve_err != 0) {
          cache.clear();
          hipatia_mpi::release_vr_comm(ctx);
          return -11;
        }
      }
    }

    {
      std::vector<double>().swap(A_col);
      std::vector<lapack_int>().swap(ipiv);
    }

    std::vector<double> vf_f64(N * N);
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t row = 0; row < N; ++row) {
      const float* vf_src = vf_full_ptr + row * vf_stride;
      double* vf_dst = vf_f64.data() + row * N;
      for (size_t col = 0; col < N; ++col) {
        vf_dst[col] = static_cast<double>(vf_src[col]);
      }
    }
    if (using_cache) {
      cache.release_view_factors();
      vf_full_ptr = nullptr;
    }

    std::vector<float> refl_send_f32(N * K_r);
    if (K_r > 0) {
      std::vector<double> refl_local_k(N * K_r);
      if (n_threads <= 1 || N < 64) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(N), static_cast<int>(K_r), static_cast<int>(N),
                    1.0, vf_f64.data(), static_cast<int>(N),
                    rhs_J_local.data(), static_cast<int>(N),
                    0.0, refl_local_k.data(), static_cast<int>(K_r));
      } else {
#pragma omp parallel num_threads(n_threads)
        {
#ifdef _OPENMP
          const int tid = omp_get_thread_num();
          const int nthr = omp_get_num_threads();
#else
          const int tid = 0;
          const int nthr = 1;
#endif
          const size_t r_begin = (N * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
          const size_t r_end = (N * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
          if (r_end > r_begin) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(r_end - r_begin), static_cast<int>(K_r), static_cast<int>(N),
                        1.0, vf_f64.data() + r_begin * N, static_cast<int>(N),
                        rhs_J_local.data(), static_cast<int>(N),
                        0.0, refl_local_k.data() + r_begin * K_r, static_cast<int>(K_r));
          }
        }
      }
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
      for (size_t i = 0; i < N * K_r; ++i) {
        refl_send_f32[i] = static_cast<float>(refl_local_k[i]);
      }
    }
    std::vector<double>().swap(vf_f64);
    std::vector<double>().swap(rhs_J_local);

    // refl_send_f32 is (N x K_r) row-major: each destination rank's row block [cb, ce) is already contiguous
    std::vector<size_t> refl_send_counts(static_cast<size_t>(ctx.vr_size), 0);
    std::vector<size_t> refl_recv_counts(static_cast<size_t>(ctx.vr_size), 0);
    for (int d = 0; d < ctx.vr_size; ++d) {
      const size_t di = static_cast<size_t>(d);
      refl_send_counts[di] = rank_cell_counts[di] * K_r;
      refl_recv_counts[di] = N_r * k_counts[di];
    }

    refl_recv_f32.resize(N_r * K_rad);
    const int rc_a2 = hipatia_mpi::mpi_alltoallv_f32(
        refl_send_f32.data(), refl_send_counts,
        refl_recv_f32.data(), refl_recv_counts, ctx.comm, comm_time);
    std::vector<float>().swap(refl_send_f32);
    if (rc_a2 != 0) {
      cache.clear();
      hipatia_mpi::release_vr_comm(ctx);
      return rc_a2;
    }
    (void)k_start;
  } else {
    std::vector<double>().swap(A_col);
    std::vector<lapack_int>().swap(ipiv);
    if (using_cache) {
      cache.release_view_factors();
      vf_full_ptr = nullptr;
    }
  }

  // Unoccluded reflected irradiance shared per parent surface (S x T)
  if (in->terrain_first_cell_idx >= 0) {
    const size_t tfc = static_cast<size_t>(in->terrain_first_cell_idx);
    int owner_tfc = 0;
    for (int r = 0; r < ctx.vr_size; ++r) {
      const size_t ri = static_cast<size_t>(r);
      if (tfc >= rank_c_starts[ri] && tfc < rank_c_ends[ri]) {
        owner_tfc = r;
        break;
      }
    }
    std::vector<double> terrain_ghi(T, 0.0);
    if (ctx.vr_rank == owner_tfc) {
      const size_t local_tfc = tfc - c_start;
      const float* ub_tfc = ubeam_local.data() + local_tfc * T;
      const float* ud_tfc = udiff_local.data() + local_tfc * T;
      for (size_t t = 0; t < T; ++t) {
        terrain_ghi[t] = static_cast<double>(ub_tfc[t] + ud_tfc[t]);
      }
    }
    const int rc_bc = hipatia_mpi::mpi_bcast_bytes(
        terrain_ghi.data(), T * sizeof(double), owner_tfc, ctx.comm, comm_time);
    if (rc_bc != 0) {
      cache.clear();
      hipatia_mpi::release_vr_comm(ctx);
      return rc_bc;
    }
#pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1)
    for (size_t s = 0; s < S; ++s) {
      const double gvf = 0.5 * (1.0 - std::cos(in->surf_zenith[s]));
      const double tr = in->terrain_reflectivity;
      float* dst = surf_urefl_local.data() + s * T;
      for (size_t t = 0; t < T; ++t) {
        dst[t] = static_cast<float>((tr * terrain_ghi[t]) * gvf);
      }
    }
  } else {
    std::fill(surf_urefl_local.begin(), surf_urefl_local.end(), 0.0f);
  }
  if (is_receiver) {
    std::copy(surf_urefl_local.begin(), surf_urefl_local.end(), out->surf_unoccluded_reflected);
  }

  const auto t_solve_1 = std::chrono::steady_clock::now();
  const double solve_s = std::max(0.0, std::chrono::duration<double>(t_solve_1 - t_solve_0).count() - (comm_time - solve_comm_before));

  // Stages 4 + 5 + 6: Local epilogue using per-source-rank scattered reflected columns
  const auto t_epi_0 = std::chrono::steady_clock::now();
  const double epi_comm_before = comm_time;

  std::vector<size_t> refl_recv_off(static_cast<size_t>(ctx.vr_size), 0);
  for (int src = 1; src < ctx.vr_size; ++src) {
    const size_t prev = static_cast<size_t>(src - 1);
    refl_recv_off[static_cast<size_t>(src)] = refl_recv_off[prev] + N_r * k_counts[prev];
  }

  std::vector<double> eb_abs_loc(T, 0.0);
  std::vector<double> eb_sky_loc(T, 0.0);
  std::vector<double> eb_sink_loc(T, 0.0);
  std::vector<double> eb_lost_loc(T, 0.0);
  const size_t seg_count = (n_months > 0) ? n_months : 1;

  auto process_epi_local = [&](size_t cl,
                               double* loc_abs,
                               double* loc_sky,
                               double* loc_sink,
                               double* loc_lost) {
    const size_t c = c_start + cl;
    const float* beam_row = beam_local.data() + cl * T;
    const float* diff_row = diff_local.data() + cl * T;
    float* refl_row = refl_local.data() + cl * T;
    float* glob_row = glob_local.data() + cl * T;
    const float* ubeam_row = ubeam_local.data() + cl * T;
    const float* udiff_row = udiff_local.data() + cl * T;
    const float* urefl_row = surf_urefl_local.data() + static_cast<size_t>(in->cell_surface[c]) * T;

    std::fill_n(refl_row, T, 0.0f);
    if (K_rad > 0) {
      for (int src = 0; src < ctx.vr_size; ++src) {
        const size_t si = static_cast<size_t>(src);
        const size_t kr_src = k_counts[si];
        if (kr_src == 0) continue;
        const size_t ks_src = k_starts[si];
        const float* src_row = refl_recv_f32.data() + refl_recv_off[si] + cl * kr_src;
        for (size_t kl = 0; kl < kr_src; ++kl) {
          refl_row[rad_act_t[ks_src + kl]] = src_row[kl];
        }
      }
    }

    const double area = static_cast<double>(static_cast<float>(in->cell_areas[c]));
    const double rho = static_cast<double>(static_cast<float>(in->cell_rho[c]));
    const double tau = static_cast<double>(static_cast<float>(in->cell_tau[c]));
    const double f_sink = f_sink_local[cl];
    const double f_sky = f_sky_local[cl];
    const double w_abs = area * (1.0 - rho - tau);
    const double w_sky = area * rho * f_sky;
    const double w_sink = area * rho * f_sink;
    const double w_lost = area * tau;

    double ba = 0.0, dfa = 0.0, rfa = 0.0, gla = 0.0;
    double uba = 0.0, udfa = 0.0, urfa = 0.0;
    size_t bsha_cnt = 0;

    for (size_t m = 0; m < seg_count; ++m) {
      const size_t h0 = (n_months > 0) ? in->month_hour_offsets[m] : 0;
      const size_t h1 = (n_months > 0) ? in->month_hour_offsets[m + 1] : T;
      double bm = 0.0, dfm = 0.0, rfm = 0.0, glm = 0.0;
      double ubm = 0.0, udfm = 0.0, urfm = 0.0;
      size_t bshm_cnt = 0;

      for (size_t t = h0; t < h1; ++t) {
        const float b_f = beam_row[t];
        const float d_f = diff_row[t];
        const float r_f = refl_row[t];
        const float g_f = b_f + d_f + r_f;
        glob_row[t] = g_f;

        const double g_d = static_cast<double>(g_f);
        const double r_d = static_cast<double>(r_f);
        bm += static_cast<double>(b_f);
        dfm += static_cast<double>(d_f);
        rfm += r_d;
        glm += g_d;
        ubm += static_cast<double>(ubeam_row[t]);
        udfm += static_cast<double>(udiff_row[t]);
        urfm += static_cast<double>(urefl_row[t]);
        if (b_f > 0.0f) ++bshm_cnt;

        loc_abs[t] += w_abs * g_d;
        loc_sky[t] += w_sky * g_d;
        loc_sink[t] += w_sink * g_d;
        loc_lost[t] += w_lost * r_d;
      }

      ba += bm; dfa += dfm; rfa += rfm; gla += glm;
      uba += ubm; udfa += udfm; urfa += urfm;
      bsha_cnt += bshm_cnt;

      if (n_months > 0) {
        const float bm_f = static_cast<float>(bm);
        const float dfm_f = static_cast<float>(dfm);
        const float rfm_f = static_cast<float>(rfm);
        const float glm_f = static_cast<float>(glm);
        const float ubm_f = static_cast<float>(ubm);
        const float udfm_f = static_cast<float>(udfm);
        const float urfm_f = static_cast<float>(urfm);
        const float ogm_f = bm_f + dfm_f;
        const float ugm_f = ubm_f + udfm_f;

        float* m_base = monthly_local.data() + (cl * HIPATIA_RAD_METRIC_COUNT) * n_months;
        m_base[HIPATIA_METRIC_BEAM_IRRADIANCE * n_months + m] = bm_f;
        m_base[HIPATIA_METRIC_DIFFUSE_IRRADIANCE * n_months + m] = dfm_f;
        m_base[HIPATIA_METRIC_REFLECTED_IRRADIANCE * n_months + m] = rfm_f;
        m_base[HIPATIA_METRIC_GLOBAL_IRRADIANCE * n_months + m] = glm_f;
        m_base[HIPATIA_METRIC_BSR * n_months + m] = (ubm_f > 0.0f) ? (bm_f / ubm_f) : 0.0f;
        m_base[HIPATIA_METRIC_DSR * n_months + m] = (udfm_f > 0.0f) ? (dfm_f / udfm_f) : 0.0f;
        m_base[HIPATIA_METRIC_GSR * n_months + m] = (ugm_f > 0.0f) ? (ogm_f / ugm_f) : 0.0f;
        m_base[HIPATIA_METRIC_RR * n_months + m] = (urfm_f > 0.0f) ? (rfm_f / urfm_f) : 0.0f;
        m_base[HIPATIA_METRIC_SSR * n_months + m] = (ugm_f > 0.0f) ? (glm_f / ugm_f) : 0.0f;
        m_base[HIPATIA_METRIC_BEAM_SUN_HOURS * n_months + m] = static_cast<float>(bshm_cnt);
      }
    }

    const double oga = ba + dfa;
    const double uga = uba + udfa;
    double* a_dst = annual_local.data() + cl * HIPATIA_RAD_METRIC_COUNT;
    a_dst[HIPATIA_METRIC_BEAM_IRRADIANCE] = ba;
    a_dst[HIPATIA_METRIC_DIFFUSE_IRRADIANCE] = dfa;
    a_dst[HIPATIA_METRIC_REFLECTED_IRRADIANCE] = rfa;
    a_dst[HIPATIA_METRIC_GLOBAL_IRRADIANCE] = gla;
    a_dst[HIPATIA_METRIC_BSR] = (uba > 0.0) ? (ba / uba) : 0.0;
    a_dst[HIPATIA_METRIC_DSR] = (udfa > 0.0) ? (dfa / udfa) : 0.0;
    a_dst[HIPATIA_METRIC_GSR] = (uga > 0.0) ? (oga / uga) : 0.0;
    a_dst[HIPATIA_METRIC_RR] = (urfa > 0.0) ? (rfa / urfa) : 0.0;
    a_dst[HIPATIA_METRIC_SSR] = (uga > 0.0) ? (gla / uga) : 0.0;
    a_dst[HIPATIA_METRIC_BEAM_SUN_HOURS] = static_cast<double>(bsha_cnt);
  };

  if (n_threads <= 1) {
    for (size_t cl = 0; cl < N_r; ++cl) {
      process_epi_local(cl, eb_abs_loc.data(), eb_sky_loc.data(), eb_sink_loc.data(), eb_lost_loc.data());
    }
  } else {
    int actual_threads = 1;
    std::vector<double> eb_abs_all(static_cast<size_t>(n_threads) * T, 0.0);
    std::vector<double> eb_sky_all(static_cast<size_t>(n_threads) * T, 0.0);
    std::vector<double> eb_sink_all(static_cast<size_t>(n_threads) * T, 0.0);
    std::vector<double> eb_lost_all(static_cast<size_t>(n_threads) * T, 0.0);
#pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#pragma omp single
      { actual_threads = omp_get_num_threads(); }
#else
      const int tid = 0;
#endif
      const size_t t_off = static_cast<size_t>(tid) * T;
      double* loc_abs = eb_abs_all.data() + t_off;
      double* loc_sky = eb_sky_all.data() + t_off;
      double* loc_sink = eb_sink_all.data() + t_off;
      double* loc_lost = eb_lost_all.data() + t_off;
#pragma omp for schedule(static)
      for (size_t cl = 0; cl < N_r; ++cl) {
        process_epi_local(cl, loc_abs, loc_sky, loc_sink, loc_lost);
      }
#pragma omp for schedule(static)
      for (size_t t = 0; t < T; ++t) {
        double a = 0.0, k = 0.0, s = 0.0, l = 0.0;
        for (int t_id = 0; t_id < actual_threads; ++t_id) {
          const size_t idx = static_cast<size_t>(t_id) * T + t;
          a += eb_abs_all[idx];
          k += eb_sky_all[idx];
          s += eb_sink_all[idx];
          l += eb_lost_all[idx];
        }
        eb_abs_loc[t] = a;
        eb_sky_loc[t] = k;
        eb_sink_loc[t] = s;
        eb_lost_loc[t] = l;
      }
    }
  }
  std::vector<float>().swap(refl_recv_f32);

  // Deterministic energy balance reduction across ranks in order 0..vr_size-1
  const bool vr_allgather = (gather_to_all != 0) && !use_world_gather_then_bcast;
  std::vector<double> eb_pack_loc(4 * T);
  std::copy(eb_abs_loc.begin(), eb_abs_loc.end(), eb_pack_loc.begin());
  std::copy(eb_sky_loc.begin(), eb_sky_loc.end(), eb_pack_loc.begin() + T);
  std::copy(eb_sink_loc.begin(), eb_sink_loc.end(), eb_pack_loc.begin() + 2 * T);
  std::copy(eb_lost_loc.begin(), eb_lost_loc.end(), eb_pack_loc.begin() + 3 * T);

  std::vector<size_t> eb_counts(static_cast<size_t>(ctx.vr_size), 4 * T * sizeof(double));
  std::vector<double> eb_all_ranks;
  if (is_receiver) {
    eb_all_ranks.resize(static_cast<size_t>(ctx.vr_size) * 4 * T);
  }
  int rc = 0;
  if (vr_allgather) {
    rc = hipatia_mpi::mpi_allgatherv_bytes(
        eb_pack_loc.data(), 4 * T * sizeof(double), eb_all_ranks.data(), eb_counts, ctx.comm, comm_time);
  } else {
    rc = hipatia_mpi::mpi_gatherv_bytes(
        eb_pack_loc.data(), 4 * T * sizeof(double),
        is_receiver ? eb_all_ranks.data() : nullptr, eb_counts, 0, ctx.comm, comm_time);
  }

  std::vector<size_t> mat_bytes(static_cast<size_t>(ctx.vr_size));
  std::vector<size_t> ann_bytes(static_cast<size_t>(ctx.vr_size));
  std::vector<size_t> mon_bytes(static_cast<size_t>(ctx.vr_size));
  for (int r = 0; r < ctx.vr_size; ++r) {
    const size_t rc_cnt = rank_cell_counts[static_cast<size_t>(r)];
    mat_bytes[static_cast<size_t>(r)] = rc_cnt * T * sizeof(float);
    ann_bytes[static_cast<size_t>(r)] = rc_cnt * HIPATIA_RAD_METRIC_COUNT * sizeof(double);
    mon_bytes[static_cast<size_t>(r)] = rc_cnt * HIPATIA_RAD_METRIC_COUNT * n_months * sizeof(float);
  }

  auto gather_field = [&](const void* src, size_t nbytes, void* dst, const std::vector<size_t>& counts) {
    if (rc != 0) return;
    if (vr_allgather) {
      rc = hipatia_mpi::mpi_allgatherv_bytes(src, nbytes, dst, counts, ctx.comm, comm_time);
    } else {
      rc = hipatia_mpi::mpi_gatherv_bytes(src, nbytes, is_receiver ? dst : nullptr, counts, 0, ctx.comm, comm_time);
    }
  };

  gather_field(beam_local.data(), N_r * T * sizeof(float), is_receiver ? out->beam_irradiance : nullptr, mat_bytes);
  gather_field(diff_local.data(), N_r * T * sizeof(float), is_receiver ? out->diffuse_irradiance : nullptr, mat_bytes);
  gather_field(refl_local.data(), N_r * T * sizeof(float), is_receiver ? out->reflected_irradiance : nullptr, mat_bytes);
  gather_field(glob_local.data(), N_r * T * sizeof(float), is_receiver ? out->global_irradiance : nullptr, mat_bytes);
  gather_field(ubeam_local.data(), N_r * T * sizeof(float), is_receiver ? out->unoccluded_beam_irradiance : nullptr, mat_bytes);
  gather_field(udiff_local.data(), N_r * T * sizeof(float), is_receiver ? out->unoccluded_diffuse_irradiance : nullptr, mat_bytes);
  if (n_months > 0) {
    gather_field(monthly_local.data(), N_r * HIPATIA_RAD_METRIC_COUNT * n_months * sizeof(float),
                 is_receiver ? out->monthly_metrics : nullptr, mon_bytes);
  }
  gather_field(annual_local.data(), N_r * HIPATIA_RAD_METRIC_COUNT * sizeof(double),
               is_receiver ? out->annual_metrics : nullptr, ann_bytes);

  if (rc == 0 && is_receiver) {
    double sum_input = 0.0, sum_abs = 0.0, sum_sky = 0.0, sum_sink = 0.0, sum_lost = 0.0;
    double sum_abs_eta = 0.0, worst_abs_eta = -1.0, worst_eta = 0.0, worst_elev = 0.0;
    size_t active_eb_hours = 0, over_tol_count = 0;
    const float min_el_f = static_cast<float>(in->min_solar_elevation);

    for (size_t t = 0; t < T; ++t) {
      double a_t = 0.0, k_t = 0.0, s_t = 0.0, l_t = 0.0;
      for (int r = 0; r < ctx.vr_size; ++r) {
        const double* rp = eb_all_ranks.data() + static_cast<size_t>(r) * 4 * T;
        a_t += rp[t];
        k_t += rp[T + t];
        s_t += rp[2 * T + t];
        l_t += rp[3 * T + t];
      }
      const float bh_f = static_cast<float>(in->beam_horiz[t]);
      const float dh_f = static_cast<float>(in->diffuse_horiz[t]);
      const float sel_f = static_cast<float>(in->solar_elev_deg[t]);
      const double e_sky_t = static_cast<double>(bh_f + dh_f) * in->aperture_area;

      if ((sel_f >= min_el_f) && (e_sky_t > 0.0)) {
        const double model_t = a_t + k_t + s_t + l_t;
        sum_input += e_sky_t;
        sum_abs += a_t;
        sum_sky += k_t;
        sum_sink += s_t;
        sum_lost += l_t;

        const double eta_t = (model_t - e_sky_t) / e_sky_t * 100.0;
        const double abs_eta_t = std::abs(eta_t);
        sum_abs_eta += abs_eta_t;
        ++active_eb_hours;
        if (abs_eta_t > in->hourly_tol_pct) ++over_tol_count;
        if (abs_eta_t > worst_abs_eta) {
          worst_abs_eta = abs_eta_t;
          worst_eta = eta_t;
          worst_elev = static_cast<double>(sel_f);
        }
      }
    }

    const double h2s = in->hour_to_seconds;
    const double annual_input = sum_input * h2s;
    const double annual_model = (sum_abs + sum_sky + sum_sink + sum_lost) * h2s;

    out->energy_input = annual_input;
    out->energy_absorbed = sum_abs * h2s;
    out->energy_to_sky = sum_sky * h2s;
    out->energy_to_sink = sum_sink * h2s;
    out->uncomputed_energy = sum_lost * h2s;
    out->energy_balance = annual_model - annual_input;
    out->eta_annual_pct = (annual_input > 0.0) ? ((annual_model - annual_input) / annual_input * 100.0) : 0.0;
    out->eta_hourly_mean_abs_pct = (active_eb_hours > 0) ? (sum_abs_eta / static_cast<double>(active_eb_hours)) : 0.0;
    out->eta_hourly_worst_pct = worst_eta;
    out->worst_solar_elev_deg = worst_elev;
    out->n_hours_over_tol = over_tol_count;
  }

  cache.clear();
  const auto t_epi_1 = std::chrono::steady_clock::now();
  const double epi_s = std::max(0.0, std::chrono::duration<double>(t_epi_1 - t_epi_0).count() - (comm_time - epi_comm_before));
  const double total_elapsed = std::chrono::duration<double>(t_epi_1 - t_total_0).count();

  if (is_receiver && out != nullptr) {
    out->beam_time_seconds = beam_s;
    out->diffuse_time_seconds = diffuse_s;
    out->reflected_lu_time_seconds = lu_s;
    out->reflected_solve_time_seconds = solve_s;
    out->epilogue_time_seconds = epi_s;
    out->proc_time_seconds = std::max(0.0, total_elapsed - comm_time);
  }

  if (rc == 0 && use_world_gather_then_bcast) {
    rc = bcast_rad_outputs_world(out, N, S, T, n_months, ctx.world_rank, comm_time);
  }

  hipatia_mpi::release_vr_comm(ctx);
  if (out_comm_seconds != nullptr) {
    *out_comm_seconds = comm_time;
  }
  return rc;
}

}  // extern "C"
