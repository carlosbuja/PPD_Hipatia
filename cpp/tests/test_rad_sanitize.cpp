#include "hipatia_rad.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kBinMagic = 0x48524144u;  // 'HRAD'
constexpr uint32_t kBinVersion = 1u;

#pragma pack(push, 1)
struct RadSnapshotHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t n_surfaces;
  uint64_t n_cells;
  uint64_t n_patches;
  uint64_t n_timesteps;
  uint64_t n_months;
  uint64_t hours_per_day;
  int32_t beam_mode;
  int32_t sky_model;
  int32_t terrain_first_cell_idx;
  int32_t reserved;
  double terrain_reflectivity;
  double min_solar_elevation;
  double aperture_area;
  double hour_to_seconds;
  double hourly_tol_pct;
};
#pragma pack(pop)

static_assert(sizeof(RadSnapshotHeader) == 112, "Unexpected RadSnapshotHeader byte size");

template <typename T>
bool read_vec(std::ifstream& in, std::vector<T>& vec, size_t count) {
  vec.resize(count);
  if (count == 0) {
    return true;
  }
  return static_cast<bool>(
      in.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(count * sizeof(T))));
}

template <typename T>
bool check_all_finite(const std::vector<T>& vec, const char* name) {
  for (size_t i = 0; i < vec.size(); ++i) {
    if (!std::isfinite(static_cast<double>(vec[i]))) {
      std::fprintf(stderr, "ERROR: non-finite value in %s at flat index %zu\n", name, i);
      return false;
    }
  }
  return true;
}

bool solve_small_linear_system(std::vector<double> A, std::vector<double> b, size_t n, std::vector<double>& x) {
  x.assign(n, 0.0);
  for (size_t col = 0; col < n; ++col) {
    size_t piv = col;
    double best = std::abs(A[col * n + col]);
    for (size_t row = col + 1; row < n; ++row) {
      const double v = std::abs(A[row * n + col]);
      if (v > best) {
        best = v;
        piv = row;
      }
    }
    if (best < 1e-15) {
      return false;
    }
    if (piv != col) {
      for (size_t k = col; k < n; ++k) {
        std::swap(A[col * n + k], A[piv * n + k]);
      }
      std::swap(b[col], b[piv]);
    }
    for (size_t row = col + 1; row < n; ++row) {
      const double factor = A[row * n + col] / A[col * n + col];
      for (size_t k = col; k < n; ++k) {
        A[row * n + k] -= factor * A[col * n + k];
      }
      b[row] -= factor * b[col];
    }
  }
  for (size_t i = n; i-- > 0;) {
    double sum = b[i];
    for (size_t k = i + 1; k < n; ++k) {
      sum -= A[i * n + k] * x[k];
    }
    x[i] = sum / A[i * n + i];
  }
  return true;
}

bool run_abi_guard_tests() {
  std::printf("=== Running Rad ABI guard tests ===\n");
  if (hipatia_rad_run(nullptr, nullptr) != -1) {
    std::fprintf(stderr, "ERROR: expected -1 for null pointers\n");
    return false;
  }
  HipatiaRadInput in{};
  HipatiaRadOutput out{};
  if (hipatia_rad_run(&in, &out) != -2) {
    std::fprintf(stderr, "ERROR: expected -2 for zero dimensions\n");
    return false;
  }
  in.n_surfaces = 1;
  in.n_cells = 1;
  in.n_patches = 2;
  in.n_timesteps = 1;
  in.beam_mode = 99;
  if (hipatia_rad_run(&in, &out) != -3) {
    std::fprintf(stderr, "ERROR: expected -3 for invalid beam_mode\n");
    return false;
  }
  in.beam_mode = HIPATIA_BEAM_ANGULAR;
  in.sky_model = 0;
  if (hipatia_rad_run(&in, &out) != -4) {
    std::fprintf(stderr, "ERROR: expected -4 for null input arrays\n");
    return false;
  }
  std::printf("Rad ABI guard tests PASSED\n");
  return true;
}

bool run_synthetic_micro_test() {
  std::printf("=== Running Rad synthetic micro-test (3 surfaces / 3 cells) ===\n");
  const size_t S = 3;
  const size_t N = 3;
  const size_t P = 8;
  const size_t T = 6;
  const double pi = 3.14159265358979323846;

  // Build symmetric hemisphere patches (4 sky, 4 sink)
  std::vector<double> patch_data(P * 4, 0.0);
  std::vector<double> a_all(P * 3, 0.0);
  for (size_t p = 0; p < P; ++p) {
    const bool is_sky = (p < 4);
    const double az = (static_cast<double>(p % 4) + 0.5) * (0.5 * pi);
    const double el = is_sky ? (pi / 4.0) : (-pi / 4.0);
    patch_data[p * 4 + 0] = static_cast<double>(p);
    patch_data[p * 4 + 1] = az;
    patch_data[p * 4 + 2] = el;
    patch_data[p * 4 + 3] = 1.0 / static_cast<double>(P);
    a_all[p * 3 + 0] = std::cos(el) * std::sin(az);
    a_all[p * 3 + 1] = std::cos(el) * std::cos(az);
    a_all[p * 3 + 2] = std::sin(el);
  }

  // 2 vertical facing walls + 1 horizontal terrain surface
  std::vector<double> surf_zenith = {pi * 0.5, pi * 0.5, 0.0};
  std::vector<int32_t> cell_surface = {0, 1, 2};
  std::vector<double> cell_normals = {
    0.0,  1.0, 0.0,
    0.0, -1.0, 0.0,
    0.0,  0.0, 1.0
  };
  std::vector<double> cell_areas = {10.0, 10.0, 20.0};
  std::vector<double> cell_rho = {0.30, 0.40, 0.20};
  std::vector<double> cell_tau = {0.0, 0.0, 0.0};

  std::vector<float> tau_patches(N * P, 0.0f);
  for (size_t c = 0; c < N; ++c) {
    for (size_t p = 0; p < 4; ++p) {
      tau_patches[c * P + p] = (c == 2 || p != c) ? 1.0f : 0.5f;
    }
  }

  // Symmetric physical view factor matrix (N x (N + 2))
  std::vector<float> view_factors = {
    0.0f, 0.35f, 0.25f, 0.10f, 0.30f,
    0.35f, 0.0f, 0.25f, 0.10f, 0.30f,
    0.125f, 0.125f, 0.0f, 0.05f, 0.70f
  };

  std::vector<double> solar_az_deg = {0.0, 90.0, 140.0, 180.0, 230.0, 270.0};
  std::vector<double> solar_elev_deg = {0.0, 25.0, 50.0, 65.0, 35.0, 2.0};
  std::vector<double> beam_horiz = {0.0, 300.0, 600.0, 750.0, 420.0, 10.0};
  std::vector<double> diffuse_horiz = {0.0, 120.0, 180.0, 200.0, 150.0, 20.0};

  const int beam_modes[3] = {
    HIPATIA_BEAM_EUCLIDEAN, HIPATIA_BEAM_ANGULAR, HIPATIA_BEAM_AVERAGE
  };
  const int sky_models[2] = {
    HIPATIA_SKY_ISOTROPIC, HIPATIA_SKY_ANISOTROPIC_PEREZ
  };
  const int thread_counts[2] = {1, 4};

  for (int nt : thread_counts) {
    for (int bm : beam_modes) {
      for (int sm : sky_models) {
        std::vector<float> beam_out(N * T);
        std::vector<float> diff_out(N * T);
        std::vector<float> refl_out(N * T);
        std::vector<float> glob_out(N * T);
        std::vector<float> ubeam_out(N * T);
        std::vector<float> udiff_out(N * T);
        std::vector<float> surf_urefl_out(S * T);
        std::vector<double> annual_out(N * HIPATIA_RAD_METRIC_COUNT);

        HipatiaRadInput in{};
        in.n_surfaces = S;
        in.n_cells = N;
        in.n_patches = P;
        in.n_timesteps = T;
        in.n_months = 0;
        in.hours_per_day = 0;
        in.beam_mode = bm;
        in.sky_model = sm;
        in.num_threads = nt;
        in.terrain_first_cell_idx = 2;
      in.terrain_reflectivity = 0.20;
      in.min_solar_elevation = 5.0;
      in.aperture_area = 20.0;
      in.hour_to_seconds = 3600.0;
      in.hourly_tol_pct = 10.0;
      in.month_hour_offsets = nullptr;
      in.surf_zenith = surf_zenith.data();
      in.cell_surface = cell_surface.data();
      in.cell_normals = cell_normals.data();
      in.cell_areas = cell_areas.data();
      in.cell_rho = cell_rho.data();
      in.cell_tau = cell_tau.data();
      in.patch_data = patch_data.data();
      in.a_all = a_all.data();
      in.transmissivity_patches = tau_patches.data();
      in.view_factors = view_factors.data();
      in.solar_az_deg = solar_az_deg.data();
      in.solar_elev_deg = solar_elev_deg.data();
      in.beam_horiz = beam_horiz.data();
      in.diffuse_horiz = diffuse_horiz.data();

      HipatiaRadOutput out{};
      out.beam_irradiance = beam_out.data();
      out.diffuse_irradiance = diff_out.data();
      out.reflected_irradiance = refl_out.data();
      out.global_irradiance = glob_out.data();
      out.unoccluded_beam_irradiance = ubeam_out.data();
      out.unoccluded_diffuse_irradiance = udiff_out.data();
      out.surf_unoccluded_reflected = surf_urefl_out.data();
      out.monthly_metrics = nullptr;
      out.annual_metrics = annual_out.data();

      const int rc = hipatia_rad_run(&in, &out);
      if (rc != 0) {
        std::fprintf(stderr, "ERROR: synthetic hipatia_rad_run failed (bm=%d, sm=%d, rc=%d)\n", bm, sm, rc);
        return false;
      }

      if (!check_all_finite(beam_out, "synth.beam") ||
          !check_all_finite(diff_out, "synth.diff") ||
          !check_all_finite(refl_out, "synth.refl") ||
          !check_all_finite(glob_out, "synth.glob") ||
          !check_all_finite(ubeam_out, "synth.ubeam") ||
          !check_all_finite(udiff_out, "synth.udiff") ||
          !check_all_finite(surf_urefl_out, "synth.surf_urefl") ||
          !check_all_finite(annual_out, "synth.annual")) {
        return false;
      }

      // Independent double-precision algebraic verification of (I - diag(rho)*VF)*J = diag(rho)*(Eb+Ed)
      std::vector<double> A_ref(N * N, 0.0);
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
          A_ref[i * N + j] = ((i == j) ? 1.0 : 0.0) - cell_rho[i] * static_cast<double>(view_factors[i * (N + 2) + j]);
        }
      }
      for (size_t t = 0; t < T; ++t) {
        std::vector<double> b_vec(N);
        for (size_t i = 0; i < N; ++i) {
          b_vec[i] = cell_rho[i] * (static_cast<double>(beam_out[i * T + t]) +
                                    static_cast<double>(diff_out[i * T + t]));
        }
        std::vector<double> J_ref;
        if (!solve_small_linear_system(A_ref, b_vec, N, J_ref)) {
          std::fprintf(stderr, "ERROR: failed solving synthetic 3x3 reference system\n");
          return false;
        }
        double max_j_res = 0.0;
        for (size_t i = 0; i < N; ++i) {
          double lhs = 0.0;
          for (size_t j = 0; j < N; ++j) {
            lhs += A_ref[i * N + j] * J_ref[j];
          }
          max_j_res = std::max(max_j_res, std::abs(lhs - b_vec[i]));
        }
        if (!(max_j_res < 1e-11)) {
          std::fprintf(stderr, "ERROR: reference radiosity residual %.3e >= 1e-11\n", max_j_res);
          return false;
        }
        for (size_t i = 0; i < N; ++i) {
          double refl_ref = 0.0;
          for (size_t j = 0; j < N; ++j) {
            refl_ref += static_cast<double>(view_factors[i * (N + 2) + j]) * J_ref[j];
          }
          const double err = std::abs(static_cast<double>(refl_out[i * T + t]) - refl_ref);
          if (!(err < 1e-4)) {
            std::fprintf(stderr, "ERROR: synthetic refl mismatch %.3e at (cell=%zu, t=%zu)\n", err, i, t);
            return false;
          }
        }
      }
      }
    }
  }

  std::printf("Synthetic Rad micro-test PASSED (all 3 beam modes x 2 sky models x 1T/4T)\n");
  return true;
}

bool compare_f32_tol(const std::vector<float>& got,
                     const std::vector<float>& ref,
                     double atol,
                     double rtol,
                     const char* name,
                     double& out_max_abs,
                     double& out_max_rel) {
  out_max_abs = 0.0;
  out_max_rel = 0.0;
  size_t exceed = 0;
  size_t first_idx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = static_cast<double>(got[i]);
    const double r = static_cast<double>(ref[i]);
    if (!std::isfinite(g)) {
      std::fprintf(stderr, "ERROR: non-finite %s at %zu\n", name, i);
      return false;
    }
    const double a = std::abs(g - r);
    const double rel = (r != 0.0) ? (a / std::abs(r)) : ((a != 0.0) ? 1e30 : 0.0);
    if (a > out_max_abs) {
      out_max_abs = a;
    }
    if (rel > out_max_rel) {
      out_max_rel = rel;
    }
    if (a > atol + rtol * std::abs(r)) {
      if (exceed == 0) {
        first_idx = i;
      }
      ++exceed;
    }
  }
  if (exceed > 0) {
    std::fprintf(stderr,
                 "ERROR: %s exceed=%zu (first idx=%zu: got=%.6g ref=%.6g, max_abs=%.3e)\n",
                 name, exceed, first_idx, static_cast<double>(got[first_idx]),
                 static_cast<double>(ref[first_idx]), out_max_abs);
    return false;
  }
  return true;
}

bool run_snapshot_test(const std::string& bin_path) {
  std::printf("=== Running Rad snapshot verification against %s ===\n", bin_path.c_str());
  std::ifstream in_file(bin_path, std::ios::binary);
  if (!in_file) {
    std::fprintf(stderr, "ERROR: cannot open snapshot file: %s\n", bin_path.c_str());
    return false;
  }

  RadSnapshotHeader hdr{};
  if (!in_file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
    std::fprintf(stderr, "ERROR: failed reading snapshot header\n");
    return false;
  }
  if (hdr.magic != kBinMagic || hdr.version != kBinVersion) {
    std::fprintf(stderr, "ERROR: bad snapshot header magic=0x%08x version=%u\n", hdr.magic, hdr.version);
    return false;
  }

  const size_t S = static_cast<size_t>(hdr.n_surfaces);
  const size_t N = static_cast<size_t>(hdr.n_cells);
  const size_t P = static_cast<size_t>(hdr.n_patches);
  const size_t T = static_cast<size_t>(hdr.n_timesteps);
  const size_t M = static_cast<size_t>(hdr.n_months);
  const size_t n_metrics = static_cast<size_t>(HIPATIA_RAD_METRIC_COUNT);

  std::vector<uint64_t> month_offsets_u64;
  std::vector<double> surf_zenith, cell_normals, cell_areas, cell_rho, cell_tau, patch_data, a_all;
  std::vector<int32_t> cell_surface;
  std::vector<float> tau_patches, view_factors;
  std::vector<double> solar_az_deg, solar_elev_deg, beam_horiz, diffuse_horiz;

  std::vector<float> ref_beam, ref_diff, ref_refl, ref_glob, ref_ubeam, ref_udiff, ref_surf_urefl;
  std::vector<float> ref_monthly;
  std::vector<double> ref_annual, ref_eb_j;

  const size_t month_len = (M > 0) ? (M + 1) : 0;
  if (!read_vec(in_file, month_offsets_u64, month_len) ||
      !read_vec(in_file, surf_zenith, S) ||
      !read_vec(in_file, cell_surface, N) ||
      !read_vec(in_file, cell_normals, N * 3) ||
      !read_vec(in_file, cell_areas, N) ||
      !read_vec(in_file, cell_rho, N) ||
      !read_vec(in_file, cell_tau, N) ||
      !read_vec(in_file, patch_data, P * 4) ||
      !read_vec(in_file, a_all, P * 3) ||
      !read_vec(in_file, tau_patches, N * P) ||
      !read_vec(in_file, view_factors, N * (N + 2)) ||
      !read_vec(in_file, solar_az_deg, T) ||
      !read_vec(in_file, solar_elev_deg, T) ||
      !read_vec(in_file, beam_horiz, T) ||
      !read_vec(in_file, diffuse_horiz, T) ||
      !read_vec(in_file, ref_beam, N * T) ||
      !read_vec(in_file, ref_diff, N * T) ||
      !read_vec(in_file, ref_refl, N * T) ||
      !read_vec(in_file, ref_glob, N * T) ||
      !read_vec(in_file, ref_ubeam, N * T) ||
      !read_vec(in_file, ref_udiff, N * T) ||
      !read_vec(in_file, ref_surf_urefl, S * T) ||
      !read_vec(in_file, ref_monthly, N * n_metrics * M) ||
      !read_vec(in_file, ref_annual, N * n_metrics) ||
      !read_vec(in_file, ref_eb_j, 6)) {
    std::fprintf(stderr, "ERROR: truncated Rad snapshot binary file\n");
    return false;
  }

  char extra_byte = 0;
  if (in_file.read(&extra_byte, 1)) {
    std::fprintf(stderr, "ERROR: unexpected trailing bytes in Rad snapshot binary\n");
    return false;
  }

  std::vector<size_t> month_offsets(month_offsets_u64.size());
  for (size_t i = 0; i < month_offsets_u64.size(); ++i) {
    month_offsets[i] = static_cast<size_t>(month_offsets_u64[i]);
  }

  std::vector<float> got_beam(N * T);
  std::vector<float> got_diff(N * T);
  std::vector<float> got_refl(N * T);
  std::vector<float> got_glob(N * T);
  std::vector<float> got_ubeam(N * T);
  std::vector<float> got_udiff(N * T);
  std::vector<float> got_surf_urefl(S * T);
  std::vector<float> got_monthly(N * n_metrics * M);
  std::vector<double> got_annual(N * n_metrics);

  HipatiaRadInput in{};
  in.n_surfaces = S;
  in.n_cells = N;
  in.n_patches = P;
  in.n_timesteps = T;
  in.n_months = M;
  in.hours_per_day = static_cast<size_t>(hdr.hours_per_day);
  in.beam_mode = hdr.beam_mode;
  in.sky_model = hdr.sky_model;
  in.terrain_first_cell_idx = hdr.terrain_first_cell_idx;
  in.terrain_reflectivity = hdr.terrain_reflectivity;
  in.min_solar_elevation = hdr.min_solar_elevation;
  in.aperture_area = hdr.aperture_area;
  in.hour_to_seconds = hdr.hour_to_seconds;
  in.hourly_tol_pct = hdr.hourly_tol_pct;
  in.month_hour_offsets = (M > 0) ? month_offsets.data() : nullptr;
  in.surf_zenith = surf_zenith.data();
  in.cell_surface = cell_surface.data();
  in.cell_normals = cell_normals.data();
  in.cell_areas = cell_areas.data();
  in.cell_rho = cell_rho.data();
  in.cell_tau = cell_tau.data();
  in.patch_data = patch_data.data();
  in.a_all = a_all.data();
  in.transmissivity_patches = tau_patches.data();
  in.view_factors = view_factors.data();
  in.solar_az_deg = solar_az_deg.data();
  in.solar_elev_deg = solar_elev_deg.data();
  in.beam_horiz = beam_horiz.data();
  in.diffuse_horiz = diffuse_horiz.data();

  HipatiaRadOutput out{};
  out.beam_irradiance = got_beam.data();
  out.diffuse_irradiance = got_diff.data();
  out.reflected_irradiance = got_refl.data();
  out.global_irradiance = got_glob.data();
  out.unoccluded_beam_irradiance = got_ubeam.data();
  out.unoccluded_diffuse_irradiance = got_udiff.data();
  out.surf_unoccluded_reflected = got_surf_urefl.data();
  out.monthly_metrics = (M > 0) ? got_monthly.data() : nullptr;
  out.annual_metrics = got_annual.data();

  const int thread_counts[2] = {1, 4};
  for (int nt : thread_counts) {
    std::printf("--- Validating Rad snapshot with num_threads=%d ---\n", nt);
    in.num_threads = nt;
    std::fill(got_beam.begin(), got_beam.end(), -1.0f);
    std::fill(got_diff.begin(), got_diff.end(), -1.0f);
    std::fill(got_refl.begin(), got_refl.end(), -1.0f);
    std::fill(got_glob.begin(), got_glob.end(), -1.0f);

    const int rc = hipatia_rad_run(&in, &out);
    if (rc != 0) {
      std::fprintf(stderr, "ERROR: hipatia_rad_run(nt=%d) returned %d\n", nt, rc);
      return false;
    }

    bool ok = true;
    double max_abs = 0.0;
    double max_rel = 0.0;
    const double rad_atol = 1e-4;
    const double rad_rtol = 1e-6;

    auto check_series = [&](const std::vector<float>& g, const std::vector<float>& r, const char* nm) {
      double a = 0.0, rel = 0.0;
      const bool pass = compare_f32_tol(g, r, rad_atol, rad_rtol, nm, a, rel);
      std::printf("  %-28s: max_abs=%.3e, max_rel=%.3e (%s)\n", nm, a, rel, pass ? "OK" : "FAIL");
      ok = ok && pass;
    };

    check_series(got_beam, ref_beam, "beam_irradiance");
    check_series(got_diff, ref_diff, "diffuse_irradiance");
    check_series(got_refl, ref_refl, "reflected_irradiance");
    check_series(got_glob, ref_glob, "global_irradiance");
    check_series(got_ubeam, ref_ubeam, "unoccluded_beam");
    check_series(got_udiff, ref_udiff, "unoccluded_diffuse");
    check_series(got_surf_urefl, ref_surf_urefl, "surf_unoccluded_reflected");

    size_t sun_hours_mismatches = 0;
    double max_irrad_m_err = 0.0;
    double max_ratio_m_err = 0.0;
    for (size_t c = 0; c < N; ++c) {
      for (size_t k = 0; k < n_metrics; ++k) {
        const double ga = got_annual[c * n_metrics + k];
        const double ra = ref_annual[c * n_metrics + k];
        if (!std::isfinite(ga)) {
          ok = false;
        }
        if (k == HIPATIA_METRIC_BEAM_SUN_HOURS) {
          if (ga != ra) {
            ++sun_hours_mismatches;
          }
        } else {
          const double diff = std::abs(ga - ra);
          const double atol = (k <= HIPATIA_METRIC_GLOBAL_IRRADIANCE) ? 0.1 : 1e-5;
          if (k <= HIPATIA_METRIC_GLOBAL_IRRADIANCE) {
            max_irrad_m_err = std::max(max_irrad_m_err, diff);
          } else {
            max_ratio_m_err = std::max(max_ratio_m_err, diff);
          }
          if (diff > atol + 2e-6 * std::abs(ra)) {
            std::fprintf(stderr, "ERROR: annual metric %zu mismatch at cell=%zu: got=%.6g ref=%.6g\n",
                         k, c, ga, ra);
            ok = false;
          }
        }
        for (size_t m = 0; m < M; ++m) {
          const size_t idx = (c * n_metrics + k) * M + m;
          const double gm = static_cast<double>(got_monthly[idx]);
          const double rm = static_cast<double>(ref_monthly[idx]);
          if (!std::isfinite(gm)) {
            ok = false;
          }
          if (k == HIPATIA_METRIC_BEAM_SUN_HOURS) {
            if (gm != rm) {
              ++sun_hours_mismatches;
            }
          } else {
            const double diff = std::abs(gm - rm);
            const double atol = (k <= HIPATIA_METRIC_GLOBAL_IRRADIANCE) ? 0.1 : 1e-5;
            if (k <= HIPATIA_METRIC_GLOBAL_IRRADIANCE) {
              max_irrad_m_err = std::max(max_irrad_m_err, diff);
            } else {
              max_ratio_m_err = std::max(max_ratio_m_err, diff);
            }
            if (diff > atol + 2e-6 * std::abs(rm)) {
              std::fprintf(stderr, "ERROR: monthly metric %zu mismatch at (cell=%zu, m=%zu): got=%.6g ref=%.6g\n",
                           k, c, m, gm, rm);
              ok = false;
            }
          }
        }
      }
    }
    if (sun_hours_mismatches > 0) {
      std::fprintf(stderr, "ERROR: beam_sun_hours mismatches=%zu\n", sun_hours_mismatches);
      ok = false;
    }

    const double j_to_mwh = 1.0 / (1e6 * hdr.hour_to_seconds);
    const double got_eb[6] = {
      out.energy_input, out.energy_absorbed, out.energy_to_sky,
      out.energy_to_sink, out.uncomputed_energy, out.energy_balance
    };
    double max_eb_mwh_err = 0.0;
    for (int i = 0; i < 6; ++i) {
      const double gmwh = got_eb[i] * j_to_mwh;
      const double rmwh = ref_eb_j[i] * j_to_mwh;
      const double err = std::abs(gmwh - rmwh);
      max_eb_mwh_err = std::max(max_eb_mwh_err, err);
      if (!std::isfinite(gmwh) || err > 0.05 + 1e-6 * std::abs(rmwh)) {
        std::fprintf(stderr, "ERROR: energy_balance[%d] MWh mismatch: got=%.6f ref=%.6f\n", i, gmwh, rmwh);
        ok = false;
      }
    }

    (void)max_abs;
    (void)max_rel;
    std::printf("  Dims: S=%zu N=%zu P=%zu T=%zu sky_model=%d nt=%d | T_PROC=%.6fs "
                "(beam=%.4fs, diff=%.4fs, lu=%.4fs, solve=%.4fs, epi=%.4fs)\n",
                S, N, P, T, hdr.sky_model, nt, out.proc_time_seconds,
                out.beam_time_seconds, out.diffuse_time_seconds,
                out.reflected_lu_time_seconds, out.reflected_solve_time_seconds,
                out.epilogue_time_seconds);
    std::printf("  Metrics: beam_sun_hours_mismatches=%zu, max_irrad_err=%.3e, max_ratio_err=%.3e\n",
                sun_hours_mismatches, max_irrad_m_err, max_ratio_m_err);
    std::printf("  Energy balance max error: %.3e MWh (tol 0.05 MWh)\n", max_eb_mwh_err);
    if (!ok) {
      return false;
    }
  }

  std::printf("Rad snapshot verification PASSED (1T and 4T)!\n");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (!run_abi_guard_tests()) {
    return 1;
  }
  if (!run_synthetic_micro_test()) {
    return 1;
  }

  std::vector<std::string> bin_paths;
  if (argc >= 2) {
    for (int i = 1; i < argc; ++i) {
      if (argv[i] != nullptr && std::strlen(argv[i]) > 0) {
        bin_paths.emplace_back(argv[i]);
      }
    }
  } else {
    const char* defaults[2] = {
      ".oracle_snapshots/rad/base_rad_isotropic_flat.bin",
      ".oracle_snapshots/rad/base_rad_anisotropic_flat.bin"
    };
    for (const char* path : defaults) {
      std::ifstream probe(path, std::ios::binary);
      if (probe.good()) {
        bin_paths.emplace_back(path);
      }
    }
  }

  if (bin_paths.empty()) {
    std::printf("No Rad snapshot binary path provided/found; synthetic test only.\n");
    return 0;
  }

  for (const std::string& p : bin_paths) {
    if (!run_snapshot_test(p)) {
      return 1;
    }
  }
  return 0;
}
