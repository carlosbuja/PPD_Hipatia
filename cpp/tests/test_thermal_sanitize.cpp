#include "hipatia_thermal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kBinMagic = 0x4854484Du;  // 'HTHM'
constexpr uint32_t kBinVersion = 1u;

#pragma pack(push, 1)
struct ThermalSnapshotHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t n_cells;
  uint64_t n_steps;
  uint64_t n_coeff_rows;
  uint64_t n_coeff;
  uint64_t n_roots;
  uint64_t max_iterations;
  double hc_indoor;
  double hc_outdoor;
  double sigma;
  double rel_tol_pct;
};
#pragma pack(pop)

static_assert(sizeof(ThermalSnapshotHeader) == 88, "Unexpected ThermalSnapshotHeader byte size");

template <typename T>
bool read_vec(std::ifstream& in, std::vector<T>& vec, size_t count) {
  vec.resize(count);
  if (count == 0) {
    return true;
  }
  return static_cast<bool>(
      in.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(count * sizeof(T))));
}

bool check_all_finite(const std::vector<double>& vec, const char* name) {
  for (size_t i = 0; i < vec.size(); ++i) {
    if (!std::isfinite(vec[i])) {
      std::fprintf(stderr, "ERROR: non-finite value in %s at flat index %zu\n", name, i);
      return false;
    }
  }
  return true;
}

struct ThermalBuffers {
  size_t n = 0;
  size_t t = 0;
  size_t c_rows = 0;
  std::vector<double> ca, cb, cc, cd;
  std::vector<double> a0, b0, c0, eps, ff;
  std::vector<double> ta_in, ta_out;
  std::vector<double> solar, sky, ground;

  std::vector<double> ts_in, ts_out, qs_in, qs_out, qrd, qrdl, rad_j;
  std::vector<int32_t> niters;
  std::vector<uint8_t> conv_in, conv_out;

  void allocate_inputs(size_t n_cells, size_t n_steps, size_t n_coeff_rows) {
    n = n_cells;
    t = n_steps;
    c_rows = n_coeff_rows;
    ca.assign(c_rows * n, 0.0);
    cb.assign(c_rows * n, 0.0);
    cc.assign(c_rows * n, 0.0);
    cd.assign(c_rows * n, 0.0);
    a0.assign(n, 30.0);
    b0.assign(n, 2.0);
    c0.assign(n, -30.0);
    eps.assign(n, 0.9);
    ff.assign(n * n, 0.0);
    ta_in.assign(t, 20.0);
    ta_out.assign(t, 15.0);
    solar.assign(t * n, 100.0);
    sky.assign(t * n, 300.0);
    ground.assign(t * n, 40.0);
  }

  void allocate_outputs(size_t n_cells, size_t n_steps) {
    ts_in.assign(n_steps * n_cells, 0.0);
    ts_out.assign(n_steps * n_cells, 0.0);
    qs_in.assign(n_steps * n_cells, 0.0);
    qs_out.assign(n_steps * n_cells, 0.0);
    qrd.assign(n_steps * n_cells, 0.0);
    qrdl.assign(n_steps * n_cells, 0.0);
    rad_j.assign(n_steps * n_cells, 0.0);
    niters.assign(n_steps, 0);
    conv_in.assign(n_steps, 0);
    conv_out.assign(n_steps, 0);
  }

  void bind(HipatiaThermalInput* in, HipatiaThermalOutput* out, size_t n_coeff, size_t n_roots) {
    in->n_cells = n;
    in->n_steps = t;
    in->n_coeff_rows = c_rows;
    in->n_coeff = n_coeff;
    in->n_roots = n_roots;
    in->max_iterations = 100;
    in->num_threads = 1;
    in->collect_stage_timings = 1;
    in->spatial_threshold = 0;
    in->hc_indoor = 2.0;
    in->hc_outdoor = 20.0;
    in->sigma = 5.67e-8;
    in->rel_tol_pct = 0.05;
    in->coeff_a_ctf_flip = ca.data();
    in->coeff_b_ctf_flip = cb.data();
    in->coeff_c_ctf_flip = cc.data();
    in->coeff_d_ctf_flip = cd.data();
    in->coeff_a0 = a0.data();
    in->coeff_b0 = b0.data();
    in->coeff_c0 = c0.data();
    in->emissivity = eps.data();
    in->view_factor_matrix = ff.data();
    in->indoor_air_temperature = ta_in.data();
    in->outdoor_air_temperature = ta_out.data();
    in->solar_global_irradiance = solar.data();
    in->sky_irradiance_eps = sky.data();
    in->ground_irradiance_eps = ground.data();

    out->surface_temperature_indoor = ts_in.data();
    out->surface_temperature_outdoor = ts_out.data();
    out->surface_heat_flux_indoor = qs_in.data();
    out->surface_heat_flux_outdoor = qs_out.data();
    out->surface_radiant_heat_flux = qrd.data();
    out->surface_long_radiant_heat_flux = qrdl.data();
    out->surface_radiosity = rad_j.data();
    out->number_iterations = niters.data();
    out->convergence_indoor = conv_in.data();
    out->convergence_outdoor = conv_out.data();
  }
};

bool run_abi_guard_tests() {
  std::printf("=== Running Thermal ABI guard tests ===\n");
  if (hipatia_thermal_run(nullptr, nullptr) != -1) {
    std::fprintf(stderr, "ERROR: expected -1 for null pointers\n");
    return false;
  }

  HipatiaThermalInput in{};
  HipatiaThermalOutput out{};
  if (hipatia_thermal_run(&in, &out) != -2) {
    std::fprintf(stderr, "ERROR: expected -2 for zero dimensions\n");
    return false;
  }

  ThermalBuffers buf;
  buf.allocate_inputs(2, 3, 4);
  buf.allocate_outputs(2, 3);
  buf.bind(&in, &out, 3, 4);
  if (hipatia_thermal_run(&in, &out) != -3) {
    std::fprintf(stderr, "ERROR: expected -3 for n_roots > n_coeff\n");
    return false;
  }

  buf.bind(&in, &out, 5, 2);
  if (hipatia_thermal_run(&in, &out) != -3) {
    std::fprintf(stderr, "ERROR: expected -3 for n_coeff > n_coeff_rows\n");
    return false;
  }

  buf.bind(&in, &out, 3, 2);
  in.emissivity = nullptr;
  if (hipatia_thermal_run(&in, &out) != -4) {
    std::fprintf(stderr, "ERROR: expected -4 for null input array\n");
    return false;
  }

  buf.bind(&in, &out, 3, 2);
  out.surface_radiosity = nullptr;
  if (hipatia_thermal_run(&in, &out) != -5) {
    std::fprintf(stderr, "ERROR: expected -5 for null output array\n");
    return false;
  }

  buf.bind(&in, &out, 3, 2);
  in.hc_outdoor = 0.0;
  if (hipatia_thermal_run(&in, &out) != -6) {
    std::fprintf(stderr, "ERROR: expected -6 for hc_outdoor == 0\n");
    return false;
  }

  buf.bind(&in, &out, 3, 2);
  buf.ta_out[1] = std::numeric_limits<double>::quiet_NaN();
  if (hipatia_thermal_run(&in, &out) != -7) {
    std::fprintf(stderr, "ERROR: expected -7 for non-finite input element\n");
    return false;
  }
  buf.ta_out[1] = 15.0;

  // Singular 2x2 cell system: (a0 + hc_i) == 0 and b0 == 0 => detCoeff == 0
  buf.a0[0] = -in.hc_indoor;
  buf.b0[0] = 0.0;
  if (hipatia_thermal_run(&in, &out) != -8) {
    std::fprintf(stderr, "ERROR: expected -8 for singular 2x2 surface balance cell\n");
    return false;
  }
  buf.a0[0] = 30.0;
  buf.b0[0] = 2.0;

  // Singular long-wave matrix F: eps[0]=0, FF[0,0]=1 => 1 + (0 - 1)*1 = 0
  buf.eps[0] = 0.0;
  buf.ff[0] = 1.0;
  if (hipatia_thermal_run(&in, &out) != -10) {
    std::fprintf(stderr, "ERROR: expected -10 for singular long-wave radiosity matrix\n");
    return false;
  }

  std::printf("Thermal ABI guard tests PASSED\n");
  return true;
}

bool run_synthetic_micro_test() {
  std::printf("=== Running Thermal synthetic micro-test (4 cells / 25 steps) ===\n");
  const size_t n = 4;
  const size_t t_steps = 25;
  const size_t c_rows = 6;
  const size_t n_coeff = 5;
  const size_t n_roots = 3;

  ThermalBuffers buf;
  buf.allocate_inputs(n, t_steps, c_rows);
  buf.allocate_outputs(n, t_steps);

  for (size_t j = 0; j < n; ++j) {
    buf.a0[j] = 28.0 + 1.5 * static_cast<double>(j);
    buf.b0[j] = 1.8 + 0.2 * static_cast<double>(j);
    buf.c0[j] = -(27.5 + 1.4 * static_cast<double>(j));
    buf.eps[j] = 0.85 + 0.03 * static_cast<double>(j);
  }

  // Lagged CTF rows stored flipped in [n_coeff - n_roots .. n_coeff - 1]
  for (size_t lag = 0; lag < n_roots; ++lag) {
    const size_t row = (n_coeff - 1) - lag;
    const double decay = 0.12 / static_cast<double>(lag + 1);
    for (size_t j = 0; j < n; ++j) {
      buf.ca[row * n + j] = -decay * 3.0;
      buf.cb[row * n + j] = -decay * 0.6;
      buf.cc[row * n + j] = decay * 2.8;
      buf.cd[row * n + j] = decay * 0.25;
    }
  }

  // Component 1: cells {0, 1} coupled; Component 2: cells {2} and {3} isolated
  buf.ff[0 * n + 1] = 0.28;
  buf.ff[1 * n + 0] = 0.22;

  for (size_t s = 0; s < t_steps; ++s) {
    const double phase = 0.25 * static_cast<double>(s);
    buf.ta_in[s] = 21.0 + 0.8 * std::sin(phase);
    buf.ta_out[s] = 12.0 + 7.5 * std::sin(phase);
    for (size_t j = 0; j < n; ++j) {
      const size_t idx = s * n + j;
      const double solar_base = std::max(0.0, 420.0 * std::sin(phase));
      buf.solar[idx] = solar_base * (0.7 + 0.1 * static_cast<double>(j));
      buf.sky[idx] = (290.0 + 15.0 * std::cos(phase)) * (1.0 - buf.eps[j] * 0.05);
      buf.ground[idx] = (140.0 + 8.0 * std::sin(phase)) * 0.25;
    }
  }

  HipatiaThermalInput in{};
  HipatiaThermalOutput out{};
  buf.bind(&in, &out, n_coeff, n_roots);

  const int rc = hipatia_thermal_run(&in, &out);
  if (rc != 0) {
    std::fprintf(stderr, "ERROR: hipatia_thermal_run failed on synthetic test with rc=%d\n", rc);
    return false;
  }

  if (!check_all_finite(buf.ts_in, "ts_in") || !check_all_finite(buf.ts_out, "ts_out") ||
      !check_all_finite(buf.qs_in, "qs_in") || !check_all_finite(buf.qs_out, "qs_out") ||
      !check_all_finite(buf.qrd, "qrd") || !check_all_finite(buf.qrdl, "qrdl") ||
      !check_all_finite(buf.rad_j, "rad_j")) {
    return false;
  }

  double max_flux_res = 0.0;
  double max_conv_res = 0.0;

  for (size_t s = 0; s < t_steps; ++s) {
    if (buf.conv_in[s] != 1 || buf.conv_out[s] != 1 ||
        buf.niters[s] < 1 || buf.niters[s] > 100) {
      std::fprintf(stderr, "ERROR: synthetic step %zu failed convergence/iterations (%d)\n",
                   s, buf.niters[s]);
      return false;
    }
    for (size_t i = 0; i < n; ++i) {
      const size_t idx = s * n + i;
      double ff_j = 0.0;
      double ff_row_sum = 0.0;
      for (size_t j = 0; j < n; ++j) {
        const double f_ij = buf.ff[i * n + j];
        ff_row_sum += f_ij;
        ff_j += f_ij * buf.rad_j[s * n + j];
      }
      const double expected_qrdl = -(buf.rad_j[idx] * ff_row_sum - ff_j);
      max_flux_res = std::max(max_flux_res, std::abs(buf.qrdl[idx] - expected_qrdl));
      max_flux_res = std::max(max_flux_res, std::abs(buf.qrd[idx] - (buf.solar[idx] + buf.qrdl[idx])));

      const double conv_in_bal = in.hc_indoor * (buf.ta_in[s] - buf.ts_in[idx]) - buf.qs_in[idx];
      const double conv_out_bal = in.hc_outdoor * (buf.ts_out[idx] - buf.ta_out[s]) - buf.qrd[idx] - buf.qs_out[idx];
      max_conv_res = std::max(max_conv_res, std::max(std::abs(conv_in_bal), std::abs(conv_out_bal)));
    }
  }

  if (max_flux_res > 1e-11 || max_conv_res > 1e-11) {
    std::fprintf(stderr,
                 "ERROR: synthetic physics residual exceeded tol: flux=%.3e conv=%.3e\n",
                 max_flux_res, max_conv_res);
    return false;
  }

  // Re-run with tight fixed-point tolerance (1e-13%) so Ts_o^(k) == Ts_o^(k-1) to verify
  // exact long-wave radiosity inversion F * J == Ebs_o(Ts_o) to machine precision.
  in.rel_tol_pct = 1e-13;
  if (hipatia_thermal_run(&in, &out) != 0) {
    std::fprintf(stderr, "ERROR: hipatia_thermal_run failed on tight-tol synthetic test\n");
    return false;
  }
  double max_lw_res = 0.0;
  for (size_t s = 0; s < t_steps; ++s) {
    if (buf.conv_in[s] != 1 || buf.conv_out[s] != 1) {
      std::fprintf(stderr, "ERROR: tight-tol synthetic step %zu failed to converge\n", s);
      return false;
    }
    for (size_t i = 0; i < n; ++i) {
      const size_t idx = s * n + i;
      const double tk = buf.ts_out[idx] + 273.15;
      const double ebs_o = in.sigma * buf.eps[i] * tk * tk * tk * tk + buf.sky[idx] + buf.ground[idx];
      double ff_j = 0.0;
      for (size_t j = 0; j < n; ++j) {
        ff_j += buf.ff[i * n + j] * buf.rad_j[s * n + j];
      }
      const double f_times_j = buf.rad_j[idx] + (buf.eps[i] - 1.0) * ff_j;
      max_lw_res = std::max(max_lw_res, std::abs(f_times_j - ebs_o));
    }
  }
  if (max_lw_res > 1e-11) {
    std::fprintf(stderr, "ERROR: tight-tol synthetic lw_res=%.3e exceeded 1e-11\n", max_lw_res);
    return false;
  }

  std::printf("Synthetic Thermal micro-test PASSED (lw_res=%.3e, flux_res=%.3e, conv_res=%.3e, T_PROC=%.6fs)\n",
              max_lw_res, max_flux_res, max_conv_res, out.proc_time_seconds);

  // Multi-thread (4T) parity tests on both decoupled closed blocks and cross-coupled ring
  for (int coupled_mode = 0; coupled_mode < 2; ++coupled_mode) {
    const size_t n_mc = 16;
    const size_t t_mc = 25;
    ThermalBuffers mbuf;
    mbuf.allocate_inputs(n_mc, t_mc, c_rows);
    mbuf.allocate_outputs(n_mc, t_mc);

    for (size_t j = 0; j < n_mc; ++j) {
      mbuf.a0[j] = 26.0 + 0.5 * static_cast<double>(j);
      mbuf.b0[j] = 1.6 + 0.1 * static_cast<double>(j);
      mbuf.c0[j] = -(25.0 + 0.45 * static_cast<double>(j));
      mbuf.eps[j] = 0.84 + 0.005 * static_cast<double>(j);
    }
    for (size_t lag = 0; lag < n_roots; ++lag) {
      const size_t row = (n_coeff - 1) - lag;
      const double decay = 0.10 / static_cast<double>(lag + 1);
      for (size_t j = 0; j < n_mc; ++j) {
        mbuf.ca[row * n_mc + j] = -decay * 2.5;
        mbuf.cb[row * n_mc + j] = -decay * 0.5;
        mbuf.cc[row * n_mc + j] = decay * 2.4;
        mbuf.cd[row * n_mc + j] = decay * 0.2;
      }
    }
    if (coupled_mode == 0) {
      // 4 disjoint 4-cell blocks (all_slices_closed == true at 4T)
      for (size_t b = 0; b < 4; ++b) {
        const size_t base_c = b * 4;
        for (size_t i = 0; i < 4; ++i) {
          for (size_t j = 0; j < 4; ++j) {
            if (i != j) {
              mbuf.ff[(base_c + i) * n_mc + (base_c + j)] = 0.20;
            }
          }
        }
      }
    } else {
      // Cross-boundary ring coupling across all 16 cells (all_slices_closed == false at 4T)
      for (size_t i = 0; i < n_mc; ++i) {
        const size_t nxt = (i + 1) % n_mc;
        const size_t prv = (i + n_mc - 1) % n_mc;
        mbuf.ff[i * n_mc + nxt] = 0.24;
        mbuf.ff[i * n_mc + prv] = 0.21;
      }
    }
    for (size_t s = 0; s < t_mc; ++s) {
      const double phase = 0.3 * static_cast<double>(s);
      mbuf.ta_in[s] = 20.5 + 0.7 * std::sin(phase);
      mbuf.ta_out[s] = 10.0 + 8.0 * std::sin(phase);
      for (size_t j = 0; j < n_mc; ++j) {
        const size_t idx = s * n_mc + j;
        mbuf.solar[idx] = std::max(0.0, 450.0 * std::sin(phase)) * (0.75 + 0.02 * static_cast<double>(j));
        mbuf.sky[idx] = 285.0 + 12.0 * std::cos(phase);
        mbuf.ground[idx] = 35.0 + 4.0 * std::sin(phase);
      }
    }

    HipatiaThermalInput min1{};
    HipatiaThermalOutput mout1{};
    mbuf.bind(&min1, &mout1, n_coeff, n_roots);
    min1.num_threads = 1;
    min1.spatial_threshold = 1;
    if (hipatia_thermal_run(&min1, &mout1) != 0) {
      std::fprintf(stderr, "ERROR: 1T multi-comp test failed (mode=%d)\n", coupled_mode);
      return false;
    }

    const std::vector<double> r_tsi = mbuf.ts_in;
    const std::vector<double> r_tso = mbuf.ts_out;
    const std::vector<double> r_qsi = mbuf.qs_in;
    const std::vector<double> r_qso = mbuf.qs_out;
    const std::vector<double> r_qrd = mbuf.qrd;
    const std::vector<double> r_qrdl = mbuf.qrdl;
    const std::vector<double> r_j = mbuf.rad_j;
    const std::vector<int32_t> r_nit = mbuf.niters;
    const std::vector<uint8_t> r_ci = mbuf.conv_in;
    const std::vector<uint8_t> r_co = mbuf.conv_out;

    mbuf.allocate_outputs(n_mc, t_mc);
    mbuf.bind(&min1, &mout1, n_coeff, n_roots);
    min1.num_threads = 4;
    min1.spatial_threshold = 1;
    if (hipatia_thermal_run(&min1, &mout1) != 0) {
      std::fprintf(stderr, "ERROR: 4T multi-comp test failed (mode=%d)\n", coupled_mode);
      return false;
    }
    if (mbuf.ts_in != r_tsi || mbuf.ts_out != r_tso || mbuf.qs_in != r_qsi ||
        mbuf.qs_out != r_qso || mbuf.qrd != r_qrd || mbuf.qrdl != r_qrdl ||
        mbuf.rad_j != r_j || mbuf.niters != r_nit || mbuf.conv_in != r_ci ||
        mbuf.conv_out != r_co) {
      std::fprintf(stderr, "ERROR: 4T Thermal diverged from 1T on synthetic mode=%d\n", coupled_mode);
      return false;
    }
  }
  std::printf("Synthetic Thermal 4T OpenMP parity PASSED (closed & cross-coupled)!\n");
  return true;
}

bool check_close_vec(
    const char* name,
    const std::vector<double>& got,
    const std::vector<double>& ref,
    double atol,
    double rtol,
    double* out_max_abs,
    double* out_max_rel) {
  if (got.size() != ref.size()) {
    std::fprintf(stderr, "ERROR: %s size mismatch\n", name);
    return false;
  }
  double max_abs = 0.0;
  double max_rel = 0.0;
  size_t exceed = 0;
  size_t first_idx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) {
      std::fprintf(stderr, "ERROR: %s has non-finite value at %zu\n", name, i);
      return false;
    }
    const double diff = std::abs(got[i] - ref[i]);
    const double rel = (ref[i] != 0.0) ? (diff / std::abs(ref[i])) : (diff != 0.0 ? 1e300 : 0.0);
    max_abs = std::max(max_abs, diff);
    max_rel = std::max(max_rel, rel);
    if (diff > atol + rtol * std::abs(ref[i])) {
      if (exceed == 0) {
        first_idx = i;
      }
      ++exceed;
    }
  }
  *out_max_abs = max_abs;
  *out_max_rel = max_rel;
  if (exceed > 0) {
    std::fprintf(stderr,
                 "ERROR: %s exceed=%zu (first idx=%zu: got=%.12g ref=%.12g max_abs=%.3e)\n",
                 name, exceed, first_idx, got[first_idx], ref[first_idx], max_abs);
    return false;
  }
  return true;
}

bool run_snapshot_test(const std::string& path) {
  std::printf("=== Running Thermal snapshot verification against %s ===\n", path.c_str());
  std::ifstream in_file(path, std::ios::binary);
  if (!in_file.good()) {
    std::fprintf(stderr, "ERROR: cannot open snapshot file %s\n", path.c_str());
    return false;
  }

  ThermalSnapshotHeader hdr{};
  if (!in_file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
    std::fprintf(stderr, "ERROR: failed reading snapshot header\n");
    return false;
  }
  if (hdr.magic != kBinMagic || hdr.version != kBinVersion) {
    std::fprintf(stderr, "ERROR: invalid snapshot magic/version\n");
    return false;
  }

  const size_t n = static_cast<size_t>(hdr.n_cells);
  const size_t t_steps = static_cast<size_t>(hdr.n_steps);
  const size_t c_rows = static_cast<size_t>(hdr.n_coeff_rows);
  const size_t tn = t_steps * n;
  const size_t cn = c_rows * n;
  const size_t nn = n * n;

  ThermalBuffers buf;
  buf.n = n;
  buf.t = t_steps;
  buf.c_rows = c_rows;

  std::vector<double> ref_ts_in, ref_ts_out, ref_qs_in, ref_qs_out, ref_qrd, ref_qrdl, ref_j;
  std::vector<int32_t> ref_niters;
  std::vector<uint8_t> ref_conv_in, ref_conv_out;

  if (!read_vec(in_file, buf.ca, cn) || !read_vec(in_file, buf.cb, cn) ||
      !read_vec(in_file, buf.cc, cn) || !read_vec(in_file, buf.cd, cn) ||
      !read_vec(in_file, buf.a0, n) || !read_vec(in_file, buf.b0, n) ||
      !read_vec(in_file, buf.c0, n) || !read_vec(in_file, buf.eps, n) ||
      !read_vec(in_file, buf.ff, nn) || !read_vec(in_file, buf.ta_in, t_steps) ||
      !read_vec(in_file, buf.ta_out, t_steps) || !read_vec(in_file, buf.solar, tn) ||
      !read_vec(in_file, buf.sky, tn) || !read_vec(in_file, buf.ground, tn) ||
      !read_vec(in_file, ref_ts_in, tn) || !read_vec(in_file, ref_ts_out, tn) ||
      !read_vec(in_file, ref_qs_in, tn) || !read_vec(in_file, ref_qs_out, tn) ||
      !read_vec(in_file, ref_qrd, tn) || !read_vec(in_file, ref_qrdl, tn) ||
      !read_vec(in_file, ref_j, tn) || !read_vec(in_file, ref_niters, t_steps) ||
      !read_vec(in_file, ref_conv_in, t_steps) || !read_vec(in_file, ref_conv_out, t_steps)) {
    std::fprintf(stderr, "ERROR: truncated snapshot payload\n");
    return false;
  }

  buf.allocate_outputs(n, t_steps);
  HipatiaThermalInput c_in{};
  HipatiaThermalOutput c_out{};
  buf.bind(&c_in, &c_out, static_cast<size_t>(hdr.n_coeff), static_cast<size_t>(hdr.n_roots));
  c_in.max_iterations = static_cast<size_t>(hdr.max_iterations);
  c_in.hc_indoor = hdr.hc_indoor;
  c_in.hc_outdoor = hdr.hc_outdoor;
  c_in.sigma = hdr.sigma;
  c_in.rel_tol_pct = hdr.rel_tol_pct;

  const int rc = hipatia_thermal_run(&c_in, &c_out);
  if (rc != 0) {
    std::fprintf(stderr, "ERROR: hipatia_thermal_run failed on snapshot with rc=%d\n", rc);
    return false;
  }

  bool ok = true;
  double max_abs_all = 0.0;
  double max_rel_all = 0.0;
  struct FieldPair {
    const char* name;
    const std::vector<double>& got;
    const std::vector<double>& ref;
  } fields[7] = {
    {"surface_temperature_indoor", buf.ts_in, ref_ts_in},
    {"surface_temperature_outdoor", buf.ts_out, ref_ts_out},
    {"surface_heat_flux_indoor", buf.qs_in, ref_qs_in},
    {"surface_heat_flux_outdoor", buf.qs_out, ref_qs_out},
    {"surface_radiant_heat_flux", buf.qrd, ref_qrd},
    {"surface_long_radiant_heat_flux", buf.qrdl, ref_qrdl},
    {"surface_radiosity", buf.rad_j, ref_j},
  };
  for (const FieldPair& fp : fields) {
    double ma = 0.0, mr = 0.0;
    if (!check_close_vec(fp.name, fp.got, fp.ref, 1e-8, 1e-9, &ma, &mr)) {
      ok = false;
    }
    max_abs_all = std::max(max_abs_all, ma);
    max_rel_all = std::max(max_rel_all, mr);
  }

  int max_iter_diff = 0;
  size_t conv_in_mismatch = 0;
  size_t conv_out_mismatch = 0;
  for (size_t s = 0; s < t_steps; ++s) {
    if (buf.niters[s] < 1 || buf.niters[s] > static_cast<int32_t>(hdr.max_iterations)) {
      std::fprintf(stderr, "ERROR: invalid iteration count %d at step %zu\n", buf.niters[s], s);
      ok = false;
    }
    const int d = std::abs(buf.niters[s] - ref_niters[s]);
    max_iter_diff = std::max(max_iter_diff, d);
    if (d > 1) {
      ok = false;
    }
    if (buf.conv_in[s] != ref_conv_in[s]) {
      ++conv_in_mismatch;
      ok = false;
    }
    if (buf.conv_out[s] != ref_conv_out[s]) {
      ++conv_out_mismatch;
      ok = false;
    }
  }

  std::printf("  Dims: N_th=%zu T=%zu | T_PROC=%.6fs (pre=%.4fs, conv=%.4fs, lw=%.4fs, sb=%.4fs, stop=%.4fs)\n",
              n, t_steps, c_out.proc_time_seconds, c_out.precompute_time_seconds,
              c_out.convolution_time_seconds, c_out.longwave_time_seconds,
              c_out.surface_balance_time_seconds, c_out.convergence_time_seconds);
  std::printf("  Max err across 7 float64 tensors: max_abs=%.3e (tol 1e-8), max_rel=%.3e (tol 1e-9)\n",
              max_abs_all, max_rel_all);
  std::printf("  Iter max diff=%d (tol 1), conv mismatches: in=%zu out=%zu\n",
              max_iter_diff, conv_in_mismatch, conv_out_mismatch);
  if (ok) {
    const std::vector<double> seq_tsi = buf.ts_in;
    const std::vector<double> seq_tso = buf.ts_out;
    const std::vector<double> seq_qsi = buf.qs_in;
    const std::vector<double> seq_qso = buf.qs_out;
    const std::vector<double> seq_qrd = buf.qrd;
    const std::vector<double> seq_qrdl = buf.qrdl;
    const std::vector<double> seq_j = buf.rad_j;
    const std::vector<int32_t> seq_nit = buf.niters;
    const std::vector<uint8_t> seq_ci = buf.conv_in;
    const std::vector<uint8_t> seq_co = buf.conv_out;

    buf.allocate_outputs(n, t_steps);
    buf.bind(&c_in, &c_out, static_cast<size_t>(hdr.n_coeff), static_cast<size_t>(hdr.n_roots));
    c_in.max_iterations = static_cast<size_t>(hdr.max_iterations);
    c_in.hc_indoor = hdr.hc_indoor;
    c_in.hc_outdoor = hdr.hc_outdoor;
    c_in.sigma = hdr.sigma;
    c_in.rel_tol_pct = hdr.rel_tol_pct;
    c_in.num_threads = 4;
    c_in.spatial_threshold = 1;

    const int rc4 = hipatia_thermal_run(&c_in, &c_out);
    if (rc4 != 0) {
      std::fprintf(stderr, "ERROR: 4T snapshot hipatia_thermal_run failed with rc=%d\n", rc4);
      return false;
    }
    if (buf.ts_in != seq_tsi || buf.ts_out != seq_tso || buf.qs_in != seq_qsi ||
        buf.qs_out != seq_qso || buf.qrd != seq_qrd || buf.qrdl != seq_qrdl ||
        buf.rad_j != seq_j || buf.niters != seq_nit || buf.conv_in != seq_ci ||
        buf.conv_out != seq_co) {
      std::fprintf(stderr, "ERROR: 4T snapshot Thermal diverged from 1T output\n");
      return false;
    }
    std::printf("  4T forced OpenMP parity PASSED (exact bit-for-bit FP64 match, T_PROC=%.6fs)\n",
                c_out.proc_time_seconds);
    std::printf("Thermal snapshot verification PASSED!\n");
  }
  return ok;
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
      ".oracle_snapshots/thermal/base_thermal_isotropic_flat.bin",
      ".oracle_snapshots/thermal/base_thermal_anisotropic_flat.bin"
    };
    for (const char* path : defaults) {
      std::ifstream probe(path, std::ios::binary);
      if (probe.good()) {
        bin_paths.emplace_back(path);
      }
    }
  }

  if (bin_paths.empty()) {
    std::printf("No Thermal snapshot binary path provided/found; synthetic test only.\n");
    return 0;
  }

  for (const std::string& p : bin_paths) {
    if (!run_snapshot_test(p)) {
      return 1;
    }
  }
  return 0;
}
