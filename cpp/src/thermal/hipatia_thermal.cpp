#include "hipatia_thermal.h"
#include "hipatia_flat_types.h"
#include "../common/omp_utils.h"

#define FORCE_OPENBLAS_COMPLEX_STRUCT
#define LAPACK_COMPLEX_STRUCTURE
#include <cblas.h>
#include <lapacke.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

extern "C" void openblas_set_num_threads(int num_threads) __attribute__((weak));

namespace {

constexpr size_t kMaxExplicitInvCompSize = 1024;
constexpr size_t kDefaultThermalSpatialThreshold = 256;
constexpr size_t kMinThermalCellsPerThreadAuto = 64;
constexpr int kAutoSmtCheckMinMaxThreads = 8;
constexpr int kAutoSmtMinCap = 4;
constexpr double kKelvinOffset = 273.15;
constexpr double kRelErrFloor = 1e-10;
constexpr double kPercentScale = 100.0;

struct alignas(64) ThermalThreadFlags {
  uint8_t out_ok = 1;
  uint8_t in_ok = 1;
};
static_assert(sizeof(ThermalThreadFlags) == 64, "Cache-line isolation required");

inline bool mul_overflow_size_t(size_t a, size_t b, size_t* out) {
  if (a == 0 || b == 0) {
    *out = 0;
    return false;
  }
  if (a > std::numeric_limits<size_t>::max() / b) {
    return true;
  }
  *out = a * b;
  return false;
}

inline bool all_finite(const double* ptr, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(ptr[i])) {
      return false;
    }
  }
  return true;
}

inline bool all_finite_omp(const double* ptr, size_t count, int n_threads) {
  if (n_threads <= 1 || count < 16384) {
    return all_finite(ptr, count);
  }
  int bad = 0;
#pragma omp parallel for num_threads(n_threads) schedule(static) reduction(+:bad)
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(ptr[i])) {
      bad = 1;
    }
  }
  return bad == 0;
}

int validate_thermal_contract(const HipatiaThermalInput* in,
                              const HipatiaThermalOutput* out,
                              int check_threads) {
  if (in == nullptr || out == nullptr) {
    return -1;
  }
  if (in->n_cells == 0 || in->n_steps == 0 || in->n_coeff_rows == 0 || in->max_iterations == 0) {
    return -2;
  }
  if (in->n_coeff > in->n_coeff_rows || in->n_roots > in->n_coeff) {
    return -3;
  }
  if (in->coeff_a_ctf_flip == nullptr || in->coeff_b_ctf_flip == nullptr ||
      in->coeff_c_ctf_flip == nullptr || in->coeff_d_ctf_flip == nullptr ||
      in->coeff_a0 == nullptr || in->coeff_b0 == nullptr || in->coeff_c0 == nullptr ||
      in->emissivity == nullptr || in->view_factor_matrix == nullptr ||
      in->indoor_air_temperature == nullptr || in->outdoor_air_temperature == nullptr ||
      in->solar_global_irradiance == nullptr || in->sky_irradiance_eps == nullptr ||
      in->ground_irradiance_eps == nullptr) {
    return -4;
  }
  if (out->surface_temperature_indoor == nullptr || out->surface_temperature_outdoor == nullptr ||
      out->surface_heat_flux_indoor == nullptr || out->surface_heat_flux_outdoor == nullptr ||
      out->surface_radiant_heat_flux == nullptr || out->surface_long_radiant_heat_flux == nullptr ||
      out->surface_radiosity == nullptr || out->number_iterations == nullptr ||
      out->convergence_indoor == nullptr || out->convergence_outdoor == nullptr) {
    return -5;
  }
  if (!std::isfinite(in->hc_indoor) || !std::isfinite(in->hc_outdoor) ||
      !std::isfinite(in->sigma) || !std::isfinite(in->rel_tol_pct) ||
      in->hc_outdoor == 0.0 || in->sigma <= 0.0 || in->rel_tol_pct <= 0.0) {
    return -6;
  }

  size_t n_sq = 0;
  size_t tn = 0;
  size_t cn = 0;
  if (mul_overflow_size_t(in->n_cells, in->n_cells, &n_sq) ||
      mul_overflow_size_t(in->n_steps, in->n_cells, &tn) ||
      mul_overflow_size_t(in->n_coeff_rows, in->n_cells, &cn)) {
    return -9;
  }
  if (in->n_cells > static_cast<size_t>(std::numeric_limits<lapack_int>::max()) ||
      in->max_iterations > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return -9;
  }

  const size_t n = in->n_cells;
  const size_t t = in->n_steps;
  if (!all_finite(in->coeff_a0, n) || !all_finite(in->coeff_b0, n) ||
      !all_finite(in->coeff_c0, n) || !all_finite(in->emissivity, n) ||
      !all_finite_omp(in->view_factor_matrix, n_sq, check_threads) ||
      !all_finite_omp(in->coeff_a_ctf_flip, cn, check_threads) ||
      !all_finite_omp(in->coeff_b_ctf_flip, cn, check_threads) ||
      !all_finite_omp(in->coeff_c_ctf_flip, cn, check_threads) ||
      !all_finite_omp(in->coeff_d_ctf_flip, cn, check_threads) ||
      !all_finite(in->indoor_air_temperature, t) || !all_finite(in->outdoor_air_temperature, t) ||
      !all_finite_omp(in->solar_global_irradiance, tn, check_threads) ||
      !all_finite_omp(in->sky_irradiance_eps, tn, check_threads) ||
      !all_finite_omp(in->ground_irradiance_eps, tn, check_threads)) {
    return -7;
  }
  return 0;
}

struct LuComponent {
  std::vector<size_t> verts;
  std::vector<double> f_col;
  std::vector<lapack_int> ipiv;
};

struct LongWaveSolver {
  size_t n = 0;
  std::vector<size_t> ff_row_offsets;
  std::vector<uint32_t> ff_cols;
  std::vector<double> ff_vals;
  std::vector<double> ff_row_sums;

  std::vector<size_t> inv_row_offsets;
  std::vector<uint32_t> inv_cols;
  std::vector<double> inv_vals;

  std::vector<size_t> cell_comp_id;
  std::vector<size_t> comp_min;
  std::vector<size_t> comp_max;

  std::vector<LuComponent> lu_components;
  std::vector<double> lu_rhs_scratch;
};

int build_long_wave_solver(
    size_t n,
    const double* ff_dense,
    const double* emissivity,
    int n_threads,
    LongWaveSolver* solver) {
  solver->n = n;
  solver->ff_row_offsets.assign(n + 1, 0);
  solver->ff_row_sums.assign(n, 0.0);
  solver->cell_comp_id.assign(n, 0);
  solver->comp_min.clear();
  solver->comp_max.clear();

  std::vector<size_t> adj_deg(n, 0);
  size_t total_ff_nnz = 0;
  for (size_t i = 0; i < n; ++i) {
    const double* row = ff_dense + i * n;
    double rsum = 0.0;
    size_t row_nnz = 0;
    for (size_t j = 0; j < n; ++j) {
      const double v = row[j];
      rsum += v;
      if (v != 0.0) {
        ++row_nnz;
        if (i != j) {
          ++adj_deg[i];
          ++adj_deg[j];
        }
      }
    }
    solver->ff_row_sums[i] = rsum;
    total_ff_nnz += row_nnz;
    solver->ff_row_offsets[i + 1] = total_ff_nnz;
  }

  solver->ff_cols.resize(total_ff_nnz);
  solver->ff_vals.resize(total_ff_nnz);

  std::vector<size_t> adj_offsets(n + 1, 0);
  for (size_t i = 0; i < n; ++i) {
    adj_offsets[i + 1] = adj_offsets[i] + adj_deg[i];
  }
  std::vector<size_t> adj_cols(adj_offsets[n]);
  std::vector<size_t> adj_cursor(adj_offsets.begin(), adj_offsets.begin() + static_cast<ptrdiff_t>(n));

  size_t ff_write = 0;
  for (size_t i = 0; i < n; ++i) {
    const double* row = ff_dense + i * n;
    for (size_t j = 0; j < n; ++j) {
      const double v = row[j];
      if (v != 0.0) {
        solver->ff_cols[ff_write] = static_cast<uint32_t>(j);
        solver->ff_vals[ff_write] = v;
        ++ff_write;
        if (i != j) {
          adj_cols[adj_cursor[i]++] = j;
          adj_cols[adj_cursor[j]++] = i;
        }
      }
    }
  }

  std::vector<uint8_t> visited(n, 0);
  std::vector<size_t> bfs_queue;
  std::vector<size_t> comp_verts;
  std::vector<std::vector<size_t>> multi_comps;

  std::vector<std::vector<uint32_t>> row_inv_cols(n);
  std::vector<std::vector<double>> row_inv_vals(n);

  for (size_t start = 0; start < n; ++start) {
    if (visited[start]) {
      continue;
    }
    visited[start] = 1;
    bfs_queue.clear();
    comp_verts.clear();
    bfs_queue.push_back(start);
    size_t head = 0;
    while (head < bfs_queue.size()) {
      const size_t u = bfs_queue[head++];
      comp_verts.push_back(u);
      const size_t e_begin = adj_offsets[u];
      const size_t e_end = adj_offsets[u + 1];
      for (size_t e = e_begin; e < e_end; ++e) {
        const size_t v = adj_cols[e];
        if (!visited[v]) {
          visited[v] = 1;
          bfs_queue.push_back(v);
        }
      }
    }

    const size_t cid = solver->comp_min.size();
    size_t mn = n;
    size_t mx = 0;
    for (size_t u : comp_verts) {
      solver->cell_comp_id[u] = cid;
      if (u < mn) {
        mn = u;
      }
      if (u > mx) {
        mx = u;
      }
    }
    solver->comp_min.push_back(mn);
    solver->comp_max.push_back(mx);

    const size_t m = comp_verts.size();
    if (m == 1) {
      const size_t u = comp_verts[0];
      const double diag_ff = ff_dense[u * n + u];
      const double f_uu = 1.0 + (emissivity[u] - 1.0) * diag_ff;
      if (!std::isfinite(f_uu) || f_uu == 0.0) {
        return -10;
      }
      row_inv_cols[u].push_back(static_cast<uint32_t>(u));
      row_inv_vals[u].push_back(1.0 / f_uu);
    } else {
      std::sort(comp_verts.begin(), comp_verts.end());
      multi_comps.push_back(comp_verts);
    }
  }

  const size_t n_multi = multi_comps.size();
  std::vector<LuComponent> lu_slots(n_multi);
  std::vector<uint8_t> has_lu(n_multi, 0);
  int comp_err = 0;

#pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_multi > 1)
  {
    std::vector<int32_t> global_to_local(n, -1);
    std::vector<double> f_col_scratch;
    std::vector<lapack_int> ipiv_scratch;

#pragma omp for schedule(dynamic, 1) reduction(+:comp_err)
    for (size_t idx = 0; idx < n_multi; ++idx) {
      const std::vector<size_t>& verts = multi_comps[idx];
      const size_t m = verts.size();
      for (size_t p = 0; p < m; ++p) {
        global_to_local[verts[p]] = static_cast<int32_t>(p);
      }

      f_col_scratch.assign(m * m, 0.0);
      for (size_t p = 0; p < m; ++p) {
        f_col_scratch[p * m + p] = 1.0;
        const size_t row_idx = verts[p];
        const double scale = emissivity[row_idx] - 1.0;
        const size_t k_begin = solver->ff_row_offsets[row_idx];
        const size_t k_end = solver->ff_row_offsets[row_idx + 1];
        for (size_t k = k_begin; k < k_end; ++k) {
          const int32_t q = global_to_local[solver->ff_cols[k]];
          if (q >= 0) {
            f_col_scratch[static_cast<size_t>(q) * m + p] += scale * solver->ff_vals[k];
          }
        }
      }

      for (size_t p = 0; p < m; ++p) {
        global_to_local[verts[p]] = -1;
      }

      const lapack_int m_lap = static_cast<lapack_int>(m);
      ipiv_scratch.resize(m);
      const lapack_int trf_info = LAPACKE_dgetrf(
          LAPACK_COL_MAJOR, m_lap, m_lap, f_col_scratch.data(), m_lap, ipiv_scratch.data());
      if (trf_info != 0) {
        comp_err = 1;
        continue;
      }

      if (m <= kMaxExplicitInvCompSize) {
        const lapack_int tri_info = LAPACKE_dgetri(
            LAPACK_COL_MAJOR, m_lap, f_col_scratch.data(), m_lap, ipiv_scratch.data());
        if (tri_info != 0) {
          comp_err = 1;
          continue;
        }
        bool finite_ok = true;
        for (size_t p = 0; p < m; ++p) {
          const size_t r = verts[p];
          row_inv_cols[r].reserve(m);
          row_inv_vals[r].reserve(m);
          for (size_t q = 0; q < m; ++q) {
            const double inv_val = f_col_scratch[q * m + p];
            if (!std::isfinite(inv_val)) {
              finite_ok = false;
              break;
            }
            if (inv_val != 0.0) {
              row_inv_cols[r].push_back(static_cast<uint32_t>(verts[q]));
              row_inv_vals[r].push_back(inv_val);
            }
          }
          if (!finite_ok) {
            break;
          }
        }
        if (!finite_ok) {
          comp_err = 1;
        }
      } else {
        lu_slots[idx].verts = verts;
        lu_slots[idx].f_col = std::move(f_col_scratch);
        lu_slots[idx].ipiv = std::move(ipiv_scratch);
        has_lu[idx] = 1;
      }
    }
  }

  if (comp_err != 0) {
    return -10;
  }

  size_t max_lu_comp_size = 0;
  for (size_t idx = 0; idx < n_multi; ++idx) {
    if (has_lu[idx]) {
      max_lu_comp_size = std::max(max_lu_comp_size, lu_slots[idx].verts.size());
      solver->lu_components.push_back(std::move(lu_slots[idx]));
    }
  }

  solver->inv_row_offsets.assign(n + 1, 0);
  size_t total_inv_nnz = 0;
  for (size_t i = 0; i < n; ++i) {
    total_inv_nnz += row_inv_cols[i].size();
    solver->inv_row_offsets[i + 1] = total_inv_nnz;
  }
  solver->inv_cols.resize(total_inv_nnz);
  solver->inv_vals.resize(total_inv_nnz);
  size_t inv_write = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t cnt = row_inv_cols[i].size();
    for (size_t k = 0; k < cnt; ++k) {
      solver->inv_cols[inv_write] = row_inv_cols[i][k];
      solver->inv_vals[inv_write] = row_inv_vals[i][k];
      ++inv_write;
    }
  }
  solver->lu_rhs_scratch.resize(max_lu_comp_size);
  return 0;
}

struct ThermalPartition {
  size_t active_threads = 1;
  bool all_slices_closed = false;
  std::vector<size_t> cuts;
};

ThermalPartition build_spatial_partition(
    size_t n,
    int req_threads,
    size_t n_roots,
    const LongWaveSolver& lw_solver) {
  ThermalPartition part;
  const size_t active_threads = std::min(static_cast<size_t>(std::max(1, req_threads)), n);
  part.active_threads = active_threads;
  part.cuts.assign(active_threads + 1, 0);
  part.cuts[active_threads] = n;
  if (active_threads <= 1) {
    part.all_slices_closed = lw_solver.lu_components.empty();
    return part;
  }

  std::vector<size_t> pref_w(n + 1, 0);
  for (size_t i = 0; i < n; ++i) {
    const size_t inv_nnz = lw_solver.inv_row_offsets[i + 1] - lw_solver.inv_row_offsets[i];
    const size_t ff_nnz = lw_solver.ff_row_offsets[i + 1] - lw_solver.ff_row_offsets[i];
    pref_w[i + 1] = pref_w[i] + 4 + inv_nnz + ff_nnz + n_roots;
  }
  const size_t total_w = pref_w[n];
  const double ideal_w = static_cast<double>(total_w) / static_cast<double>(active_threads);

  for (size_t t = 1; t < active_threads; ++t) {
    const size_t target = (total_w * t) / active_threads;
    const size_t min_cut = part.cuts[t - 1] + 1;
    const size_t max_cut = n - (active_threads - t);
    auto it = std::lower_bound(pref_w.begin() + static_cast<ptrdiff_t>(min_cut),
                               pref_w.begin() + static_cast<ptrdiff_t>(max_cut + 1),
                               target);
    size_t c = static_cast<size_t>(it - pref_w.begin());
    if (c > min_cut && c <= max_cut) {
      const size_t d_hi = (pref_w[c] >= target) ? (pref_w[c] - target) : (target - pref_w[c]);
      const size_t d_lo = (target >= pref_w[c - 1]) ? (target - pref_w[c - 1]) : (pref_w[c - 1] - target);
      if (d_lo < d_hi) {
        --c;
      }
    }
    part.cuts[t] = std::clamp(c, min_cut, max_cut);
  }

  if (!lw_solver.lu_components.empty()) {
    return part;
  }

  std::vector<size_t> closed_cuts;
  size_t prefix_max = 0;
  for (size_t i = 0; i + 1 < n; ++i) {
    const size_t cm = lw_solver.comp_max[lw_solver.cell_comp_id[i]];
    if (cm > prefix_max) {
      prefix_max = cm;
    }
    if (prefix_max <= i) {
      closed_cuts.push_back(i + 1);
    }
  }
  if (closed_cuts.size() + 1 < active_threads) {
    return part;
  }

  std::vector<size_t> snapped(active_threads + 1, 0);
  snapped[active_threads] = n;
  bool snap_ok = true;
  for (size_t t = 1; t < active_threads; ++t) {
    const double target_d = ideal_w * static_cast<double>(t);
    const size_t min_cut = snapped[t - 1] + 1;
    const size_t max_cut = n - (active_threads - t);
    auto it = std::lower_bound(closed_cuts.begin(), closed_cuts.end(), part.cuts[t]);
    size_t best_c = 0;
    double best_err = std::numeric_limits<double>::infinity();
    if (it != closed_cuts.end() && *it >= min_cut && *it <= max_cut) {
      best_c = *it;
      best_err = std::abs(static_cast<double>(pref_w[best_c]) - target_d);
    }
    if (it != closed_cuts.begin()) {
      const size_t prev_c = *(it - 1);
      if (prev_c >= min_cut && prev_c <= max_cut) {
        const double err = std::abs(static_cast<double>(pref_w[prev_c]) - target_d);
        if (err < best_err) {
          best_c = prev_c;
          best_err = err;
        }
      }
    }
    if (best_c == 0) {
      snap_ok = false;
      break;
    }
    snapped[t] = best_c;
  }

  if (!snap_ok) {
    return part;
  }

  size_t max_slice_w = 0;
  for (size_t t = 0; t < active_threads; ++t) {
    const size_t sw = pref_w[snapped[t + 1]] - pref_w[snapped[t]];
    if (sw > max_slice_w) {
      max_slice_w = sw;
    }
  }
  if (static_cast<double>(max_slice_w) > 1.25 * ideal_w) {
    return part;
  }

  for (size_t t = 0; t < active_threads; ++t) {
    const size_t jb = snapped[t];
    const size_t je = snapped[t + 1];
    for (size_t i = jb; i < je; ++i) {
      for (size_t k = lw_solver.inv_row_offsets[i]; k < lw_solver.inv_row_offsets[i + 1]; ++k) {
        const size_t col = static_cast<size_t>(lw_solver.inv_cols[k]);
        if (col < jb || col >= je) {
          return part;
        }
      }
      for (size_t k = lw_solver.ff_row_offsets[i]; k < lw_solver.ff_row_offsets[i + 1]; ++k) {
        const size_t col = static_cast<size_t>(lw_solver.ff_cols[k]);
        if (col < jb || col >= je) {
          return part;
        }
      }
    }
  }

  part.cuts = std::move(snapped);
  part.all_slices_closed = true;
  return part;
}

}  // namespace

int hipatia_thermal_run(const HipatiaThermalInput* in, HipatiaThermalOutput* out) {
  if (in == nullptr || out == nullptr) {
    return -1;
  }
  // In auto mode (num_threads == 0), cap concurrency by spatial grain and
  // avoid SMT oversaturation across the annual global convergence barriers.
  int req_threads = 1;
  if (in->num_threads == 0) {
    const int omp_max = hipatia_detail::resolve_omp_threads(0);
    const size_t max_by_grain =
        std::max<size_t>(size_t{1}, in->n_cells / kMinThermalCellsPerThreadAuto);
    int auto_threads = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(omp_max), max_by_grain));
    if (std::getenv("OMP_NUM_THREADS") == nullptr && omp_max >= kAutoSmtCheckMinMaxThreads) {
      const int phys_cores = hipatia_detail::detect_physical_cores(omp_max);
      const int phys_cap = std::max(kAutoSmtMinCap, phys_cores);
      auto_threads = std::min(auto_threads, phys_cap);
    }
    req_threads = auto_threads;
  } else {
    req_threads = hipatia_detail::resolve_omp_threads(in->num_threads);
  }
  const size_t eff_threshold =
      (in->spatial_threshold > 0) ? in->spatial_threshold : kDefaultThermalSpatialThreshold;
  const bool use_omp = (req_threads > 1) && (in->n_cells >= eff_threshold);
  const int contract_rc = validate_thermal_contract(in, out, use_omp ? req_threads : 1);
  if (contract_rc != 0) {
    return contract_rc;
  }

  if (openblas_set_num_threads != nullptr) {
    openblas_set_num_threads(1);
  }

  using clock = std::chrono::steady_clock;
  const auto t_proc_start = clock::now();

  out->proc_time_seconds = 0.0;
  out->precompute_time_seconds = 0.0;
  out->convolution_time_seconds = 0.0;
  out->longwave_time_seconds = 0.0;
  out->surface_balance_time_seconds = 0.0;
  out->convergence_time_seconds = 0.0;

  const size_t n = in->n_cells;
  const size_t t_steps = in->n_steps;
  const size_t n_coeff = in->n_coeff;
  const size_t n_roots = in->n_roots;
  const size_t max_iters = in->max_iterations;
  const double hc_i = in->hc_indoor;
  const double hc_o = in->hc_outdoor;
  const double sigma = in->sigma;
  const double rel_tol_pct = in->rel_tol_pct;
  const bool track_stages = (in->collect_stage_timings != 0);

  // Precompute 2x2 cell system invariants and validate non-zero determinant
  std::vector<double> sb_A(n);
  std::vector<double> sb_B(n);
  std::vector<double> sb_C(n);
  std::vector<double> sb_D(n);
  std::vector<double> sb_inv_det(n);
  for (size_t j = 0; j < n; ++j) {
    const double a0 = in->coeff_a0[j];
    const double b0 = in->coeff_b0[j];
    const double c0 = in->coeff_c0[j];
    const double A = c0 - hc_o;
    const double B = b0;
    const double C = -B;
    const double D = a0 + hc_i;
    const double det = D * A + B * B;
    if (!std::isfinite(det) || det == 0.0) {
      return -8;
    }
    sb_A[j] = A;
    sb_B[j] = B;
    sb_C[j] = C;
    sb_D[j] = D;
    sb_inv_det[j] = 1.0 / det;
  }

  const auto t_pre_start = track_stages ? clock::now() : clock::time_point{};
  LongWaveSolver lw_solver;
  const int lw_rc = build_long_wave_solver(
      n, in->view_factor_matrix, in->emissivity, use_omp ? req_threads : 1, &lw_solver);
  if (lw_rc != 0) {
    return lw_rc;
  }
  if (track_stages) {
    out->precompute_time_seconds =
        std::chrono::duration<double>(clock::now() - t_pre_start).count();
  }

  // Reusable per-step / per-iteration scratch buffers (no allocations inside annual loop)
  std::vector<double> h_i(n, 0.0);
  std::vector<double> h_o(n, 0.0);
  std::vector<double> ea(n, 0.0);
  std::vector<double> eb_o(n, 0.0);
  std::vector<double> ed_i(n, 0.0);
  std::vector<double> eb_i(n, 0.0);
  std::vector<double> ec(n, 0.0);
  std::vector<double> ed_o(n, 0.0);
  std::vector<double> old_out_iter(n, 0.0);
  std::vector<double> old_in_iter(n, 0.0);
  std::vector<double> ebs_o(n, 0.0);

  const double* __restrict__ a0_ptr = in->coeff_a0;
  const double* __restrict__ b0_ptr = in->coeff_b0;
  const double* __restrict__ c0_ptr = in->coeff_c0;
  const double* __restrict__ eps_ptr = in->emissivity;
  const double* __restrict__ sb_A_ptr = sb_A.data();
  const double* __restrict__ sb_B_ptr = sb_B.data();
  const double* __restrict__ sb_C_ptr = sb_C.data();
  const double* __restrict__ sb_D_ptr = sb_D.data();
  const double* __restrict__ sb_inv_det_ptr = sb_inv_det.data();

  double* __restrict__ h_i_ptr = h_i.data();
  double* __restrict__ h_o_ptr = h_o.data();
  double* __restrict__ ea_ptr = ea.data();
  double* __restrict__ eb_o_ptr = eb_o.data();
  double* __restrict__ ed_i_ptr = ed_i.data();
  double* __restrict__ eb_i_ptr = eb_i.data();
  double* __restrict__ ec_ptr = ec.data();
  double* __restrict__ ed_o_ptr = ed_o.data();
  double* __restrict__ old_out_ptr = old_out_iter.data();
  double* __restrict__ old_in_ptr = old_in_iter.data();
  double* __restrict__ ebs_o_ptr = ebs_o.data();

  const size_t* __restrict__ inv_off_ptr = lw_solver.inv_row_offsets.data();
  const uint32_t* __restrict__ inv_col_ptr = lw_solver.inv_cols.data();
  const double* __restrict__ inv_val_ptr = lw_solver.inv_vals.data();
  const size_t* __restrict__ ff_off_ptr = lw_solver.ff_row_offsets.data();
  const uint32_t* __restrict__ ff_col_ptr = lw_solver.ff_cols.data();
  const double* __restrict__ ff_val_ptr = lw_solver.ff_vals.data();
  const double* __restrict__ ff_rsum_ptr = lw_solver.ff_row_sums.data();

  const double t_out_init = in->outdoor_air_temperature[0];
  const double t_in_init = in->indoor_air_temperature[0];

  double conv_acc_s = 0.0;
  double lw_acc_s = 0.0;
  double sb_acc_s = 0.0;
  double stop_acc_s = 0.0;
  bool all_outputs_finite = true;
  int lu_runtime_err = 0;

  if (!use_omp) {
    for (size_t step = 0; step < t_steps; ++step) {
      // 1) CTF historical convolution over min(step, n_roots) previous hours
      const auto t_conv0 = track_stages ? clock::now() : clock::time_point{};
      const size_t h = (step < n_roots) ? step : n_roots;
      if (h == 0) {
        std::fill(h_i.begin(), h_i.end(), 0.0);
        std::fill(h_o.begin(), h_o.end(), 0.0);
      } else {
        std::fill(ea.begin(), ea.end(), 0.0);
        std::fill(eb_o.begin(), eb_o.end(), 0.0);
        std::fill(ed_i.begin(), ed_i.end(), 0.0);
        std::fill(eb_i.begin(), eb_i.end(), 0.0);
        std::fill(ec.begin(), ec.end(), 0.0);
        std::fill(ed_o.begin(), ed_o.end(), 0.0);

        const size_t c_base = n_coeff - h;
        const size_t t_base = step - h;
        for (size_t k = 0; k < h; ++k) {
          const size_t c_off = (c_base + k) * n;
          const size_t t_off = (t_base + k) * n;
          const double* __restrict__ ca = in->coeff_a_ctf_flip + c_off;
          const double* __restrict__ cb = in->coeff_b_ctf_flip + c_off;
          const double* __restrict__ cc = in->coeff_c_ctf_flip + c_off;
          const double* __restrict__ cd = in->coeff_d_ctf_flip + c_off;

          const double* __restrict__ tsi_prev = out->surface_temperature_indoor + t_off;
          const double* __restrict__ tso_prev = out->surface_temperature_outdoor + t_off;
          const double* __restrict__ qsi_prev = out->surface_heat_flux_indoor + t_off;
          const double* __restrict__ qso_prev = out->surface_heat_flux_outdoor + t_off;

          for (size_t j = 0; j < n; ++j) {
            const double tsi_val = tsi_prev[j];
            const double tso_val = tso_prev[j];
            const double cb_val = cb[j];
            const double cd_val = cd[j];
            ea_ptr[j] += ca[j] * tsi_val;
            eb_o_ptr[j] += cb_val * tso_val;
            ed_i_ptr[j] += cd_val * qsi_prev[j];
            eb_i_ptr[j] += cb_val * tsi_val;
            ec_ptr[j] += cc[j] * tso_val;
            ed_o_ptr[j] += cd_val * qso_prev[j];
          }
        }
        for (size_t j = 0; j < n; ++j) {
          h_i_ptr[j] = (ea_ptr[j] - eb_o_ptr[j]) - ed_i_ptr[j];
          h_o_ptr[j] = (eb_i_ptr[j] + ec_ptr[j]) - ed_o_ptr[j];
        }
      }
      if (track_stages) {
        conv_acc_s += std::chrono::duration<double>(clock::now() - t_conv0).count();
      }

      // Row slices for current step
      const size_t row_off = step * n;
      double* __restrict__ ts_i_row = out->surface_temperature_indoor + row_off;
      double* __restrict__ ts_o_row = out->surface_temperature_outdoor + row_off;
      double* __restrict__ qs_i_row = out->surface_heat_flux_indoor + row_off;
      double* __restrict__ qs_o_row = out->surface_heat_flux_outdoor + row_off;
      double* __restrict__ qrd_row = out->surface_radiant_heat_flux + row_off;
      double* __restrict__ qrdl_row = out->surface_long_radiant_heat_flux + row_off;
      double* __restrict__ j_row = out->surface_radiosity + row_off;

      const double* __restrict__ solar_row = in->solar_global_irradiance + row_off;
      const double* __restrict__ sky_row = in->sky_irradiance_eps + row_off;
      const double* __restrict__ ground_row = in->ground_irradiance_eps + row_off;
      const double tinf_i = in->indoor_air_temperature[step];
      const double tinf_o = in->outdoor_air_temperature[step];

      // 2) Linear predictor for initial surface temperature guesses
      if (step == 0) {
        for (size_t j = 0; j < n; ++j) {
          ts_o_row[j] = t_out_init;
          old_out_ptr[j] = t_out_init;
          ts_i_row[j] = t_in_init;
          old_in_ptr[j] = t_in_init;
        }
      } else if (step == 1) {
        const double* __restrict__ tso_m1 = out->surface_temperature_outdoor;
        const double* __restrict__ tsi_m1 = out->surface_temperature_indoor;
        for (size_t j = 0; j < n; ++j) {
          const double po = 2.0 * tso_m1[j] - t_out_init;
          const double pi = 2.0 * tsi_m1[j] - t_in_init;
          ts_o_row[j] = po;
          old_out_ptr[j] = po;
          ts_i_row[j] = pi;
          old_in_ptr[j] = pi;
        }
      } else {
        const double* __restrict__ tso_m1 = out->surface_temperature_outdoor + (step - 1) * n;
        const double* __restrict__ tso_m2 = out->surface_temperature_outdoor + (step - 2) * n;
        const double* __restrict__ tsi_m1 = out->surface_temperature_indoor + (step - 1) * n;
        const double* __restrict__ tsi_m2 = out->surface_temperature_indoor + (step - 2) * n;
        for (size_t j = 0; j < n; ++j) {
          const double po = 2.0 * tso_m1[j] - tso_m2[j];
          const double pi = 2.0 * tsi_m1[j] - tsi_m2[j];
          ts_o_row[j] = po;
          old_out_ptr[j] = po;
          ts_i_row[j] = pi;
          old_in_ptr[j] = pi;
        }
      }

      // 3) Fixed-point iteration per step
      bool converged_step = false;
      bool all_out_ok = false;
      bool all_in_ok = false;

      for (size_t iter = 0; iter < max_iters; ++iter) {
        out->number_iterations[step] = static_cast<int32_t>(iter + 1);

        // 3a) Long-wave radiosity and incoming long-wave net heat flux
        const auto t_lw0 = track_stages ? clock::now() : clock::time_point{};
        for (size_t j = 0; j < n; ++j) {
          const double tk = ts_o_row[j] + kKelvinOffset;
          const double tk2 = tk * tk;
          ebs_o_ptr[j] = sigma * eps_ptr[j] * (tk2 * tk2) + sky_row[j] + ground_row[j];
        }

        for (size_t i = 0; i < n; ++i) {
          const size_t k_begin = inv_off_ptr[i];
          const size_t k_end = inv_off_ptr[i + 1];
          if (k_begin < k_end) {
            double sum = 0.0;
            for (size_t k = k_begin; k < k_end; ++k) {
              sum += inv_val_ptr[k] * ebs_o_ptr[inv_col_ptr[k]];
            }
            j_row[i] = sum;
          }
        }

        for (const LuComponent& comp : lw_solver.lu_components) {
          const size_t m = comp.verts.size();
          for (size_t p = 0; p < m; ++p) {
            lw_solver.lu_rhs_scratch[p] = ebs_o_ptr[comp.verts[p]];
          }
          const lapack_int m_lap = static_cast<lapack_int>(m);
          const lapack_int rc = LAPACKE_dgetrs(
              LAPACK_COL_MAJOR,
              'N',
              m_lap,
              1,
              comp.f_col.data(),
              m_lap,
              comp.ipiv.data(),
              lw_solver.lu_rhs_scratch.data(),
              m_lap);
          if (rc != 0) {
            return -10;
          }
          for (size_t p = 0; p < m; ++p) {
            j_row[comp.verts[p]] = lw_solver.lu_rhs_scratch[p];
          }
        }

        for (size_t i = 0; i < n; ++i) {
          double ff_dot_j = 0.0;
          const size_t k_begin = ff_off_ptr[i];
          const size_t k_end = ff_off_ptr[i + 1];
          for (size_t k = k_begin; k < k_end; ++k) {
            ff_dot_j += ff_val_ptr[k] * j_row[ff_col_ptr[k]];
          }
          const double outgoing = j_row[i] * ff_rsum_ptr[i] - ff_dot_j;
          const double qrdl = (outgoing == 0.0) ? 0.0 : -outgoing;
          qrdl_row[i] = qrdl;
          qrd_row[i] = solar_row[i] + qrdl;
        }
        if (track_stages) {
          lw_acc_s += std::chrono::duration<double>(clock::now() - t_lw0).count();
        }

        // 3b) Convective-radiative surface balance and CTF conduction (N independent 2x2 systems)
        const auto t_sb0 = track_stages ? clock::now() : clock::time_point{};
        for (size_t j = 0; j < n; ++j) {
          const double tcr_o = tinf_o + qrd_row[j] / hc_o;
          const double E = hc_i * tinf_i - h_i_ptr[j];
          const double F_rhs = -hc_o * tcr_o - h_o_ptr[j];
          const double inv_det = sb_inv_det_ptr[j];
          const double tsi = inv_det * (sb_A_ptr[j] * E + sb_B_ptr[j] * F_rhs);
          const double tso = inv_det * (sb_C_ptr[j] * E + sb_D_ptr[j] * F_rhs);
          ts_i_row[j] = tsi;
          ts_o_row[j] = tso;
          qs_i_row[j] = a0_ptr[j] * tsi - b0_ptr[j] * tso + h_i_ptr[j];
          qs_o_row[j] = b0_ptr[j] * tsi + c0_ptr[j] * tso + h_o_ptr[j];
        }
        if (track_stages) {
          sb_acc_s += std::chrono::duration<double>(clock::now() - t_sb0).count();
        }

        // 3c) Simultaneous relative convergence criterion across all N cells
        const auto t_stop0 = track_stages ? clock::now() : clock::time_point{};
        all_out_ok = true;
        all_in_ok = true;
        for (size_t j = 0; j < n; ++j) {
          const double tso = ts_o_row[j];
          const double tsi = ts_i_row[j];
          const double denom_o = std::max(std::abs(tso), kRelErrFloor);
          const double denom_i = std::max(std::abs(tsi), kRelErrFloor);
          const double err_o = std::abs(tso / denom_o - old_out_ptr[j] / denom_o) * kPercentScale;
          const double err_i = std::abs(tsi / denom_i - old_in_ptr[j] / denom_i) * kPercentScale;
          if (!(err_o < rel_tol_pct)) {
            all_out_ok = false;
          }
          if (!(err_i < rel_tol_pct)) {
            all_in_ok = false;
          }
        }
        if (all_out_ok && all_in_ok) {
          out->convergence_outdoor[step] = 1;
          out->convergence_indoor[step] = 1;
          converged_step = true;
          if (track_stages) {
            stop_acc_s += std::chrono::duration<double>(clock::now() - t_stop0).count();
          }
          break;
        }
        for (size_t j = 0; j < n; ++j) {
          old_out_ptr[j] = ts_o_row[j];
          old_in_ptr[j] = ts_i_row[j];
        }
        if (track_stages) {
          stop_acc_s += std::chrono::duration<double>(clock::now() - t_stop0).count();
        }
      }

      if (!converged_step) {
        out->convergence_outdoor[step] = all_out_ok ? 1 : 0;
        out->convergence_indoor[step] = all_in_ok ? 1 : 0;
      }

      for (size_t j = 0; j < n; ++j) {
        if (!std::isfinite(ts_i_row[j]) || !std::isfinite(ts_o_row[j]) ||
            !std::isfinite(qs_i_row[j]) || !std::isfinite(qs_o_row[j]) ||
            !std::isfinite(qrd_row[j]) || !std::isfinite(qrdl_row[j]) ||
            !std::isfinite(j_row[j])) {
          all_outputs_finite = false;
        }
      }
    }
  } else {
    const ThermalPartition part = build_spatial_partition(n, req_threads, n_roots, lw_solver);
    const size_t n_thr = part.active_threads;
    const bool closed_slices = part.all_slices_closed;
    std::vector<ThermalThreadFlags> sync_flags(2 * n_thr);
    std::vector<uint8_t> finite_flags(n_thr, 1);

#pragma omp parallel num_threads(static_cast<int>(n_thr))
    {
#ifdef _OPENMP
      const size_t tid = static_cast<size_t>(omp_get_thread_num());
#else
      const size_t tid = 0;
#endif
      const size_t jb = part.cuts[tid];
      const size_t je = part.cuts[tid + 1];
      size_t sync_gen = 0;
      bool local_finite = true;

      for (size_t step = 0; step < t_steps; ++step) {
        const auto t_conv0 = (track_stages && tid == 0) ? clock::now() : clock::time_point{};
        const size_t h = (step < n_roots) ? step : n_roots;
        if (h == 0) {
          for (size_t j = jb; j < je; ++j) {
            h_i_ptr[j] = 0.0;
            h_o_ptr[j] = 0.0;
          }
        } else {
          for (size_t j = jb; j < je; ++j) {
            ea_ptr[j] = 0.0;
            eb_o_ptr[j] = 0.0;
            ed_i_ptr[j] = 0.0;
            eb_i_ptr[j] = 0.0;
            ec_ptr[j] = 0.0;
            ed_o_ptr[j] = 0.0;
          }

          const size_t c_base = n_coeff - h;
          const size_t t_base = step - h;
          for (size_t k = 0; k < h; ++k) {
            const size_t c_off = (c_base + k) * n;
            const size_t t_off = (t_base + k) * n;
            const double* __restrict__ ca = in->coeff_a_ctf_flip + c_off;
            const double* __restrict__ cb = in->coeff_b_ctf_flip + c_off;
            const double* __restrict__ cc = in->coeff_c_ctf_flip + c_off;
            const double* __restrict__ cd = in->coeff_d_ctf_flip + c_off;

            const double* __restrict__ tsi_prev = out->surface_temperature_indoor + t_off;
            const double* __restrict__ tso_prev = out->surface_temperature_outdoor + t_off;
            const double* __restrict__ qsi_prev = out->surface_heat_flux_indoor + t_off;
            const double* __restrict__ qso_prev = out->surface_heat_flux_outdoor + t_off;

            for (size_t j = jb; j < je; ++j) {
              const double tsi_val = tsi_prev[j];
              const double tso_val = tso_prev[j];
              const double cb_val = cb[j];
              const double cd_val = cd[j];
              ea_ptr[j] += ca[j] * tsi_val;
              eb_o_ptr[j] += cb_val * tso_val;
              ed_i_ptr[j] += cd_val * qsi_prev[j];
              eb_i_ptr[j] += cb_val * tsi_val;
              ec_ptr[j] += cc[j] * tso_val;
              ed_o_ptr[j] += cd_val * qso_prev[j];
            }
          }
          for (size_t j = jb; j < je; ++j) {
            h_i_ptr[j] = (ea_ptr[j] - eb_o_ptr[j]) - ed_i_ptr[j];
            h_o_ptr[j] = (eb_i_ptr[j] + ec_ptr[j]) - ed_o_ptr[j];
          }
        }
        if (track_stages && tid == 0) {
          conv_acc_s += std::chrono::duration<double>(clock::now() - t_conv0).count();
        }

        const size_t row_off = step * n;
        double* __restrict__ ts_i_row = out->surface_temperature_indoor + row_off;
        double* __restrict__ ts_o_row = out->surface_temperature_outdoor + row_off;
        double* __restrict__ qs_i_row = out->surface_heat_flux_indoor + row_off;
        double* __restrict__ qs_o_row = out->surface_heat_flux_outdoor + row_off;
        double* __restrict__ qrd_row = out->surface_radiant_heat_flux + row_off;
        double* __restrict__ qrdl_row = out->surface_long_radiant_heat_flux + row_off;
        double* __restrict__ j_row = out->surface_radiosity + row_off;

        const double* __restrict__ solar_row = in->solar_global_irradiance + row_off;
        const double* __restrict__ sky_row = in->sky_irradiance_eps + row_off;
        const double* __restrict__ ground_row = in->ground_irradiance_eps + row_off;
        const double tinf_i = in->indoor_air_temperature[step];
        const double tinf_o = in->outdoor_air_temperature[step];

        if (step == 0) {
          for (size_t j = jb; j < je; ++j) {
            ts_o_row[j] = t_out_init;
            old_out_ptr[j] = t_out_init;
            ts_i_row[j] = t_in_init;
            old_in_ptr[j] = t_in_init;
          }
        } else if (step == 1) {
          const double* __restrict__ tso_m1 = out->surface_temperature_outdoor;
          const double* __restrict__ tsi_m1 = out->surface_temperature_indoor;
          for (size_t j = jb; j < je; ++j) {
            const double po = 2.0 * tso_m1[j] - t_out_init;
            const double pi = 2.0 * tsi_m1[j] - t_in_init;
            ts_o_row[j] = po;
            old_out_ptr[j] = po;
            ts_i_row[j] = pi;
            old_in_ptr[j] = pi;
          }
        } else {
          const double* __restrict__ tso_m1 = out->surface_temperature_outdoor + (step - 1) * n;
          const double* __restrict__ tso_m2 = out->surface_temperature_outdoor + (step - 2) * n;
          const double* __restrict__ tsi_m1 = out->surface_temperature_indoor + (step - 1) * n;
          const double* __restrict__ tsi_m2 = out->surface_temperature_indoor + (step - 2) * n;
          for (size_t j = jb; j < je; ++j) {
            const double po = 2.0 * tso_m1[j] - tso_m2[j];
            const double pi = 2.0 * tsi_m1[j] - tsi_m2[j];
            ts_o_row[j] = po;
            old_out_ptr[j] = po;
            ts_i_row[j] = pi;
            old_in_ptr[j] = pi;
          }
        }

        bool step_aborted = false;
        for (size_t iter = 0; iter < max_iters; ++iter) {
          const auto t_lw0 = (track_stages && tid == 0) ? clock::now() : clock::time_point{};
          for (size_t j = jb; j < je; ++j) {
            const double tk = ts_o_row[j] + kKelvinOffset;
            const double tk2 = tk * tk;
            ebs_o_ptr[j] = sigma * eps_ptr[j] * (tk2 * tk2) + sky_row[j] + ground_row[j];
          }

          if (!closed_slices) {
#pragma omp barrier
          }

          for (size_t i = jb; i < je; ++i) {
            const size_t k_begin = inv_off_ptr[i];
            const size_t k_end = inv_off_ptr[i + 1];
            if (k_begin < k_end) {
              double sum = 0.0;
              for (size_t k = k_begin; k < k_end; ++k) {
                sum += inv_val_ptr[k] * ebs_o_ptr[inv_col_ptr[k]];
              }
              j_row[i] = sum;
            }
          }

          if (!lw_solver.lu_components.empty()) {
#pragma omp single
            {
              for (const LuComponent& comp : lw_solver.lu_components) {
                const size_t m = comp.verts.size();
                for (size_t p = 0; p < m; ++p) {
                  lw_solver.lu_rhs_scratch[p] = ebs_o_ptr[comp.verts[p]];
                }
                const lapack_int m_lap = static_cast<lapack_int>(m);
                const lapack_int rc = LAPACKE_dgetrs(
                    LAPACK_COL_MAJOR,
                    'N',
                    m_lap,
                    1,
                    comp.f_col.data(),
                    m_lap,
                    comp.ipiv.data(),
                    lw_solver.lu_rhs_scratch.data(),
                    m_lap);
                if (rc == 0) {
                  for (size_t p = 0; p < m; ++p) {
                    j_row[comp.verts[p]] = lw_solver.lu_rhs_scratch[p];
                  }
                } else {
                  lu_runtime_err = 1;
                }
              }
            }
            if (lu_runtime_err != 0) {
              step_aborted = true;
              break;
            }
          } else if (!closed_slices) {
#pragma omp barrier
          }

          for (size_t i = jb; i < je; ++i) {
            double ff_dot_j = 0.0;
            const size_t k_begin = ff_off_ptr[i];
            const size_t k_end = ff_off_ptr[i + 1];
            for (size_t k = k_begin; k < k_end; ++k) {
              ff_dot_j += ff_val_ptr[k] * j_row[ff_col_ptr[k]];
            }
            const double outgoing = j_row[i] * ff_rsum_ptr[i] - ff_dot_j;
            const double qrdl = (outgoing == 0.0) ? 0.0 : -outgoing;
            qrdl_row[i] = qrdl;
            qrd_row[i] = solar_row[i] + qrdl;
          }
          if (track_stages && tid == 0) {
            lw_acc_s += std::chrono::duration<double>(clock::now() - t_lw0).count();
          }

          const auto t_sb0 = (track_stages && tid == 0) ? clock::now() : clock::time_point{};
          for (size_t j = jb; j < je; ++j) {
            const double tcr_o = tinf_o + qrd_row[j] / hc_o;
            const double E = hc_i * tinf_i - h_i_ptr[j];
            const double F_rhs = -hc_o * tcr_o - h_o_ptr[j];
            const double inv_det = sb_inv_det_ptr[j];
            const double tsi = inv_det * (sb_A_ptr[j] * E + sb_B_ptr[j] * F_rhs);
            const double tso = inv_det * (sb_C_ptr[j] * E + sb_D_ptr[j] * F_rhs);
            ts_i_row[j] = tsi;
            ts_o_row[j] = tso;
            qs_i_row[j] = a0_ptr[j] * tsi - b0_ptr[j] * tso + h_i_ptr[j];
            qs_o_row[j] = b0_ptr[j] * tsi + c0_ptr[j] * tso + h_o_ptr[j];
          }
          if (track_stages && tid == 0) {
            sb_acc_s += std::chrono::duration<double>(clock::now() - t_sb0).count();
          }

          const auto t_stop0 = (track_stages && tid == 0) ? clock::now() : clock::time_point{};
          uint8_t loc_out_ok = 1;
          uint8_t loc_in_ok = 1;
          for (size_t j = jb; j < je; ++j) {
            const double tso = ts_o_row[j];
            const double tsi = ts_i_row[j];
            const double denom_o = std::max(std::abs(tso), kRelErrFloor);
            const double denom_i = std::max(std::abs(tsi), kRelErrFloor);
            const double err_o = std::abs(tso / denom_o - old_out_ptr[j] / denom_o) * kPercentScale;
            const double err_i = std::abs(tsi / denom_i - old_in_ptr[j] / denom_i) * kPercentScale;
            if (!(err_o < rel_tol_pct)) {
              loc_out_ok = 0;
            }
            if (!(err_i < rel_tol_pct)) {
              loc_in_ok = 0;
            }
            old_out_ptr[j] = tso;
            old_in_ptr[j] = tsi;
          }
          ThermalThreadFlags* gen_flags = sync_flags.data() + sync_gen * n_thr;
          gen_flags[tid].out_ok = loc_out_ok;
          gen_flags[tid].in_ok = loc_in_ok;

#pragma omp barrier
          uint8_t g_out_ok = 1;
          uint8_t g_in_ok = 1;
          for (size_t t_id = 0; t_id < n_thr; ++t_id) {
            g_out_ok &= gen_flags[t_id].out_ok;
            g_in_ok &= gen_flags[t_id].in_ok;
          }
          sync_gen ^= 1;

          const bool converged = (g_out_ok != 0) && (g_in_ok != 0);
          const bool last_iter = (iter + 1 == max_iters);
          if (converged || last_iter) {
            if (tid == 0) {
              out->number_iterations[step] = static_cast<int32_t>(iter + 1);
              out->convergence_outdoor[step] = g_out_ok;
              out->convergence_indoor[step] = g_in_ok;
            }
            for (size_t j = jb; j < je; ++j) {
              if (!std::isfinite(ts_i_row[j]) || !std::isfinite(ts_o_row[j]) ||
                  !std::isfinite(qs_i_row[j]) || !std::isfinite(qs_o_row[j]) ||
                  !std::isfinite(qrd_row[j]) || !std::isfinite(qrdl_row[j]) ||
                  !std::isfinite(j_row[j])) {
                local_finite = false;
              }
            }
            if (track_stages && tid == 0) {
              stop_acc_s += std::chrono::duration<double>(clock::now() - t_stop0).count();
            }
            break;
          }
          if (track_stages && tid == 0) {
            stop_acc_s += std::chrono::duration<double>(clock::now() - t_stop0).count();
          }
        }
        if (step_aborted) {
          break;
        }
      }
      finite_flags[tid] = local_finite ? 1 : 0;
    }

    if (lu_runtime_err != 0) {
      return -10;
    }
    for (size_t t_id = 0; t_id < n_thr; ++t_id) {
      if (finite_flags[t_id] == 0) {
        all_outputs_finite = false;
      }
    }
  }

  if (!all_outputs_finite) {
    return -11;
  }

  if (track_stages) {
    out->convolution_time_seconds = conv_acc_s;
    out->longwave_time_seconds = lw_acc_s;
    out->surface_balance_time_seconds = sb_acc_s;
    out->convergence_time_seconds = stop_acc_s;
  }
  out->proc_time_seconds = std::chrono::duration<double>(clock::now() - t_proc_start).count();
  return 0;
}

extern "C" {

int hipatia_omp_max_threads(void) {
  return hipatia_detail::resolve_omp_threads(0);
}

int hipatia_detect_physical_cores(void) {
  return hipatia_detail::detect_physical_cores(hipatia_detail::resolve_omp_threads(0));
}

}  // extern "C"
