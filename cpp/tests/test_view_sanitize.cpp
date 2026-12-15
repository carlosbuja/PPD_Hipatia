#include "hipatia_view.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kBinMagic = 0x48565731u;  // 'HVW1'
constexpr uint32_t kBinVersion = 1u;

#pragma pack(push, 1)
struct SnapshotHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t n_surfaces;
  uint64_t n_cells;
  uint64_t n_bands;
  uint64_t band_growth;
  uint64_t total_surf_verts;
  uint64_t total_cell_verts;
  uint64_t total_cell_tris;
  uint64_t n_patches;
  double max_distance;
  double dist_tol;
  double vf_limit;
};
#pragma pack(pop)

static_assert(sizeof(SnapshotHeader) == 96, "Unexpected SnapshotHeader byte size");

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

bool run_synthetic_micro_test() {
  std::printf("=== Running internal synthetic micro-test (2 surfaces / 4 cells) ===\n");
  const size_t n_surfaces = 2;
  const size_t n_cells = 4;
  const size_t n_bands = 4;
  const size_t band_growth = 5;
  const size_t n_patches = hipatia_view_patch_count(n_bands, band_growth);
  if (n_patches == 0) {
    std::fprintf(stderr, "ERROR: hipatia_view_patch_count returned 0\n");
    return false;
  }

  // Two parallel vertical facing walls (height 6m, y=0 and y=2):
  // Surface 0 at y = 0, facing +Y (normal = (0, 1, 0), azimuth = 0 rad, zenith = pi/2)
  // Surface 1 at y = 2, facing -Y (normal = (0, -1, 0), azimuth = pi rad, zenith = pi/2)
  const double half_pi = 1.5707963267948966;
  const double pi = 3.14159265358979323846;

  std::vector<double> surf_centroids = {
    2.0, 0.0, 3.0,
    2.0, 2.0, 3.0
  };
  std::vector<double> surf_normals = {
    0.0,  1.0, 0.0,
    0.0, -1.0, 0.0
  };
  std::vector<double> surf_azimuth = {0.0, pi};
  std::vector<double> surf_zenith = {half_pi, half_pi};
  std::vector<size_t> surf_vert_offsets = {0, 4, 8};
  std::vector<double> surf_verts = {
    // Surface 0: x in [0, 4], y = 0, z in [0, 6]
    0.0, 0.0, 0.0,
    4.0, 0.0, 0.0,
    4.0, 0.0, 6.0,
    0.0, 0.0, 6.0,
    // Surface 1: x in [0, 4], y = 2, z in [0, 6]
    4.0, 2.0, 0.0,
    0.0, 2.0, 0.0,
    0.0, 2.0, 6.0,
    4.0, 2.0, 6.0
  };

  std::vector<int32_t> cell_surface = {0, 0, 1, 1};
  std::vector<double> cell_centroids = {
    1.0, 0.0, 3.0,
    3.0, 0.0, 3.0,
    1.0, 2.0, 3.0,
    3.0, 2.0, 3.0
  };
  std::vector<double> cell_normals = {
    0.0,  1.0, 0.0,
    0.0,  1.0, 0.0,
    0.0, -1.0, 0.0,
    0.0, -1.0, 0.0
  };
  std::vector<double> cell_tau = {0.0, 0.0, 0.0, 0.0};
  std::vector<size_t> cell_vert_offsets = {0, 4, 8, 12, 16};
  std::vector<double> cell_verts = {
    // Cell 0 (surf 0, x in [0,2])
    0.0, 0.0, 0.0,  2.0, 0.0, 0.0,  2.0, 0.0, 6.0,  0.0, 0.0, 6.0,
    // Cell 1 (surf 0, x in [2,4])
    2.0, 0.0, 0.0,  4.0, 0.0, 0.0,  4.0, 0.0, 6.0,  2.0, 0.0, 6.0,
    // Cell 2 (surf 1, x in [0,2])
    2.0, 2.0, 0.0,  0.0, 2.0, 0.0,  0.0, 2.0, 6.0,  2.0, 2.0, 6.0,
    // Cell 3 (surf 1, x in [2,4])
    4.0, 2.0, 0.0,  2.0, 2.0, 0.0,  2.0, 2.0, 6.0,  4.0, 2.0, 6.0
  };
  std::vector<size_t> cell_tri_offsets = {0, 2, 4, 6, 8};
  std::vector<double> cell_tris = {
    // Cell 0 tris
    0.0, 0.0, 0.0,  2.0, 0.0, 0.0,  2.0, 0.0, 6.0,
    0.0, 0.0, 0.0,  2.0, 0.0, 6.0,  0.0, 0.0, 6.0,
    // Cell 1 tris
    2.0, 0.0, 0.0,  4.0, 0.0, 0.0,  4.0, 0.0, 6.0,
    2.0, 0.0, 0.0,  4.0, 0.0, 6.0,  2.0, 0.0, 6.0,
    // Cell 2 tris
    2.0, 2.0, 0.0,  0.0, 2.0, 0.0,  0.0, 2.0, 6.0,
    2.0, 2.0, 0.0,  0.0, 2.0, 6.0,  2.0, 2.0, 6.0,
    // Cell 3 tris
    4.0, 2.0, 0.0,  2.0, 2.0, 0.0,  2.0, 2.0, 6.0,
    4.0, 2.0, 0.0,  2.0, 2.0, 6.0,  4.0, 2.0, 6.0
  };

  std::vector<double> patch_data(n_patches * 4);
  std::vector<double> a_all(n_patches * 3);
  std::vector<double> cosine_zenith_patches(n_patches);
  std::vector<uint8_t> is_shared_wall(n_cells);
  std::vector<int32_t> viewed_labels(n_cells * n_patches);
  std::vector<float> transmissivity_patches(n_cells * n_patches);
  std::vector<double> weights_sky_patches((n_patches / 2) * n_cells);
  std::vector<float> view_factors(n_cells * (n_cells + 2));

  HipatiaViewInput in{};
  in.n_surfaces = n_surfaces;
  in.n_cells = n_cells;
  in.n_bands = n_bands;
  in.band_growth = band_growth;
  in.max_distance = 20.0;
  in.dist_tol = 0.2;
  in.vf_limit = 0.0;
  in.verbose = 0;
  in.num_threads = 1;
  in.omp_schedule = HIPATIA_OMP_SCHED_DEFAULT;
  in.omp_chunk_size = 0;
  in.surf_centroids = surf_centroids.data();
  in.surf_normals = surf_normals.data();
  in.surf_azimuth = surf_azimuth.data();
  in.surf_zenith = surf_zenith.data();
  in.surf_vert_offsets = surf_vert_offsets.data();
  in.surf_verts = surf_verts.data();
  in.cell_surface = cell_surface.data();
  in.cell_centroids = cell_centroids.data();
  in.cell_normals = cell_normals.data();
  in.cell_tau = cell_tau.data();
  in.cell_vert_offsets = cell_vert_offsets.data();
  in.cell_verts = cell_verts.data();
  in.cell_tri_offsets = cell_tri_offsets.data();
  in.cell_tris = cell_tris.data();

  HipatiaViewOutput out{};
  out.patch_data = patch_data.data();
  out.a_all = a_all.data();
  out.cosine_zenith_patches = cosine_zenith_patches.data();
  out.is_shared_wall = is_shared_wall.data();
  out.viewed_labels = viewed_labels.data();
  out.transmissivity_patches = transmissivity_patches.data();
  out.weights_sky_patches = weights_sky_patches.data();
  out.view_factors = view_factors.data();

  const int rc = hipatia_view_run(&in, &out);
  if (rc != 0) {
    std::fprintf(stderr, "ERROR: synthetic hipatia_view_run (1T) failed with code %d\n", rc);
    return false;
  }

  // Verify 4-thread OpenMP parity across static, dynamic, and guided schedules
  const std::vector<double> ref1_pd = patch_data;
  const std::vector<double> ref1_aa = a_all;
  const std::vector<double> ref1_cz = cosine_zenith_patches;
  const std::vector<uint8_t> ref1_sw = is_shared_wall;
  const std::vector<int32_t> ref1_lbl = viewed_labels;
  const std::vector<float> ref1_tau = transmissivity_patches;
  const std::vector<double> ref1_ws = weights_sky_patches;
  const std::vector<float> ref1_vf = view_factors;

  const int scheds[3] = {
    HIPATIA_OMP_SCHED_STATIC, HIPATIA_OMP_SCHED_DYNAMIC, HIPATIA_OMP_SCHED_GUIDED
  };
  for (int sc : scheds) {
    in.num_threads = 4;
    in.omp_schedule = sc;
    in.omp_chunk_size = 1;
    std::fill(viewed_labels.begin(), viewed_labels.end(), -99);
    std::fill(view_factors.begin(), view_factors.end(), -1.0f);
    if (hipatia_view_run(&in, &out) != 0) {
      std::fprintf(stderr, "ERROR: synthetic hipatia_view_run (4T sched=%d) failed\n", sc);
      return false;
    }
    if (patch_data != ref1_pd || a_all != ref1_aa || cosine_zenith_patches != ref1_cz ||
        is_shared_wall != ref1_sw || viewed_labels != ref1_lbl ||
        transmissivity_patches != ref1_tau || weights_sky_patches != ref1_ws ||
        view_factors != ref1_vf) {
      std::fprintf(stderr, "ERROR: synthetic 4T sched=%d diverged from 1T baseline\n", sc);
      return false;
    }
  }

  if (!check_all_finite(patch_data, "synth.patch_data") ||
      !check_all_finite(a_all, "synth.a_all") ||
      !check_all_finite(cosine_zenith_patches, "synth.cosine_zenith_patches") ||
      !check_all_finite(transmissivity_patches, "synth.transmissivity_patches") ||
      !check_all_finite(weights_sky_patches, "synth.weights_sky_patches") ||
      !check_all_finite(view_factors, "synth.view_factors")) {
    return false;
  }

  for (size_t c = 0; c < n_cells; ++c) {
    if (is_shared_wall[c] != 0) {
      std::fprintf(stderr, "ERROR: synthetic cell %zu unexpectedly flagged shared_wall\n", c);
      return false;
    }
    bool saw_opposite_wall = false;
    for (size_t p = 0; p < n_patches; ++p) {
      const int32_t lbl = viewed_labels[c * n_patches + p];
      if (lbl < HIPATIA_LABEL_NONE || lbl >= static_cast<int32_t>(n_cells)) {
        std::fprintf(stderr, "ERROR: invalid synthetic label %d at (%zu, %zu)\n", lbl, c, p);
        return false;
      }
      if (lbl >= 0 && cell_surface[lbl] != cell_surface[c]) {
        saw_opposite_wall = true;
      }
      const float tau = transmissivity_patches[c * n_patches + p];
      if (tau < 0.0f || tau > 1.0f) {
        std::fprintf(stderr, "ERROR: invalid synthetic tau %f\n", static_cast<double>(tau));
        return false;
      }
    }
    if (!saw_opposite_wall) {
      std::fprintf(stderr, "ERROR: synthetic cell %zu never hit opposite wall\n", c);
      return false;
    }
  }
  std::printf("Synthetic micro-test PASSED (n_patches=%zu, proc_time=%.6fs)\n",
              n_patches, out.proc_time_seconds);
  return true;
}

bool run_snapshot_test(const std::string& bin_path) {
  std::printf("=== Running snapshot verification against %s ===\n", bin_path.c_str());
  std::ifstream in_file(bin_path, std::ios::binary);
  if (!in_file) {
    std::fprintf(stderr, "ERROR: cannot open snapshot file: %s\n", bin_path.c_str());
    return false;
  }

  SnapshotHeader hdr{};
  if (!in_file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
    std::fprintf(stderr, "ERROR: failed reading snapshot header\n");
    return false;
  }
  if (hdr.magic != kBinMagic || hdr.version != kBinVersion) {
    std::fprintf(stderr, "ERROR: bad snapshot header magic=0x%08x version=%u\n", hdr.magic, hdr.version);
    return false;
  }

  const size_t n_surfaces = static_cast<size_t>(hdr.n_surfaces);
  const size_t n_cells = static_cast<size_t>(hdr.n_cells);
  const size_t n_bands = static_cast<size_t>(hdr.n_bands);
  const size_t band_growth = static_cast<size_t>(hdr.band_growth);
  const size_t total_surf_verts = static_cast<size_t>(hdr.total_surf_verts);
  const size_t total_cell_verts = static_cast<size_t>(hdr.total_cell_verts);
  const size_t total_cell_tris = static_cast<size_t>(hdr.total_cell_tris);
  const size_t n_patches = static_cast<size_t>(hdr.n_patches);

  if (hipatia_view_patch_count(n_bands, band_growth) != n_patches) {
    std::fprintf(stderr, "ERROR: patch count mismatch (got %zu, header %zu)\n",
                 hipatia_view_patch_count(n_bands, band_growth), n_patches);
    return false;
  }

  std::vector<double> surf_centroids, surf_normals, surf_azimuth, surf_zenith, surf_verts;
  std::vector<uint64_t> surf_vert_offsets_u64;
  std::vector<int32_t> cell_surface;
  std::vector<double> cell_centroids, cell_normals, cell_tau, cell_verts, cell_tris;
  std::vector<uint64_t> cell_vert_offsets_u64, cell_tri_offsets_u64;

  std::vector<double> ref_patch_data, ref_a_all, ref_cos_zenith, ref_weights_sky;
  std::vector<uint8_t> ref_is_shared_wall;
  std::vector<int32_t> ref_viewed_labels;
  std::vector<float> ref_transmissivity, ref_view_factors;

  if (!read_vec(in_file, surf_centroids, n_surfaces * 3) ||
      !read_vec(in_file, surf_normals, n_surfaces * 3) ||
      !read_vec(in_file, surf_azimuth, n_surfaces) ||
      !read_vec(in_file, surf_zenith, n_surfaces) ||
      !read_vec(in_file, surf_vert_offsets_u64, n_surfaces + 1) ||
      !read_vec(in_file, surf_verts, total_surf_verts * 3) ||
      !read_vec(in_file, cell_surface, n_cells) ||
      !read_vec(in_file, cell_centroids, n_cells * 3) ||
      !read_vec(in_file, cell_normals, n_cells * 3) ||
      !read_vec(in_file, cell_tau, n_cells) ||
      !read_vec(in_file, cell_vert_offsets_u64, n_cells + 1) ||
      !read_vec(in_file, cell_verts, total_cell_verts * 3) ||
      !read_vec(in_file, cell_tri_offsets_u64, n_cells + 1) ||
      !read_vec(in_file, cell_tris, total_cell_tris * 9) ||
      !read_vec(in_file, ref_patch_data, n_patches * 4) ||
      !read_vec(in_file, ref_a_all, n_patches * 3) ||
      !read_vec(in_file, ref_cos_zenith, n_patches) ||
      !read_vec(in_file, ref_is_shared_wall, n_cells) ||
      !read_vec(in_file, ref_viewed_labels, n_cells * n_patches) ||
      !read_vec(in_file, ref_transmissivity, n_cells * n_patches) ||
      !read_vec(in_file, ref_weights_sky, (n_patches / 2) * n_cells) ||
      !read_vec(in_file, ref_view_factors, n_cells * (n_cells + 2))) {
    std::fprintf(stderr, "ERROR: truncated snapshot binary file\n");
    return false;
  }

  char extra_byte = 0;
  if (in_file.read(&extra_byte, 1)) {
    std::fprintf(stderr, "ERROR: unexpected trailing bytes in snapshot binary file\n");
    return false;
  }

  std::vector<size_t> surf_vert_offsets(surf_vert_offsets_u64.size());
  for (size_t i = 0; i < surf_vert_offsets_u64.size(); ++i) {
    surf_vert_offsets[i] = static_cast<size_t>(surf_vert_offsets_u64[i]);
  }
  std::vector<size_t> cell_vert_offsets(cell_vert_offsets_u64.size());
  for (size_t i = 0; i < cell_vert_offsets_u64.size(); ++i) {
    cell_vert_offsets[i] = static_cast<size_t>(cell_vert_offsets_u64[i]);
  }
  std::vector<size_t> cell_tri_offsets(cell_tri_offsets_u64.size());
  for (size_t i = 0; i < cell_tri_offsets_u64.size(); ++i) {
    cell_tri_offsets[i] = static_cast<size_t>(cell_tri_offsets_u64[i]);
  }

  std::vector<double> patch_data(n_patches * 4);
  std::vector<double> a_all(n_patches * 3);
  std::vector<double> cos_zenith(n_patches);
  std::vector<uint8_t> is_shared_wall(n_cells);
  std::vector<int32_t> viewed_labels(n_cells * n_patches);
  std::vector<float> transmissivity(n_cells * n_patches);
  std::vector<double> weights_sky((n_patches / 2) * n_cells);
  std::vector<float> view_factors(n_cells * (n_cells + 2));

  HipatiaViewInput in{};
  in.n_surfaces = n_surfaces;
  in.n_cells = n_cells;
  in.n_bands = n_bands;
  in.band_growth = band_growth;
  in.max_distance = hdr.max_distance;
  in.dist_tol = hdr.dist_tol;
  in.vf_limit = hdr.vf_limit;
  in.verbose = 0;
  in.num_threads = 1;
  in.omp_schedule = HIPATIA_OMP_SCHED_DEFAULT;
  in.omp_chunk_size = 0;
  in.surf_centroids = surf_centroids.data();
  in.surf_normals = surf_normals.data();
  in.surf_azimuth = surf_azimuth.data();
  in.surf_zenith = surf_zenith.data();
  in.surf_vert_offsets = surf_vert_offsets.data();
  in.surf_verts = surf_verts.data();
  in.cell_surface = cell_surface.data();
  in.cell_centroids = cell_centroids.data();
  in.cell_normals = cell_normals.data();
  in.cell_tau = cell_tau.data();
  in.cell_vert_offsets = cell_vert_offsets.data();
  in.cell_verts = cell_verts.data();
  in.cell_tri_offsets = cell_tri_offsets.data();
  in.cell_tris = cell_tris.data();

  HipatiaViewOutput out{};
  out.patch_data = patch_data.data();
  out.a_all = a_all.data();
  out.cosine_zenith_patches = cos_zenith.data();
  out.is_shared_wall = is_shared_wall.data();
  out.viewed_labels = viewed_labels.data();
  out.transmissivity_patches = transmissivity.data();
  out.weights_sky_patches = weights_sky.data();
  out.view_factors = view_factors.data();

  const int rc = hipatia_view_run(&in, &out);
  if (rc != 0) {
    std::fprintf(stderr, "ERROR: hipatia_view_run returned %d\n", rc);
    return false;
  }

  bool ok = true;
  ok = check_all_finite(patch_data, "patch_data") && ok;
  ok = check_all_finite(a_all, "a_all") && ok;
  ok = check_all_finite(cos_zenith, "cosine_zenith_patches") && ok;
  ok = check_all_finite(transmissivity, "transmissivity_patches") && ok;
  ok = check_all_finite(weights_sky, "weights_sky_patches") && ok;
  ok = check_all_finite(view_factors, "view_factors") && ok;

  size_t sw_mismatches = 0;
  size_t sw_first = 0;
  for (size_t c = 0; c < n_cells; ++c) {
    if (is_shared_wall[c] != ref_is_shared_wall[c]) {
      if (sw_mismatches == 0) {
        sw_first = c;
      }
      ++sw_mismatches;
    }
  }
  if (sw_mismatches > 0) {
    std::fprintf(stderr, "ERROR: is_shared_wall mismatches=%zu (first at cell=%zu: got=%u ref=%u)\n",
                 sw_mismatches, sw_first, is_shared_wall[sw_first], ref_is_shared_wall[sw_first]);
    ok = false;
  }

  size_t lbl_mismatches = 0;
  size_t lbl_first_c = 0;
  size_t lbl_first_p = 0;
  for (size_t c = 0; c < n_cells; ++c) {
    for (size_t p = 0; p < n_patches; ++p) {
      const size_t idx = c * n_patches + p;
      if (viewed_labels[idx] != ref_viewed_labels[idx]) {
        if (lbl_mismatches == 0) {
          lbl_first_c = c;
          lbl_first_p = p;
        }
        ++lbl_mismatches;
      }
    }
  }
  if (lbl_mismatches > 0) {
    const size_t idx = lbl_first_c * n_patches + lbl_first_p;
    std::fprintf(stderr, "ERROR: viewed_labels mismatches=%zu (first at (%zu, %zu): got=%d ref=%d)\n",
                 lbl_mismatches, lbl_first_c, lbl_first_p,
                 viewed_labels[idx], ref_viewed_labels[idx]);
    ok = false;
  }

  auto max_abs_err = [](const auto& a, const auto& b, size_t& max_idx) -> double {
    double m = 0.0;
    max_idx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double e = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
      if (e > m) {
        m = e;
        max_idx = i;
      }
    }
    return m;
  };

  size_t idx_pd = 0, idx_aa = 0, idx_cz = 0, idx_ws = 0, idx_tr = 0, idx_vf = 0;
  const double err_pd = max_abs_err(patch_data, ref_patch_data, idx_pd);
  const double err_aa = max_abs_err(a_all, ref_a_all, idx_aa);
  const double err_cz = max_abs_err(cos_zenith, ref_cos_zenith, idx_cz);
  const double err_ws = max_abs_err(weights_sky, ref_weights_sky, idx_ws);
  const double err_tr = max_abs_err(transmissivity, ref_transmissivity, idx_tr);
  const double err_vf = max_abs_err(view_factors, ref_view_factors, idx_vf);

  if (err_pd > 1e-8) { std::fprintf(stderr, "ERROR: patch_data err=%.3e > 1e-8\n", err_pd); ok = false; }
  if (err_aa > 1e-8) { std::fprintf(stderr, "ERROR: a_all err=%.3e > 1e-8\n", err_aa); ok = false; }
  if (err_cz > 1e-8) { std::fprintf(stderr, "ERROR: cosine_zenith_patches err=%.3e > 1e-8\n", err_cz); ok = false; }
  if (err_ws > 1e-8) { std::fprintf(stderr, "ERROR: weights_sky_patches err=%.3e > 1e-8\n", err_ws); ok = false; }
  if (err_tr > 1e-6) { std::fprintf(stderr, "ERROR: transmissivity_patches err=%.3e > 1e-6\n", err_tr); ok = false; }
  if (err_vf > 1e-4) { std::fprintf(stderr, "ERROR: view_factors err=%.3e > 1e-4\n", err_vf); ok = false; }

  std::printf("Dims: S=%zu N=%zu P=%zu | T_PROC=%.6fs\n", n_surfaces, n_cells, n_patches, out.proc_time_seconds);
  std::printf("Exact checks: is_shared_wall_mismatches=%zu, viewed_labels_mismatches=%zu\n",
              sw_mismatches, lbl_mismatches);
  std::printf("Max abs errors:\n");
  std::printf("  patch_data:             %.3e (tol 1e-8, idx=%zu)\n", err_pd, idx_pd);
  std::printf("  a_all:                  %.3e (tol 1e-8, idx=%zu)\n", err_aa, idx_aa);
  std::printf("  cosine_zenith_patches:  %.3e (tol 1e-8, idx=%zu)\n", err_cz, idx_cz);
  std::printf("  weights_sky_patches:    %.3e (tol 1e-8, idx=%zu)\n", err_ws, idx_ws);
  std::printf("  transmissivity_patches: %.3e (tol 1e-6, idx=%zu)\n", err_tr, idx_tr);
  std::printf("  view_factors:           %.3e (tol 1e-4, idx=%zu)\n", err_vf, idx_vf);

  if (ok) {
    const std::vector<double> seq_pd = patch_data;
    const std::vector<double> seq_aa = a_all;
    const std::vector<double> seq_cz = cos_zenith;
    const std::vector<uint8_t> seq_sw = is_shared_wall;
    const std::vector<int32_t> seq_lbl = viewed_labels;
    const std::vector<float> seq_tau = transmissivity;
    const std::vector<double> seq_ws = weights_sky;
    const std::vector<float> seq_vf = view_factors;

    const int scheds[3] = {
      HIPATIA_OMP_SCHED_STATIC, HIPATIA_OMP_SCHED_DYNAMIC, HIPATIA_OMP_SCHED_GUIDED
    };
    const int chunks[3] = {0, 4, 2};
    for (int i = 0; i < 3; ++i) {
      in.num_threads = 4;
      in.omp_schedule = scheds[i];
      in.omp_chunk_size = chunks[i];
      std::fill(viewed_labels.begin(), viewed_labels.end(), -99);
      std::fill(view_factors.begin(), view_factors.end(), -1.0f);
      const int rc4 = hipatia_view_run(&in, &out);
      if (rc4 != 0) {
        std::fprintf(stderr, "ERROR: 4T snapshot hipatia_view_run(sched=%d) returned %d\n", scheds[i], rc4);
        return false;
      }
      if (patch_data != seq_pd || a_all != seq_aa || cos_zenith != seq_cz ||
          is_shared_wall != seq_sw || viewed_labels != seq_lbl ||
          transmissivity != seq_tau || weights_sky != seq_ws || view_factors != seq_vf) {
        std::fprintf(stderr, "ERROR: 4T snapshot sched=%d diverged from 1T output\n", scheds[i]);
        return false;
      }
      std::printf("  4T OpenMP parity PASSED (sched=%d, chunk=%d, T_PROC=%.6fs)\n",
                  scheds[i], chunks[i], out.proc_time_seconds);
    }
    std::printf("Snapshot verification PASSED!\n");
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (!run_synthetic_micro_test()) {
    return 1;
  }

  std::string bin_path;
  if (argc >= 2 && argv[1] != nullptr && std::strlen(argv[1]) > 0) {
    bin_path = argv[1];
  } else {
    const std::string default_path = ".oracle_snapshots/view/base_view_flat.bin";
    std::ifstream probe(default_path, std::ios::binary);
    if (probe.good()) {
      bin_path = default_path;
    }
  }

  if (!bin_path.empty()) {
    if (!run_snapshot_test(bin_path)) {
      return 1;
    }
  } else {
    std::printf("No snapshot binary path provided/found; synthetic test only.\n");
  }
  return 0;
}
