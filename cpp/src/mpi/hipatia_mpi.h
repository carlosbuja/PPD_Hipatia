#pragma once

#include "../../include/hipatia_mpi.h"

#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hipatia_mpi {

struct MpiViewRadCache {
  bool valid = false;
  size_t n_cells = 0;
  size_t n_patches = 0;
  size_t c_start = 0;
  size_t c_end = 0;
  std::vector<double> patch_data;            /* n_patches * 4 */
  std::vector<double> a_all;                 /* n_patches * 3 */
  std::vector<float> transmissivity_local;   /* (c_end - c_start) * n_patches */
  std::vector<float> view_factors;           /* n_cells * (n_cells + 2) */

  void clear() {
    valid = false;
    n_cells = 0;
    n_patches = 0;
    c_start = 0;
    c_end = 0;
    std::vector<double>().swap(patch_data);
    std::vector<double>().swap(a_all);
    std::vector<float>().swap(transmissivity_local);
    std::vector<float>().swap(view_factors);
  }

  void release_transmissivity() {
    std::vector<float>().swap(transmissivity_local);
  }

  void release_view_factors() {
    std::vector<float>().swap(view_factors);
  }
};

struct VrCommContext {
  MPI_Comm comm = MPI_COMM_NULL;
  int world_rank = 0;
  int world_size = 1;
  int vr_rank = 0;
  int vr_size = 1;
  bool need_free = false;
};

int ensure_init(int* out_world_rank = nullptr,
                int* out_world_size = nullptr,
                int* out_local_rank = nullptr,
                int* out_local_size = nullptr);

int acquire_vr_comm(int strategy, VrCommContext& ctx);
void release_vr_comm(VrCommContext& ctx);

MpiViewRadCache& view_rad_cache();

int resolve_safe_omp_threads(int requested);

inline void partition_range(size_t total, int rank, int size, size_t& begin, size_t& end) {
  const size_t r = static_cast<size_t>(rank);
  const size_t s = static_cast<size_t>(size);
  begin = (total * r) / s;
  end = (total * (r + 1)) / s;
}

int mpi_bcast_bytes(void* buf, size_t total_bytes, int root, MPI_Comm comm, double& comm_s);

int mpi_gatherv_bytes(const void* send_buf,
                      size_t send_bytes,
                      void* recv_buf,
                      const std::vector<size_t>& all_counts_bytes,
                      int root,
                      MPI_Comm comm,
                      double& comm_s);

int mpi_allgatherv_bytes(const void* send_buf,
                         size_t send_bytes,
                         void* recv_buf,
                         const std::vector<size_t>& all_counts_bytes,
                         MPI_Comm comm,
                         double& comm_s);

int mpi_alltoallv_f64(const double* send_buf,
                      const std::vector<size_t>& send_counts,
                      double* recv_buf,
                      const std::vector<size_t>& recv_counts,
                      MPI_Comm comm,
                      double& comm_s);

int mpi_alltoallv_f32(const float* send_buf,
                      const std::vector<size_t>& send_counts,
                      float* recv_buf,
                      const std::vector<size_t>& recv_counts,
                      MPI_Comm comm,
                      double& comm_s);

int mpi_send_bytes(const void* buf, size_t total_bytes, int dst, int tag, MPI_Comm comm, double& comm_s);
int mpi_recv_bytes(void* buf, size_t total_bytes, int src, int tag, MPI_Comm comm, double& comm_s);

}  // namespace hipatia_mpi
