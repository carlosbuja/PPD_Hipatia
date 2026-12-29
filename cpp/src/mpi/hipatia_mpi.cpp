#include "hipatia_mpi.h"
#include "../common/omp_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace hipatia_mpi {

namespace {

constexpr size_t kMaxMpiChunkBytes = static_cast<size_t>(1) << 29; /* 512 MiB */
constexpr size_t kMaxMpiChunkDoubles = kMaxMpiChunkBytes / sizeof(double);
constexpr size_t kMaxMpiChunkFloats = kMaxMpiChunkBytes / sizeof(float);

constexpr int kTagThermalBase = 400;
constexpr int kTagChunkBase = 420;

bool g_we_initialized = false;
bool g_topology_cached = false;
int g_world_rank = 0;
int g_world_size = 1;
int g_local_rank = 0;
int g_local_size = 1;
bool g_dag_comm_ready = false;
MPI_Comm g_dag_vr_comm = MPI_COMM_NULL;
int g_dag_vr_rank = -1;
int g_dag_vr_size = 0;

bool is_nonempty_env(const char* name) {
  const char* val = std::getenv(name);
  return (val != nullptr) && (val[0] != '\0');
}

void query_world_and_local_topology() {
  MPI_Comm_rank(MPI_COMM_WORLD, &g_world_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &g_world_size);

  MPI_Comm shared_comm = MPI_COMM_NULL;
  if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, g_world_rank,
                          MPI_INFO_NULL, &shared_comm) == MPI_SUCCESS &&
      shared_comm != MPI_COMM_NULL) {
    MPI_Comm_rank(shared_comm, &g_local_rank);
    MPI_Comm_size(shared_comm, &g_local_size);
    MPI_Comm_free(&shared_comm);
  } else {
    g_local_rank = g_world_rank;
    g_local_size = g_world_size;
  }
  if (g_local_size < 1) {
    g_local_size = 1;
  }
  g_topology_cached = true;
}

bool counts_and_displs_fit_int(const std::vector<size_t>& counts_bytes,
                               std::vector<int>& out_counts,
                               std::vector<int>& out_displs) {
  const size_t n = counts_bytes.size();
  const size_t max_int = static_cast<size_t>(std::numeric_limits<int>::max());
  out_counts.resize(n);
  out_displs.resize(n);
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (counts_bytes[i] > max_int || total > max_int || (max_int - total) < counts_bytes[i]) {
      return false;
    }
    out_counts[i] = static_cast<int>(counts_bytes[i]);
    out_displs[i] = static_cast<int>(total);
    total += counts_bytes[i];
  }
  return true;
}

template <typename T>
int mpi_alltoallv_typed(const T* send_buf,
                        const std::vector<size_t>& send_counts,
                        T* recv_buf,
                        const std::vector<size_t>& recv_counts,
                        MPI_Datatype dtype,
                        size_t max_chunk_elems,
                        MPI_Comm comm,
                        double& comm_s) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (send_counts.size() != static_cast<size_t>(size) ||
      recv_counts.size() != static_cast<size_t>(size)) {
    return -1;
  }

  T dummy_send{};
  T dummy_recv{};
  const T* s_ptr = (send_buf != nullptr) ? send_buf : &dummy_send;
  T* r_ptr = (recv_buf != nullptr) ? recv_buf : &dummy_recv;

  std::vector<int> sc_int;
  std::vector<int> sd_int;
  std::vector<int> rc_int;
  std::vector<int> rd_int;

  const auto t0 = std::chrono::steady_clock::now();
  int rc = MPI_SUCCESS;

  if (counts_and_displs_fit_int(send_counts, sc_int, sd_int) &&
      counts_and_displs_fit_int(recv_counts, rc_int, rd_int)) {
    rc = MPI_Alltoallv(s_ptr, sc_int.data(), sd_int.data(), dtype,
                       r_ptr, rc_int.data(), rd_int.data(), dtype, comm);
  } else {
    std::vector<size_t> s_off(static_cast<size_t>(size), 0);
    std::vector<size_t> r_off(static_cast<size_t>(size), 0);
    for (int i = 1; i < size; ++i) {
      s_off[static_cast<size_t>(i)] = s_off[static_cast<size_t>(i - 1)] + send_counts[static_cast<size_t>(i - 1)];
      r_off[static_cast<size_t>(i)] = r_off[static_cast<size_t>(i - 1)] + recv_counts[static_cast<size_t>(i - 1)];
    }

    const size_t self_idx = static_cast<size_t>(rank);
    if (send_counts[self_idx] > 0 && recv_counts[self_idx] == send_counts[self_idx]) {
      std::memcpy(r_ptr + r_off[self_idx], s_ptr + s_off[self_idx], send_counts[self_idx] * sizeof(T));
    }

    for (int step = 1; step < size && rc == MPI_SUCCESS; ++step) {
      const int peer = rank ^ step;
      if (peer >= size) {
        continue;
      }
      const size_t p_idx = static_cast<size_t>(peer);
      size_t s_rem = send_counts[p_idx];
      size_t r_rem = recv_counts[p_idx];
      size_t s_pos = 0;
      size_t r_pos = 0;
      while ((s_rem > 0 || r_rem > 0) && rc == MPI_SUCCESS) {
        const size_t s_chunk = std::min(s_rem, max_chunk_elems);
        const size_t r_chunk = std::min(r_rem, max_chunk_elems);
        const T* chunk_s = (s_chunk > 0) ? (s_ptr + s_off[p_idx] + s_pos) : &dummy_send;
        T* chunk_r = (r_chunk > 0) ? (r_ptr + r_off[p_idx] + r_pos) : &dummy_recv;
        rc = MPI_Sendrecv(chunk_s, static_cast<int>(s_chunk), dtype, peer, kTagChunkBase,
                          chunk_r, static_cast<int>(r_chunk), dtype, peer, kTagChunkBase,
                          comm, MPI_STATUS_IGNORE);
        s_pos += s_chunk;
        s_rem -= s_chunk;
        r_pos += r_chunk;
        r_rem -= r_chunk;
      }
    }
    if (size > 1 && (size & (size - 1)) != 0 && rc == MPI_SUCCESS) {
      /* Fallback pairwise schedule for non-power-of-two communicator sizes */
      for (int peer = 0; peer < size && rc == MPI_SUCCESS; ++peer) {
        if (peer == rank) {
          continue;
        }
        bool covered = ((rank ^ peer) < size);
        if (covered) {
          continue;
        }
        const size_t p_idx = static_cast<size_t>(peer);
        size_t s_rem = send_counts[p_idx];
        size_t r_rem = recv_counts[p_idx];
        size_t s_pos = 0;
        size_t r_pos = 0;
        while ((s_rem > 0 || r_rem > 0) && rc == MPI_SUCCESS) {
          const size_t s_chunk = std::min(s_rem, max_chunk_elems);
          const size_t r_chunk = std::min(r_rem, max_chunk_elems);
          const T* chunk_s = (s_chunk > 0) ? (s_ptr + s_off[p_idx] + s_pos) : &dummy_send;
          T* chunk_r = (r_chunk > 0) ? (r_ptr + r_off[p_idx] + r_pos) : &dummy_recv;
          rc = MPI_Sendrecv(chunk_s, static_cast<int>(s_chunk), dtype, peer, kTagChunkBase + 1,
                            chunk_r, static_cast<int>(r_chunk), dtype, peer, kTagChunkBase + 1,
                            comm, MPI_STATUS_IGNORE);
          s_pos += s_chunk;
          s_rem -= s_chunk;
          r_pos += r_chunk;
          r_rem -= r_chunk;
        }
      }
    }
  }

  comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return (rc == MPI_SUCCESS) ? 0 : -20;
}

}  // namespace

MpiViewRadCache& view_rad_cache() {
  static MpiViewRadCache cache;
  return cache;
}

int ensure_init(int* out_world_rank,
                int* out_world_size,
                int* out_local_rank,
                int* out_local_size) {
  int initialized = 0;
  int finalized = 0;
  MPI_Finalized(&finalized);
  if (finalized) {
    if (out_world_rank) *out_world_rank = 0;
    if (out_world_size) *out_world_size = 1;
    if (out_local_rank) *out_local_rank = 0;
    if (out_local_size) *out_local_size = 1;
    return -1;
  }

  MPI_Initialized(&initialized);
  if (!initialized) {
    if (!hipatia_mpi_env_detected()) {
      g_world_rank = 0;
      g_world_size = 1;
      g_local_rank = 0;
      g_local_size = 1;
      if (out_world_rank) *out_world_rank = 0;
      if (out_world_size) *out_world_size = 1;
      if (out_local_rank) *out_local_rank = 0;
      if (out_local_size) *out_local_size = 1;
      return 0;
    }

    int provided = MPI_THREAD_SINGLE;
    const int rc = MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
    if (rc != MPI_SUCCESS) {
      return -2;
    }
    g_we_initialized = true;
    g_topology_cached = false;
  }

  if (!g_topology_cached) {
    query_world_and_local_topology();
  }

  if (out_world_rank) *out_world_rank = g_world_rank;
  if (out_world_size) *out_world_size = g_world_size;
  if (out_local_rank) *out_local_rank = g_local_rank;
  if (out_local_size) *out_local_size = g_local_size;
  return 0;
}

int acquire_vr_comm(int strategy, VrCommContext& ctx) {
  ctx = VrCommContext{};
  const int rc = ensure_init(&ctx.world_rank, &ctx.world_size, nullptr, nullptr);
  if (rc != 0) {
    return rc;
  }

  if (ctx.world_size <= 1) {
    ctx.comm = MPI_COMM_SELF;
    ctx.vr_rank = 0;
    ctx.vr_size = 1;
    ctx.need_free = false;
    return 0;
  }

  if (strategy == HIPATIA_MPI_STRATEGY_DAG_SPLIT) {
    if (!g_dag_comm_ready) {
      const int thermal_owner = ctx.world_size - 1;
      const int color = (ctx.world_rank == thermal_owner) ? 1 : 0;
      MPI_Comm subcomm = MPI_COMM_NULL;
      if (MPI_Comm_split(MPI_COMM_WORLD, color, ctx.world_rank, &subcomm) != MPI_SUCCESS) {
        return -3;
      }
      if (color == 1) {
        if (subcomm != MPI_COMM_NULL) {
          MPI_Comm_free(&subcomm);
        }
        g_dag_vr_comm = MPI_COMM_NULL;
        g_dag_vr_rank = -1;
        g_dag_vr_size = 0;
      } else {
        g_dag_vr_comm = subcomm;
        MPI_Comm_rank(subcomm, &g_dag_vr_rank);
        MPI_Comm_size(subcomm, &g_dag_vr_size);
      }
      g_dag_comm_ready = true;
    }
    ctx.comm = g_dag_vr_comm;
    ctx.vr_rank = g_dag_vr_rank;
    ctx.vr_size = g_dag_vr_size;
    ctx.need_free = false;
    return 0;
  }

  ctx.comm = MPI_COMM_WORLD;
  ctx.vr_rank = ctx.world_rank;
  ctx.vr_size = ctx.world_size;
  ctx.need_free = false;
  return 0;
}

void release_vr_comm(VrCommContext& ctx) {
  if (ctx.need_free && ctx.comm != MPI_COMM_NULL) {
    MPI_Comm_free(&ctx.comm);
  }
  ctx.comm = MPI_COMM_NULL;
  ctx.need_free = false;
}

int resolve_safe_omp_threads(int requested) {
  int local_size = 1;
  ensure_init(nullptr, nullptr, nullptr, &local_size);
  const int omp_max = hipatia_detail::resolve_omp_threads(0);
  const int os_logical = hipatia_detail::compute_os_logical_cpus();
  const int budget = std::max(1, os_logical / std::max(1, local_size));
  const int safe_max = std::min(omp_max, budget);
  if (requested == 0) {
    return safe_max;
  }
  return (requested <= 1) ? 1 : std::min(requested, safe_max);
}

int mpi_bcast_bytes(void* buf, size_t total_bytes, int root, MPI_Comm comm, double& comm_s) {
  if (total_bytes == 0) {
    return 0;
  }
  uint8_t dummy = 0;
  uint8_t* ptr = (buf != nullptr) ? static_cast<uint8_t*>(buf) : &dummy;
  const auto t0 = std::chrono::steady_clock::now();
  size_t offset = 0;
  int rc = MPI_SUCCESS;
  while (offset < total_bytes && rc == MPI_SUCCESS) {
    const size_t chunk = std::min(total_bytes - offset, kMaxMpiChunkBytes);
    rc = MPI_Bcast(ptr + offset, static_cast<int>(chunk), MPI_BYTE, root, comm);
    offset += chunk;
  }
  comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return (rc == MPI_SUCCESS) ? 0 : -21;
}

int mpi_send_bytes(const void* buf, size_t total_bytes, int dst, int tag, MPI_Comm comm, double& comm_s) {
  uint8_t dummy = 0;
  const uint8_t* ptr = (buf != nullptr && total_bytes > 0) ? static_cast<const uint8_t*>(buf) : &dummy;
  const auto t0 = std::chrono::steady_clock::now();
  size_t offset = 0;
  int rc = MPI_SUCCESS;
  if (total_bytes == 0) {
    rc = MPI_Send(&dummy, 0, MPI_BYTE, dst, tag, comm);
  } else {
    while (offset < total_bytes && rc == MPI_SUCCESS) {
      const size_t chunk = std::min(total_bytes - offset, kMaxMpiChunkBytes);
      rc = MPI_Send(ptr + offset, static_cast<int>(chunk), MPI_BYTE, dst, tag, comm);
      offset += chunk;
    }
  }
  comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return (rc == MPI_SUCCESS) ? 0 : -22;
}

int mpi_recv_bytes(void* buf, size_t total_bytes, int src, int tag, MPI_Comm comm, double& comm_s) {
  uint8_t dummy = 0;
  uint8_t* ptr = (buf != nullptr && total_bytes > 0) ? static_cast<uint8_t*>(buf) : &dummy;
  const auto t0 = std::chrono::steady_clock::now();
  size_t offset = 0;
  int rc = MPI_SUCCESS;
  if (total_bytes == 0) {
    rc = MPI_Recv(&dummy, 0, MPI_BYTE, src, tag, comm, MPI_STATUS_IGNORE);
  } else {
    while (offset < total_bytes && rc == MPI_SUCCESS) {
      const size_t chunk = std::min(total_bytes - offset, kMaxMpiChunkBytes);
      rc = MPI_Recv(ptr + offset, static_cast<int>(chunk), MPI_BYTE, src, tag, comm, MPI_STATUS_IGNORE);
      offset += chunk;
    }
  }
  comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return (rc == MPI_SUCCESS) ? 0 : -23;
}

int mpi_gatherv_bytes(const void* send_buf,
                      size_t send_bytes,
                      void* recv_buf,
                      const std::vector<size_t>& all_counts_bytes,
                      int root,
                      MPI_Comm comm,
                      double& comm_s) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (all_counts_bytes.size() != static_cast<size_t>(size)) {
    return -24;
  }

  uint8_t dummy_send = 0;
  uint8_t dummy_recv = 0;
  const uint8_t* s_ptr = (send_buf != nullptr && send_bytes > 0)
                             ? static_cast<const uint8_t*>(send_buf)
                             : &dummy_send;
  uint8_t* r_ptr = (rank == root && recv_buf != nullptr)
                       ? static_cast<uint8_t*>(recv_buf)
                       : &dummy_recv;

  std::vector<int> counts_int;
  std::vector<int> displs_int;

  const auto t0 = std::chrono::steady_clock::now();
  int rc = MPI_SUCCESS;

  if (counts_and_displs_fit_int(all_counts_bytes, counts_int, displs_int)) {
    rc = MPI_Gatherv(s_ptr, static_cast<int>(send_bytes), MPI_BYTE,
                     r_ptr, counts_int.data(), displs_int.data(), MPI_BYTE, root, comm);
    comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return (rc == MPI_SUCCESS) ? 0 : -24;
  }

  comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  size_t offset = 0;
  for (int src = 0; src < size && rc == 0; ++src) {
    const size_t cnt = all_counts_bytes[static_cast<size_t>(src)];
    if (src == root) {
      if (rank == root && cnt > 0 && recv_buf != nullptr && send_buf != nullptr) {
        std::memcpy(r_ptr + offset, s_ptr, cnt);
      }
    } else if (rank == src) {
      rc = mpi_send_bytes(s_ptr, cnt, root, kTagChunkBase + 2, comm, comm_s);
    } else if (rank == root) {
      rc = mpi_recv_bytes(r_ptr + offset, cnt, src, kTagChunkBase + 2, comm, comm_s);
    }
    offset += cnt;
  }
  return rc;
}

int mpi_allgatherv_bytes(const void* send_buf,
                         size_t send_bytes,
                         void* recv_buf,
                         const std::vector<size_t>& all_counts_bytes,
                         MPI_Comm comm,
                         double& comm_s) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (all_counts_bytes.size() != static_cast<size_t>(size)) {
    return -25;
  }

  uint8_t dummy_send = 0;
  uint8_t dummy_recv = 0;
  const uint8_t* s_ptr = (send_buf != nullptr && send_bytes > 0)
                             ? static_cast<const uint8_t*>(send_buf)
                             : &dummy_send;
  uint8_t* r_ptr = (recv_buf != nullptr) ? static_cast<uint8_t*>(recv_buf) : &dummy_recv;

  std::vector<int> counts_int;
  std::vector<int> displs_int;

  const auto t0 = std::chrono::steady_clock::now();
  int rc = MPI_SUCCESS;

  if (counts_and_displs_fit_int(all_counts_bytes, counts_int, displs_int)) {
    rc = MPI_Allgatherv(s_ptr, static_cast<int>(send_bytes), MPI_BYTE,
                        r_ptr, counts_int.data(), displs_int.data(), MPI_BYTE, comm);
    comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return (rc == MPI_SUCCESS) ? 0 : -25;
  }

  comm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  size_t offset = 0;
  for (int src = 0; src < size && rc == 0; ++src) {
    const size_t cnt = all_counts_bytes[static_cast<size_t>(src)];
    if (rank == src && cnt > 0 && recv_buf != nullptr && send_buf != nullptr) {
      std::memcpy(r_ptr + offset, s_ptr, cnt);
    }
    if (cnt > 0) {
      rc = mpi_bcast_bytes(r_ptr + offset, cnt, src, comm, comm_s);
    }
    offset += cnt;
  }
  return rc;
}

int mpi_alltoallv_f64(const double* send_buf,
                      const std::vector<size_t>& send_counts,
                      double* recv_buf,
                      const std::vector<size_t>& recv_counts,
                      MPI_Comm comm,
                      double& comm_s) {
  return mpi_alltoallv_typed<double>(
      send_buf, send_counts, recv_buf, recv_counts, MPI_DOUBLE, kMaxMpiChunkDoubles, comm, comm_s);
}

int mpi_alltoallv_f32(const float* send_buf,
                      const std::vector<size_t>& send_counts,
                      float* recv_buf,
                      const std::vector<size_t>& recv_counts,
                      MPI_Comm comm,
                      double& comm_s) {
  return mpi_alltoallv_typed<float>(
      send_buf, send_counts, recv_buf, recv_counts, MPI_FLOAT, kMaxMpiChunkFloats, comm, comm_s);
}

}  // namespace hipatia_mpi

extern "C" {

int hipatia_mpi_env_detected(void) {
  return (hipatia_mpi::is_nonempty_env("OMPI_COMM_WORLD_SIZE") ||
          hipatia_mpi::is_nonempty_env("PMIX_RANK") ||
          hipatia_mpi::is_nonempty_env("PMI_SIZE") ||
          hipatia_mpi::is_nonempty_env("PMI_RANK") ||
          hipatia_mpi::is_nonempty_env("SLURM_NTASKS") ||
          hipatia_mpi::is_nonempty_env("MV2_COMM_WORLD_SIZE"))
             ? 1
             : 0;
}

int hipatia_mpi_init_if_needed(int* world_rank, int* world_size, int* local_rank, int* local_size) {
  return hipatia_mpi::ensure_init(world_rank, world_size, local_rank, local_size);
}

int hipatia_mpi_finalize_if_needed(void) {
  hipatia_mpi::view_rad_cache().clear();
  int initialized = 0;
  int finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    if (hipatia_mpi::g_dag_comm_ready && hipatia_mpi::g_dag_vr_comm != MPI_COMM_NULL) {
      MPI_Comm_free(&hipatia_mpi::g_dag_vr_comm);
    }
    hipatia_mpi::g_dag_vr_comm = MPI_COMM_NULL;
    hipatia_mpi::g_dag_vr_rank = -1;
    hipatia_mpi::g_dag_vr_size = 0;
    hipatia_mpi::g_dag_comm_ready = false;
    if (hipatia_mpi::g_we_initialized) {
      const int rc = MPI_Finalize();
      hipatia_mpi::g_we_initialized = false;
      return (rc == MPI_SUCCESS) ? 0 : -1;
    }
  }
  return 0;
}

int hipatia_mpi_abort(int error_code) {
  int initialized = 0;
  int finalized = 0;
  MPI_Initialized(&initialized);
  MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    const int code = (error_code != 0) ? error_code : 1;
    return (MPI_Abort(MPI_COMM_WORLD, code) == MPI_SUCCESS) ? 0 : -1;
  }
  return 0;
}

int hipatia_mpi_barrier(void) {
  int world_size = 1;
  const int rc = hipatia_mpi::ensure_init(nullptr, &world_size, nullptr, nullptr);
  if (rc != 0 || world_size <= 1) {
    return rc;
  }
  return (MPI_Barrier(MPI_COMM_WORLD) == MPI_SUCCESS) ? 0 : -1;
}

int hipatia_mpi_prepare_strategy(int strategy) {
  hipatia_mpi::VrCommContext ctx;
  const int rc = hipatia_mpi::acquire_vr_comm(strategy, ctx);
  hipatia_mpi::release_vr_comm(ctx);
  return rc;
}

int hipatia_mpi_thread_budget(int* out_max_threads, int* out_phys_cores) {
  int local_size = 1;
  const int rc = hipatia_mpi::ensure_init(nullptr, nullptr, nullptr, &local_size);
  if (rc != 0) {
    return rc;
  }
  const int safe_max = hipatia_mpi::resolve_safe_omp_threads(0);
  const int os_phys = hipatia_detail::compute_os_physical_cores();
  const int budget_phys = std::max(1, os_phys / std::max(1, local_size));
  const int aff_phys = hipatia_detail::detect_physical_cores(safe_max);
  if (out_max_threads != nullptr) {
    *out_max_threads = safe_max;
  }
  if (out_phys_cores != nullptr) {
    *out_phys_cores = std::min(aff_phys, budget_phys);
  }
  return 0;
}

void hipatia_mpi_clear_cache(void) {
  hipatia_mpi::view_rad_cache().clear();
}

int hipatia_thermal_sync_mpi(HipatiaThermalOutput* io_out,
                             size_t n_steps,
                             size_t n_cells,
                             int owner_rank,
                             int gather_to_all,
                             double* out_comm_seconds) {
  if (out_comm_seconds != nullptr) {
    *out_comm_seconds = 0.0;
  }
  int world_rank = 0;
  int world_size = 1;
  const int rc_init = hipatia_mpi::ensure_init(&world_rank, &world_size, nullptr, nullptr);
  if (rc_init != 0) {
    return rc_init;
  }
  if (world_size <= 1) {
    return 0;
  }
  if (owner_rank < 0 || owner_rank >= world_size) {
    return -2;
  }

  const bool participates =
      (gather_to_all != 0) || (world_rank == owner_rank) || (world_rank == 0);
  if (!participates) {
    return 0;
  }
  if (io_out == nullptr) {
    return -3;
  }
  if (io_out->surface_temperature_indoor == nullptr ||
      io_out->surface_temperature_outdoor == nullptr ||
      io_out->surface_heat_flux_indoor == nullptr ||
      io_out->surface_heat_flux_outdoor == nullptr ||
      io_out->surface_radiant_heat_flux == nullptr ||
      io_out->surface_long_radiant_heat_flux == nullptr ||
      io_out->surface_radiosity == nullptr ||
      io_out->number_iterations == nullptr ||
      io_out->convergence_indoor == nullptr ||
      io_out->convergence_outdoor == nullptr) {
    return -4;
  }

  const size_t mat_bytes = n_steps * n_cells * sizeof(double);
  const size_t iter_bytes = n_steps * sizeof(int32_t);
  const size_t conv_bytes = n_steps * sizeof(uint8_t);

  void* bufs[10] = {
    io_out->surface_temperature_indoor,
    io_out->surface_temperature_outdoor,
    io_out->surface_heat_flux_indoor,
    io_out->surface_heat_flux_outdoor,
    io_out->surface_radiant_heat_flux,
    io_out->surface_long_radiant_heat_flux,
    io_out->surface_radiosity,
    io_out->number_iterations,
    io_out->convergence_indoor,
    io_out->convergence_outdoor,
  };
  const size_t sizes[10] = {
    mat_bytes, mat_bytes, mat_bytes, mat_bytes, mat_bytes, mat_bytes, mat_bytes,
    iter_bytes, conv_bytes, conv_bytes,
  };

  double timings[6] = {
    io_out->proc_time_seconds,
    io_out->precompute_time_seconds,
    io_out->convolution_time_seconds,
    io_out->longwave_time_seconds,
    io_out->surface_balance_time_seconds,
    io_out->convergence_time_seconds,
  };

  double comm_s = 0.0;
  int rc = 0;

  if (gather_to_all != 0) {
    for (int i = 0; i < 10 && rc == 0; ++i) {
      rc = hipatia_mpi::mpi_bcast_bytes(bufs[i], sizes[i], owner_rank, MPI_COMM_WORLD, comm_s);
    }
    if (rc == 0) {
      rc = hipatia_mpi::mpi_bcast_bytes(timings, sizeof(timings), owner_rank, MPI_COMM_WORLD, comm_s);
    }
    if (rc == 0 && world_rank != owner_rank) {
      io_out->proc_time_seconds = timings[0];
      io_out->precompute_time_seconds = timings[1];
      io_out->convolution_time_seconds = timings[2];
      io_out->longwave_time_seconds = timings[3];
      io_out->surface_balance_time_seconds = timings[4];
      io_out->convergence_time_seconds = timings[5];
    }
  } else if (owner_rank != 0) {
    if (world_rank == owner_rank) {
      for (int i = 0; i < 10 && rc == 0; ++i) {
        rc = hipatia_mpi::mpi_send_bytes(bufs[i], sizes[i], 0,
                                         hipatia_mpi::kTagThermalBase + i,
                                         MPI_COMM_WORLD, comm_s);
      }
      if (rc == 0) {
        rc = hipatia_mpi::mpi_send_bytes(timings, sizeof(timings), 0,
                                         hipatia_mpi::kTagThermalBase + 10,
                                         MPI_COMM_WORLD, comm_s);
      }
    } else if (world_rank == 0) {
      for (int i = 0; i < 10 && rc == 0; ++i) {
        rc = hipatia_mpi::mpi_recv_bytes(bufs[i], sizes[i], owner_rank,
                                         hipatia_mpi::kTagThermalBase + i,
                                         MPI_COMM_WORLD, comm_s);
      }
      if (rc == 0) {
        rc = hipatia_mpi::mpi_recv_bytes(timings, sizeof(timings), owner_rank,
                                         hipatia_mpi::kTagThermalBase + 10,
                                         MPI_COMM_WORLD, comm_s);
      }
      if (rc == 0) {
        io_out->proc_time_seconds = timings[0];
        io_out->precompute_time_seconds = timings[1];
        io_out->convolution_time_seconds = timings[2];
        io_out->longwave_time_seconds = timings[3];
        io_out->surface_balance_time_seconds = timings[4];
        io_out->convergence_time_seconds = timings[5];
      }
    }
  }

  if (out_comm_seconds != nullptr) {
    *out_comm_seconds = comm_s;
  }
  return rc;
}

}  // extern "C"
