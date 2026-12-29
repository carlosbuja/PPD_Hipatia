#pragma once

#include "hipatia_rad.h"
#include "hipatia_thermal.h"
#include "hipatia_view.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum HipatiaMpiStrategy {
  HIPATIA_MPI_STRATEGY_PIPELINED = 0, /* All P ranks cooperate on View->Rad; Rank 0 unpacks View+Rad || Rank P-1 runs Thermal */
  HIPATIA_MPI_STRATEGY_DAG_SPLIT = 1  /* Ranks [0..P-2] cooperate on View->Rad || Rank P-1 runs Thermal concurrently from t=0 */
} HipatiaMpiStrategy;

int hipatia_mpi_env_detected(void);
int hipatia_mpi_init_if_needed(int* world_rank, int* world_size, int* local_rank, int* local_size);
int hipatia_mpi_finalize_if_needed(void);
int hipatia_mpi_abort(int error_code);
int hipatia_mpi_barrier(void);
int hipatia_mpi_prepare_strategy(int strategy);
int hipatia_mpi_thread_budget(int* out_max_threads, int* out_phys_cores);
void hipatia_mpi_clear_cache(void);

int hipatia_view_run_mpi(const HipatiaViewInput* in,
                         HipatiaViewOutput* out,
                         int strategy,
                         int gather_to_all,
                         double* out_comm_seconds);

int hipatia_rad_run_mpi(const HipatiaRadInput* in,
                        HipatiaRadOutput* out,
                        int strategy,
                        int use_view_cache,
                        int gather_to_all,
                        double* out_comm_seconds);

int hipatia_thermal_sync_mpi(HipatiaThermalOutput* io_out,
                             size_t n_steps,
                             size_t n_cells,
                             int owner_rank,
                             int gather_to_all,
                             double* out_comm_seconds);

#ifdef __cplusplus
}
#endif
