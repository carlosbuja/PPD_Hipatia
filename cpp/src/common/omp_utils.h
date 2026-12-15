#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hipatia_detail {

inline int resolve_omp_threads(int requested) {
#ifdef _OPENMP
  if (requested == 0) {
    const int m = omp_get_max_threads();
    return (m > 0) ? m : 1;
  }
  return (requested <= 1) ? 1 : requested;
#else
  (void)requested;
  return 1;
#endif
}

}  // namespace hipatia_detail
