#pragma once

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <utility>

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

inline int detect_sysfs_physical_cores() {
  std::set<std::pair<int, int>> unique_cores;
  for (int cpu = 0; cpu < 256; ++cpu) {
    char pkg_path[96];
    char core_path[96];
    std::snprintf(pkg_path, sizeof(pkg_path),
                  "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    std::snprintf(core_path, sizeof(core_path),
                  "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
    std::ifstream f_pkg(pkg_path);
    std::ifstream f_core(core_path);
    if (!f_pkg.is_open() || !f_core.is_open()) {
      if (cpu > 0 && unique_cores.empty()) {
        break;
      }
      continue;
    }
    int pkg_id = 0;
    int core_id = 0;
    if ((f_pkg >> pkg_id) && (f_core >> core_id)) {
      unique_cores.emplace(pkg_id, core_id);
    }
  }
  return static_cast<int>(unique_cores.size());
}

inline bool is_wsl2_hypervisor() {
  std::ifstream f("/proc/sys/kernel/osrelease");
  if (!f.is_open()) {
    return false;
  }
  std::string line;
  std::getline(f, line);
  return (line.find("microsoft") != std::string::npos) ||
         (line.find("Microsoft") != std::string::npos) ||
         (line.find("WSL") != std::string::npos);
}

inline int infer_intel_hybrid_cores_wsl(int total_logical) {
  std::ifstream f("/proc/cpuinfo");
  if (!f.is_open()) {
    return 0;
  }
  bool is_intel = false;
  std::string model_name;
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("vendor_id", 0) == 0 && line.find("GenuineIntel") != std::string::npos) {
      is_intel = true;
    } else if (line.rfind("model name", 0) == 0) {
      const size_t colon = line.find(':');
      if (colon != std::string::npos) {
        model_name = line.substr(colon + 1);
      }
      break;
    }
  }
  if (!is_intel || model_name.empty()) {
    return 0;
  }

  const bool hybrid_gen =
      (model_name.find("12th") != std::string::npos) ||
      (model_name.find("13th") != std::string::npos) ||
      (model_name.find("14th") != std::string::npos) ||
      (model_name.find("-12") != std::string::npos) ||
      (model_name.find("-13") != std::string::npos) ||
      (model_name.find("-14") != std::string::npos);
  if (!hybrid_gen) {
    return 0;
  }

  if (model_name.find("i5-") != std::string::npos && total_logical > 12) {
    // 6 P-cores (2 HT threads each = 12 threads) + E-cores (1 thread each)
    return 6 + (total_logical - 12);
  }
  if ((model_name.find("i7-") != std::string::npos ||
       model_name.find("i9-") != std::string::npos) &&
      total_logical > 16) {
    // 8 P-cores (2 HT threads each = 16 threads) + E-cores (1 thread each)
    return 8 + (total_logical - 16);
  }
  return 0;
}

inline int compute_os_physical_cores() {
#ifdef _OPENMP
  const int hw_threads = std::max(1, omp_get_num_procs());
#else
  const int hw_threads = 1;
#endif
  const int sysfs_cores = detect_sysfs_physical_cores();
  if (sysfs_cores > 0) {
    if (is_wsl2_hypervisor() && sysfs_cores * 2 == hw_threads) {
      const int hybrid_cores = infer_intel_hybrid_cores_wsl(hw_threads);
      if (hybrid_cores > 0) {
        return std::clamp(hybrid_cores, 1, hw_threads);
      }
    }
    return std::clamp(sysfs_cores, 1, hw_threads);
  }
  return std::max(1, hw_threads / 2);
}

inline int detect_physical_cores(int omp_max) {
  static const int cached_os_cores = compute_os_physical_cores();
  const int upper = std::max(1, omp_max);
  return std::clamp(cached_os_cores, 1, upper);
}

}  // namespace hipatia_detail
