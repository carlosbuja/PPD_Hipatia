#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum HipatiaViewLabel {
  HIPATIA_LABEL_SELF = -1,
  HIPATIA_LABEL_SKY  = -2,
  HIPATIA_LABEL_SINK = -3,
  HIPATIA_LABEL_NONE = -4
} HipatiaViewLabel;

typedef enum HipatiaBeamMode {
  HIPATIA_BEAM_EUCLIDEAN = 0,
  HIPATIA_BEAM_ANGULAR   = 1,
  HIPATIA_BEAM_AVERAGE   = 2
} HipatiaBeamMode;

typedef enum HipatiaSkyModel {
  HIPATIA_SKY_ISOTROPIC         = 0,
  HIPATIA_SKY_ANISOTROPIC_PEREZ = 1
} HipatiaSkyModel;

typedef enum HipatiaRadMetricIndex {
  HIPATIA_METRIC_BEAM_IRRADIANCE      = 0,
  HIPATIA_METRIC_DIFFUSE_IRRADIANCE   = 1,
  HIPATIA_METRIC_REFLECTED_IRRADIANCE = 2,
  HIPATIA_METRIC_GLOBAL_IRRADIANCE    = 3,
  HIPATIA_METRIC_BSR                  = 4,
  HIPATIA_METRIC_DSR                  = 5,
  HIPATIA_METRIC_GSR                  = 6,
  HIPATIA_METRIC_RR                   = 7,
  HIPATIA_METRIC_SSR                  = 8,
  HIPATIA_METRIC_BEAM_SUN_HOURS       = 9,
  HIPATIA_RAD_METRIC_COUNT            = 10
} HipatiaRadMetricIndex;

typedef enum HipatiaOmpSchedule {
  HIPATIA_OMP_SCHED_DEFAULT = 0,
  HIPATIA_OMP_SCHED_STATIC  = 1,
  HIPATIA_OMP_SCHED_DYNAMIC = 2,
  HIPATIA_OMP_SCHED_GUIDED  = 3
} HipatiaOmpSchedule;

int hipatia_omp_max_threads(void);
int hipatia_detect_physical_cores(void);

#ifdef __cplusplus
}
#endif
