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

#ifdef __cplusplus
}
#endif
