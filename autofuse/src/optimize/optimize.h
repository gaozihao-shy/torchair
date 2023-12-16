#ifndef __AUTOFUSE_OPTIMIZE_H__
#define __AUTOFUSE_OPTIMIZE_H__

#include "ascir.h"

namespace optimize {
int GetApiInfo(ascir::Graph &graph);
int AutoScheduler(ascir::Graph &graph);
int BufQueAlloc(ascir::Graph &graph);
};  // namespace optimize

#endif
