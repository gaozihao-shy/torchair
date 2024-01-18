#ifndef __TEST_E2E_LOAD_ABS4_STORE_H__
#define __TEST_E2E_LOAD_ABS4_STORE_H__

#include "ascir.h"

void LoadAbs4Store_BeforeAutofuse(ascir::HintGraph &graph);
void LoadAbs4Store_AfterInferOutput(ascir::HintGraph &graph);
void LoadAbs4Store_AfterGetApiInfo(ascir::ImplGraph &graph);
void LoadAbs4Store_AfterScheduler(ascir::ImplGraph &graph);
void LoadAbs4Store_AfterQueBufAlloc(ascir::ImplGraph &graph);

#endif
