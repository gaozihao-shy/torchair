//
// Created by Administrator on 2024/1/12.
//

#ifndef AUTOFUSE_E2E_LOAD_EXP_STORE_H
#define AUTOFUSE_E2E_LOAD_EXP_STORE_H
#include "ascir.h"

void LoadExpStore_BeforeAutofuse(ascir::HintGraph &graph);
void LoadExpStore_AfterGetApiInfo(ascir::ImplGraph &graph);
void LoadExpStore_AfterScheduler(ascir::ImplGraph &graph);
void LoadExpStore_AfterQueBufAlloc(ascir::ImplGraph &graph);

#endif //AUTOFUSE_E2E_LOAD_EXP_STORE_H
