#include "ascir.h"

void Softmax_BeforeAutofuse(ascir::HintGraph &graph);
void Softmax_AfterGetApiInfo(ascir::ImplGraph &graph);

void Softmax_BeforeAutofuse_no_workspace(ascir::HintGraph &graph);
void Softmax_AfterGetApiInfo_no_workspace(ascir::ImplGraph &graph);
