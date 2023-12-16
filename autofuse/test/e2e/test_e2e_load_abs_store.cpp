#include "gtest/gtest.h"

#include "e2e_load_abs_store.h"
#include "optimize.h"

TEST(E2E_LoadAbsStore, ConstructGraphWithAscir) {
  ascir::Graph test_graph("test_load_abs_store");
  LoadAbsStore_BeforeAutofuse(test_graph);
  FAIL() << "Compare expect graph ir info here";
}

TEST(E2E_LoadAbsStore, GetApiInfo) {
  ascir::Graph test_graph("test_graph");
  ascir::Graph expect_graph("expect_graph");

  LoadAbsStore_BeforeAutofuse(expect_graph);
  LoadAbsStore_AfterGetApiInfo(expect_graph);

  LoadAbsStore_BeforeAutofuse(test_graph);
  optimize::GetApiInfo(expect_graph);

  FAIL() << "Compare Api info here";
}

TEST(E2E_LoadAbsStore, AutoScheduler) {
  ascir::Graph test_graph("test_graph");
  ascir::Graph expect_graph("expect_graph");

  LoadAbsStore_BeforeAutofuse(expect_graph);
  LoadAbsStore_AfterGetApiInfo(expect_graph);
  LoadAbsStore_AfterScheduler(expect_graph);

  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_graph);
  optimize::AutoScheduler(test_graph);

  FAIL() << "Compare scheduler info here";
}

TEST(E2E_LoadAbsStore, BufQueAlloc) {
  ascir::Graph test_graph("test_graph");
  ascir::Graph expect_graph("expect_graph");

  LoadAbsStore_BeforeAutofuse(expect_graph);
  LoadAbsStore_AfterGetApiInfo(expect_graph);
  LoadAbsStore_AfterScheduler(expect_graph);
  LoadAbsStore_AfterQueBufAlloc(expect_graph);

  LoadAbsStore_BeforeAutofuse(test_graph);
  LoadAbsStore_AfterGetApiInfo(test_graph);
  LoadAbsStore_AfterScheduler(test_graph);
  optimize::BufQueAlloc(test_graph);

  FAIL() << "Compare buf/que info here";
}

TEST(E2E_LoadAbsStore, Codegen_Kernel)
{
    ascir::Graph test_graph("test_graph");
}
