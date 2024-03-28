#include "gtest/gtest.h"

#include "ascir_ops.h"

#include "graph/operator_reg.h"

#include "test_util.h"

namespace ge {
REG_OP(TestOp).INPUT(x, BasicType()).OP_END_FACTORY_REG(TestOp);
};

TEST(AscirOps_Register, RegOp_WillCreateAscirOpFactory) {
  ge::op::TestOp op("test_op");

  ascir::Graph graph("test");
  graph.SetInputs({op});
}

TEST(AscirCast, DataType_Attr_SetOk) {
  ascir::Graph graph("test_graph");

  auto data = ascir::cg::Data("test_op1", graph);
  auto cast = ascir::cg::Cast("cast", data.y, ge::DT_FLOAT16);
  graph.SetInputs({data});

  auto cast_node = ge::GraphUtilsEx::GetComputeGraph(graph)->FindNode("cast");
  ASSERT_NE(cast_node, nullptr);
  ASSERT_NE(cast_node->GetInDataAnchor(0), nullptr);
  ASSERT_NE(cast_node->GetInDataAnchor(0)->GetPeerOutAnchor(), nullptr);
  EXPECT_EQ(cast_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetIdx(), 0);
  EXPECT_EQ(cast_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName(), "test_op1");

  auto op_desc = cast_node->GetOpDesc();
  AttrEq(op_desc, ascir::ops::Cast::ATTR_dst_type, ge::DT_FLOAT16);
}