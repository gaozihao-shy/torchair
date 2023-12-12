#include "gtest/gtest.h"

#include "graph/node.h"
#include "graph/operator_reg.h"

#include "array_ops.h"
#include "graph_utils_ex.h"

#include "ext_graph.h"

using namespace extgraph;

TEST(Ascir_ExtGraph, ExtOperatorAttr_CanSetByMember)
{
    static const char ATTR_A[] = "a";

    union TestOp {
        ge::Operator* op;
        ExtOperatorAttr<ATTR_A, int> a;
    };

    ge::Operator op("test", "Test");

    TestOp test_op;
    test_op.op = &op;

    test_op.a = 100;

    int result_a = 0;
    op.GetAttr(ATTR_A, result_a);
    EXPECT_EQ(result_a, 100);
}

TEST(Ascir_ExtGraph, ExtOperatorAttr_CanGetByMember)
{
    static const char ATTR_A[] = "a";

    union TestOp {
        ge::Operator* op;
        ExtOperatorAttr<ATTR_A, int> a;
    };

    ge::Operator op("test", "Test");

    TestOp test_op;
    test_op.op = &op;

    op.SetAttr(ATTR_A, 100);

    EXPECT_EQ(test_op.a, 100);
}

namespace ge {
REG_OP(TestOneOutputOp)
    .INPUT(x, DT_FLOAT16)
    .OUTPUT(y, DT_FLOAT16)
    .ATTR(a, Int, 0)
    .OP_END_FACTORY_REG(TestOneOutputOp);

union TestOneOutputOpExt {
    union Attr {
        static constexpr char A[] = "a";
        ExtOperatorAttr<A, int> a;
    } attr;

    ge::Operator* op;
    ExtOperatorInput<0> x;
    ExtOperatorOutput<0> y;
};
};

TEST(Ascir_ExtGraph, ExtTensorAttr_CanSetByMember)
{
    ge::op::TestOneOutputOp op("test");

    static const char ATTR_A[] = "a";
    union TestOp {
        ge::Operator* op;
        struct {
            ExtTensorAttr<0, ATTR_A, int> a;
        } y;
    };

    TestOp test_op;
    test_op.op = &op;

    test_op.y.a = 100;

    int result_a = 0;
    op.GetOutputAttr(0, ATTR_A, result_a);

    EXPECT_EQ(test_op.y.a, 100);

}

TEST(Ascir_ExtGraph, ExtTensorAttr_CanGetByMember)
{
    ge::op::TestOneOutputOp op("test");

    static const char ATTR_A[] = "a";
    union TestOp {
        ge::Operator* op;
        struct {
            ExtTensorAttr<0, ATTR_A, int> a;
        } y;
    };

    TestOp test_op;
    test_op.op = &op;

    op.SetOutputAttr(0, ATTR_A, 100);

    EXPECT_EQ(test_op.y.a, 100);

}

TEST(Ascir_ExtGraph, ExtOperator_CanUsingAssign_ToCreateLink)
{
    ge::op::Data input("input");

    ge::op::TestOneOutputOp op1("test1");
    ge::TestOneOutputOpExt extop1{&op1};

    ge::op::TestOneOutputOp op2("test2");
    ge::TestOneOutputOpExt extop2{&op2};

    extop2.x = extop1.y;
    extop2.x = op1;

    op1.set_input_x(input); // for ge graph construct
    ge::Graph graph("test");
    graph.SetInputs({input});

    auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(graph);
    auto test1 = compute_graph->FindNode("test1");
    auto test2 = compute_graph->FindNode("test2");

    EXPECT_EQ(test1,
              test2->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode())
        << "test2's input is not connected to test1's output";
    EXPECT_EQ(test2,
              test1->GetOutDataAnchor(0)->GetFirstPeerAnchor()->GetOwnerNode())
        << "test1's output is not connected to test2's input";
}
