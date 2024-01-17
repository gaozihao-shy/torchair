(gdb) bt
#0  0x000055555561ba10 in ascir::TensorAttrDtype::operator ge::DataType (this=0x0) at /home/majie/work/torchair/softmax/torchair/autofuse/src/ascir/ascir.h:460
#1  0x00007ffff7f28f0a in LoadInferOutput (node=...) at /home/majie/work/torchair/softmax/torchair/autofuse/src/optimize/optimize.cpp:90
#2  0x00007ffff7f3cf2f in std::__invoke_impl<void, void (*&)(ascir::NodeView&), ascir::NodeView&> (__f=@0x55555599fd88: 0x7ffff7f28e9c <LoadInferOutput(ascir::NodeView&)>)
    at /usr/include/c++/11/bits/invoke.h:61
#3  0x00007ffff7f3a757 in std::__invoke_r<void, void (*&)(ascir::NodeView&), ascir::NodeView&> (__fn=@0x55555599fd88: 0x7ffff7f28e9c <LoadInferOutput(ascir::NodeView&)>)
    at /usr/include/c++/11/bits/invoke.h:111
#4  0x00007ffff7f377b7 in std::_Function_handler<void (ascir::NodeView&), void (*)(ascir::NodeView&)>::_M_invoke(std::_Any_data const&, ascir::NodeView&) (__functor=..., 
    __args#0=...) at /usr/include/c++/11/bits/std_function.h:290
#5  0x00007ffff7f34481 in std::function<void (ascir::NodeView&)>::operator()(ascir::NodeView&) const (this=0x55555599fd88, __args#0=...)
    at /usr/include/c++/11/bits/std_function.h:590
#6  0x00007ffff7f2966e in optimize::Optimizer::InferOutput (this=0x7fffffffd5b7, graph=...) at /home/majie/work/torchair/softmax/torchair/autofuse/src/optimize/optimize.cpp:121
#7  0x00007ffff7f27edf in optimize::Optimizer::Optimize (this=0x7fffffffd5b7, graph=..., optimize_graphs=std::vector of length 0, capacity 0)
    at /home/majie/work/torchair/softmax/torchair/autofuse/src/optimize/optimize.cpp:17
#8  0x000055555568e541 in E2E_Softmax_test_Test::TestBody (this=0x555555964b40) at /home/majie/work/torchair/softmax/torchair/autofuse/test/e2e/test_e2e_softmax.cpp:23
#9  0x00005555556bc6f9 in void testing::internal::HandleSehExceptionsInMethodIfSupported<testing::Test, void>(testing::Test*, void (testing::Test::*)(), char const*) ()
#10 0x00005555556b69d8 in void testing::internal::HandleExceptionsInMethodIfSupported<testing::Test, void>(testing::Test*, void (testing::Test::*)(), char const*) ()
#11 0x0000555555696aa6 in testing::Test::Run() ()
#12 0x0000555555697323 in testing::TestInfo::Run() ()
#13 0x00005555556979e2 in testing::TestSuite::Run() ()
#14 0x00005555556a29e5 in testing::internal::UnitTestImpl::RunAllTests() ()
#15 0x00005555556bd69b in bool testing::internal::HandleSehExceptionsInMethodIfSupported<testing::internal::UnitTestImpl, bool>(testing::internal::UnitTestImpl*, bool (testing::internal::UnitTestImpl::*)(), char const*) ()
#16 0x00005555556b778c in bool testing::internal::HandleExceptionsInMethodIfSupported<testing::internal::UnitTestImpl, bool>(testing::internal::UnitTestImpl*, bool (testing::internal::UnitTestImpl::*)(), char const*) ()
#17 0x00005555556a14a0 in testing::UnitTest::Run() ()
#18 0x000055555568f615 in RUN_ALL_TESTS() ()
#19 0x000055555568f5a4 in main ()
