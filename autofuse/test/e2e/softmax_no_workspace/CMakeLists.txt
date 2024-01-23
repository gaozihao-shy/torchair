add_e2e_test(test_softmax_no_workspace_codegen
    TILING softmax_no_workspace_codegen_tiling.cpp
    CODEGEN softmax_no_workspace_codegen.cpp 
    KERNEL_SRC
        softmax_no_workspace_kernel.cpp
        softmax_no_workspace_tiling.cpp
        softmax_no_workspace_tiling.h
    TEST_SRC test_e2e_softmax_no_workspace_expect_kernel.cpp)
