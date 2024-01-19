add_e2e_test(test_abs_exp_workspace
    TILING abs_exp_workspace_codegen_tiling.cpp
    CODEGEN abs_exp_workspace_codegen.cpp
    KERNEL_SRC
        abs_exp_workspace_kernel.cpp
        abs_exp_workspace_tiling.cpp
        abs_exp_workspace_tiling.h
    TEST_SRC test_abs_exp_workspace_codegen.cpp)

