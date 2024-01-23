add_e2e_test(test_e2e_softmax_codegen
    TILING e2e_softmax_codegen_tiling.cpp
    CODEGEN e2e_softmax_codegen.cpp 
    KERNEL_SRC
        e2e_softmax_kernel.cpp
        e2e_softmax_tiling.cpp
        e2e_softmax_tiling.h
    TEST_SRC test_e2e_softmax_codegen.cpp)

