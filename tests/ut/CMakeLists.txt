find_package(Python3 REQUIRED COMPONENTS Development)
file(GLOB_RECURSE TEST_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/testcases/*.cpp
)

file(GLOB_RECURSE LIB_SOURCES
    ${TORCHAIR_SRC_DIR}/torchair/concrete_graph/*.cpp
)

file(GLOB_RECURSE NPU_EXECUTOR_SOURCES
    ${TORCHAIR_SRC_DIR}/torchair/npu_graph_executor/npu_executor.cpp
    ${TORCHAIR_SRC_DIR}/torchair/npu_graph_executor/npu_graph_executor.cpp
)

add_executable(torchair_ut_main ${TEST_SOURCES})
target_compile_options(torchair_ut_main PRIVATE -O0 -g --coverage -fprofile-arcs -ftest-coverage)
target_link_options(torchair_ut_main PRIVATE -Wl,--copy-dt-needed-entries)

# todo: Add ${NPU_EXECUTOR_SOURCES} once it's stub ready
add_library(torchair_ut_lib SHARED ${LIB_SOURCES})
target_sources(torchair_ut_lib PRIVATE
    ${TORCHAIR_SRC_DIR}/torchair/core/npu_wrapper.cpp
)

target_include_directories(torchair_ut_lib PUBLIC
    ${TORCHAIR_SRC_DIR}/torchair
    ${TORCHAIR_SRC_DIR}/torchair/include
)
target_link_libraries(torchair_ut_lib PRIVATE
    Python3::Python             
    _abi_compat_ge_apis
    torch_nopython_libs
    ge_libs
    ascend_metadef_libs
    acl_libs
    hccl_libs
)

target_link_libraries(torchair_ut_main PRIVATE
    torchair_ut_lib
    Python3::Python             # <== 兜底
    gtest
    -lgcov -lrt -ldl -lutil -lpthread
)

add_custom_target(torchair_ut ALL
    COMMAND lcov -c -q -d ${CMAKE_BINARY_DIR}/torchair/torchair -o ut_p1.coverage
    COMMAND ./torchair_ut_main
    COMMAND lcov -c -q -d . -o ut_p2.coverage
    COMMAND lcov -q -o ut.coverage -a ut_p1.coverage -a ut_p2.coverage
    DEPENDS torchair_ut_main run_torchair_py_cases
    VERBATIM
)
