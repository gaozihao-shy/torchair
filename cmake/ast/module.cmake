include_guard()
add_library(ast_libs INTERFACE)

target_include_directories(ast_libs INTERFACE ${ASCEND_SDK_HEADERS_PATH}/include/ast/external/)

add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/_fake.cc
        COMMAND touch ${CMAKE_CURRENT_BINARY_DIR}/_fake.cc
)

set(fake_sources ${CMAKE_CURRENT_BINARY_DIR}/_fake.cc)

add_library(ast SHARED ${fake_sources})
target_link_libraries(ast_libs INTERFACE
        ast)

add_library(ast_stub SHARED ${fake_sources} ${CMAKE_CURRENT_LIST_DIR}/ast_stub.cpp)
target_compile_options(ast_stub PRIVATE -D_GLIBCXX_USE_CXX11_ABI=0)
target_link_libraries(ast PRIVATE ast_stub)
target_include_directories(ast_stub PRIVATE ${ASCEND_SDK_HEADERS_PATH}/include/ast/external/)