include_guard()
add_library(ast_libs INTERFACE)

target_include_directories(ast_libs INTERFACE ${ASCEND_SDK_HEADERS_PATH}/include/ast/external/)

add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/_fake.cc
        COMMAND touch ${CMAKE_CURRENT_BINARY_DIR}/_fake.cc
)

set(fake_sources ${CMAKE_CURRENT_BINARY_DIR}/_fake.cc)

add_library(ascend_tensor SHARED ${fake_sources})
target_link_libraries(ast_libs INTERFACE
        ascend_tensor)
