add_library(e2e SHARED
    ./e2e_load_abs_store.cpp
    )
target_link_libraries(e2e PUBLIC
    ascir
    )
target_include_directories(e2e PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    )

add_library(test_e2e OBJECT
    test_e2e_load_abs_store.cpp
    )
target_link_libraries(test_e2e
    e2e
    autofuse
    GTest::gtest
    )
