add_subdirectory(ascir)

add_executable(test_main test_main.cpp)
target_link_libraries(test_main PRIVATE
    test_ascir
    GTest::Main)

gtest_discover_tests(test_main)
