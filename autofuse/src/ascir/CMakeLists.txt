add_library(ascir
    ascir.cpp
    ext_graph.cpp)

target_include_directories(ascir PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ascir
    graph graph_base)
