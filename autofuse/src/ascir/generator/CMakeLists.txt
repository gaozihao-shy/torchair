add_library(ascir_register STATIC
        ascir_register.cpp
        ascir_registry.cpp
        generator.cpp
)
target_compile_options(ascir_register PRIVATE "-fPIC")
target_link_libraries(ascir_register graph_base)

add_library(ascir_builtin_ops SHARED ascir_builtin_ops.cpp)
target_link_libraries(ascir_builtin_ops PRIVATE ascir_register)

