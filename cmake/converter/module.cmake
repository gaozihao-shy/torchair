include_guard()

set(GENERATOR_SCRIPT_DIR ${TORCHAIR_SRC_DIR}/python/torchair/_ge_concrete_graph/ge_converter)
set(CONVERTER_OUTPUT_DIR ${GENERATOR_SCRIPT_DIR}/onetoone)

message(STATUS "GENERATOR_SCRIPT_DIR: ${GENERATOR_SCRIPT_DIR}")
message(STATUS "CONVERTER_OUTPUT_DIR: ${CONVERTER_OUTPUT_DIR}")
message(STATUS "CMAKE_CURRENT_LIST_DIR: ${CMAKE_CURRENT_LIST_DIR}")
message(STATUS "PYTHON_BIN_PATH: ${PYTHON_BIN_PATH}")

file(MAKE_DIRECTORY ${CONVERTER_OUTPUT_DIR})

set(YAML_INPUT_FILE ${GENERATOR_SCRIPT_DIR}/operators.yaml)
set(GENERATOR_SCRIPT ${GENERATOR_SCRIPT_DIR}/generate_converter.py)
message(STATUS "YAML_INPUT_FILE: ${YAML_INPUT_FILE}")
message(STATUS "GENERATOR_SCRIPT: ${GENERATOR_SCRIPT}")

if(NOT EXISTS ${YAML_INPUT_FILE})
    message(FATAL_ERROR "YAML input file not found: ${YAML_INPUT_FILE}")
endif()

if(NOT EXISTS ${GENERATOR_SCRIPT})
    message(FATAL_ERROR "Generator script not found: ${GENERATOR_SCRIPT}")
endif()

add_custom_command(
    OUTPUT ${CONVERTER_OUTPUT_DIR}/__init__.py
    COMMAND ${PYTHON_BIN_PATH} ${GENERATOR_SCRIPT}
            --yaml ${YAML_INPUT_FILE}
            --output ${CONVERTER_OUTPUT_DIR}
    DEPENDS ${YAML_INPUT_FILE} ${GENERATOR_SCRIPT}
    COMMENT "Generating AscendIR converter code from ${YAML_INPUT_FILE}"
    WORKING_DIRECTORY ${GENERATOR_SCRIPT_DIR}
    VERBATIM
)

add_custom_target(generate_ascendir_converter ALL
    DEPENDS ${CONVERTER_OUTPUT_DIR}/__init__.py
    VERBATIM
)