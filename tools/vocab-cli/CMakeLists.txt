set(TARGET llama-vocab-cli)

add_executable(${TARGET}
    main.cpp
    src/llama-vocab-core.cpp
)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

if (LLAMA_BUILD_TESTS)
    add_test(
        NAME test-vocab-cli-info
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND $<TARGET_FILE:${TARGET}> ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf info)
    set_property(TEST test-vocab-cli-info PROPERTY LABELS tools)

    add_test(
        NAME test-vocab-cli-json
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        COMMAND $<TARGET_FILE:${TARGET}> ${PROJECT_SOURCE_DIR}/tests/data/vocab-cli.json list --limit 4)
    set_property(TEST test-vocab-cli-json PROPERTY LABELS tools)
endif()
