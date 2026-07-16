add_library(rlhfast_core
    core/engine.cpp
    tokenization/simple_tokenizer.cpp
    tokenization/sentencepiece_tokenizer.cpp
    tokenization/wordpiece_tokenizer.cpp
    backends/onnx/onnx_reward_backend.cpp
    service/http_server.cpp
)

target_include_directories(rlhfast_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${sentencepiece_SOURCE_DIR}/src
)
target_link_libraries(rlhfast_core PUBLIC onnxruntime sentencepiece-static)

# ONNX Runtime ships as a shared library; targets that end up running need
# onnxruntime.dll next to their executable to resolve it at load time.
function(rlhfast_copy_onnxruntime_dll target)
    if(WIN32)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${RLHFAST_ONNXRUNTIME_SHARED_LIB}" "$<TARGET_FILE_DIR:${target}>"
        )
        if(RLHFAST_USE_CUDA_ONNXRUNTIME)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${RLHFAST_ONNXRUNTIME_PROVIDER_DLLS} "$<TARGET_FILE_DIR:${target}>"
            )
        endif()
    endif()
endfunction()

add_executable(rlhfast_benchmark benchmarks/benchmark_main.cpp)
target_link_libraries(rlhfast_benchmark PRIVATE rlhfast_core)
rlhfast_copy_onnxruntime_dll(rlhfast_benchmark)

add_executable(rlhfast_parity_check tools/parity_check_main.cpp)
target_link_libraries(rlhfast_parity_check PRIVATE rlhfast_core)
rlhfast_copy_onnxruntime_dll(rlhfast_parity_check)

add_executable(rlhfast_tokenizer_bench tools/tokenizer_bench_main.cpp)
target_link_libraries(rlhfast_tokenizer_bench PRIVATE rlhfast_core)
rlhfast_copy_onnxruntime_dll(rlhfast_tokenizer_bench)

add_executable(rlhfast_wordpiece_check tools/wordpiece_check_main.cpp)
target_link_libraries(rlhfast_wordpiece_check PRIVATE rlhfast_core)
rlhfast_copy_onnxruntime_dll(rlhfast_wordpiece_check)

if(RLHFAST_BUILD_TESTS)
    enable_testing()
    add_executable(rlhfast_smoke_test tests/smoke_test.cpp)
    target_link_libraries(rlhfast_smoke_test PRIVATE rlhfast_core)
    rlhfast_copy_onnxruntime_dll(rlhfast_smoke_test)
    add_test(NAME rlhfast_smoke_test COMMAND rlhfast_smoke_test)
endif()
