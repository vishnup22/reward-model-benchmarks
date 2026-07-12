add_library(rlhfast_core
    core/engine.cpp
    tokenization/simple_tokenizer.cpp
    backends/onnx/onnx_reward_backend.cpp
    service/http_server.cpp
)

target_include_directories(rlhfast_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(rlhfast_benchmark benchmarks/benchmark_main.cpp)
target_link_libraries(rlhfast_benchmark PRIVATE rlhfast_core)

if(RLHFAST_BUILD_TESTS)
    enable_testing()
    add_executable(rlhfast_smoke_test tests/smoke_test.cpp)
    target_link_libraries(rlhfast_smoke_test PRIVATE rlhfast_core)
    add_test(NAME rlhfast_smoke_test COMMAND rlhfast_smoke_test)
endif()
