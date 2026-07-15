cmake_minimum_required(VERSION 3.20)

project(RLHFast VERSION 0.1.0 LANGUAGES CXX)

option(RLHFAST_BUILD_PYTHON "Build Python bindings" OFF)
option(RLHFAST_BUILD_TESTS "Build C++ tests" OFF)
option(RLHFAST_USE_CUDA_ONNXRUNTIME "Fetch the CUDA-capable ONNX Runtime package" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MINGW)
    # Statically link the C++ runtime: on a dev machine with more than one
    # MinGW toolchain on PATH (e.g. Git for Windows' bundled mingw64), the
    # dynamic loader can resolve libstdc++-6.dll to a build that doesn't
    # match the compiler that produced these binaries, corrupting memory at
    # runtime inside anything that touches STL internals across the DLL
    # boundary (observed as a segfault inside sentencepiece's file loading).
    add_link_options(-static-libgcc -static-libstdc++)
endif()

# Pinned to match the onnxruntime version installed in the Python environment
# (see pyproject.toml / requirements) so C++ and Python parity checks aren't
# confounded by comparing across different ONNX Runtime releases.
set(RLHFAST_ONNXRUNTIME_VERSION "1.26.0" CACHE STRING "ONNX Runtime release to fetch")

if(WIN32)
    if(RLHFAST_USE_CUDA_ONNXRUNTIME)
        set(_rlhfast_ort_platform "win-x64-gpu")
    else()
        set(_rlhfast_ort_platform "win-x64")
    endif()
    set(_rlhfast_ort_archive_ext "zip")
elseif(APPLE)
    set(_rlhfast_ort_platform "osx-universal2")
    set(_rlhfast_ort_archive_ext "tgz")
else()
    if(RLHFAST_USE_CUDA_ONNXRUNTIME)
        set(_rlhfast_ort_platform "linux-x64-gpu")
    else()
        set(_rlhfast_ort_platform "linux-x64")
    endif()
    set(_rlhfast_ort_archive_ext "tgz")
endif()

include(FetchContent)
FetchContent_Declare(
    onnxruntime_dist
    URL "https://github.com/microsoft/onnxruntime/releases/download/v${RLHFAST_ONNXRUNTIME_VERSION}/onnxruntime-${_rlhfast_ort_platform}-${RLHFAST_ONNXRUNTIME_VERSION}.${_rlhfast_ort_archive_ext}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(onnxruntime_dist)

add_library(onnxruntime SHARED IMPORTED GLOBAL)
if(WIN32)
    set_target_properties(onnxruntime PROPERTIES
        IMPORTED_IMPLIB "${onnxruntime_dist_SOURCE_DIR}/lib/onnxruntime.lib"
        IMPORTED_LOCATION "${onnxruntime_dist_SOURCE_DIR}/lib/onnxruntime.dll"
        INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_dist_SOURCE_DIR}/include"
    )
elseif(APPLE)
    set_target_properties(onnxruntime PROPERTIES
        IMPORTED_LOCATION "${onnxruntime_dist_SOURCE_DIR}/lib/libonnxruntime.dylib"
        INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_dist_SOURCE_DIR}/include"
    )
else()
    set_target_properties(onnxruntime PROPERTIES
        IMPORTED_LOCATION "${onnxruntime_dist_SOURCE_DIR}/lib/libonnxruntime.so"
        INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_dist_SOURCE_DIR}/include"
    )
endif()
set(RLHFAST_ONNXRUNTIME_SHARED_LIB "${onnxruntime_dist_SOURCE_DIR}/lib/onnxruntime.dll")

# GPU package ships extra provider DLLs that need to sit next to the exe.
# CUDA/cuDNN themselves still need to be on PATH separately, see docs/cuda_setup.md.
if(RLHFAST_USE_CUDA_ONNXRUNTIME)
    file(GLOB RLHFAST_ONNXRUNTIME_PROVIDER_DLLS "${onnxruntime_dist_SOURCE_DIR}/lib/*.dll")
else()
    set(RLHFAST_ONNXRUNTIME_PROVIDER_DLLS "")
endif()

# The native C++ tokenizer must reproduce the model's real vocabulary, so it
# links Google's sentencepiece library directly against the same spm.model
# the export pipeline copies alongside the ONNX graph (see
# models/export_scripts/export_openassistant_deberta_v3.py), rather than
# reimplementing SentencePiece segmentation by hand.
set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
set(SPM_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    sentencepiece
    URL "https://github.com/google/sentencepiece/archive/refs/tags/v0.2.0.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(sentencepiece)

add_subdirectory(cpp)
