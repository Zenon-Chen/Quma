# SPDX-License-Identifier: LicenseRef-MITNC-1.0
cmake_minimum_required(VERSION 3.20)
project(quma_gfx90c VERSION 0.2.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(QUMA_BUILD_TESTS "Build host-core and engine unit tests" ON)
option(QUMA_ENABLE_KFD "Enable zero-dependency Linux /dev/kfd backend" ON)
option(QUMA_ENABLE_HIP_WIN "Enable zero-SDK Windows dynamic amdhip64.dll backend" ON)

add_library(quma_core INTERFACE)
target_include_directories(quma_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(UNIX)
    target_compile_options(quma_core INTERFACE -O3 -Wall -Wextra -Wpedantic)
    target_link_libraries(quma_core INTERFACE pthread)
    if(NOT APPLE AND QUMA_ENABLE_KFD)
        target_compile_definitions(quma_core INTERFACE QUMA_HAVE_KFD=1)
    endif()
elseif(WIN32)
    target_compile_definitions(quma_core INTERFACE _CRT_SECURE_NO_WARNINGS)
    if(MSVC)
        target_compile_options(quma_core INTERFACE /utf-8)
    endif()
    if(QUMA_ENABLE_HIP_WIN)
        target_compile_definitions(quma_core INTERFACE QUMA_HAVE_HIP_WIN=1)
    endif()
endif()

add_library(quma_engine STATIC src/quma_engine.cpp)
target_link_libraries(quma_engine PUBLIC quma_core)

add_executable(quma-cli src/main.cpp)
target_link_libraries(quma-cli PRIVATE quma_engine)

if(QUMA_BUILD_TESTS)
    add_executable(test_host_core tests/test_host_core.cpp)
    target_link_libraries(test_host_core PRIVATE quma_core)

    add_executable(test_engine_mock tests/test_engine_mock.cpp)
    target_link_libraries(test_engine_mock PRIVATE quma_engine)

    if(WIN32 AND QUMA_ENABLE_HIP_WIN)
        add_executable(test_hip_win tests/test_hip_win.cpp)
        target_link_libraries(test_hip_win PRIVATE quma_core)
    endif()
endif()
