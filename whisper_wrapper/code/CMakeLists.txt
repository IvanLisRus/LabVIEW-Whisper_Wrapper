cmake_minimum_required(VERSION 3.16)
project(whisper_wrapper LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Собираем whisper.cpp статически и без лишних утилит
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)

# Строго CPU
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_HIP OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)

# Оптимизации x64 CPU с сохранением переносимости между разными ПК
set(GGML_AVX ON CACHE BOOL "" FORCE)
set(GGML_AVX2 ON CACHE BOOL "" FORCE)
set(GGML_FMA ON CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

# Статический рантайм MSVC (библиотека не будет требовать vcruntime140.dll)
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Путь к сабмодулю в корне репозитория
set(WHISPER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/whisper.cpp")
add_subdirectory(${WHISPER_ROOT} whisper_build)

add_library(whisper_wrapper SHARED
    wrapper.cpp
    wrapper.h
)

target_include_directories(whisper_wrapper PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${WHISPER_ROOT}/include
    ${WHISPER_ROOT}/ggml/include
    ${WHISPER_ROOT}/examples
)

target_link_libraries(whisper_wrapper PRIVATE whisper)

# Статическая линковка стандартной библиотеки C++ для Linux
if(UNIX AND NOT APPLE)
    target_link_options(whisper_wrapper PRIVATE -static-libgcc -static-libstdc++)
endif()

# Складываем готовые бинарники строго в целевые папки
if(WIN32)
    set_target_properties(whisper_wrapper PROPERTIES
        PREFIX ""
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../x64_windows"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/../x64_windows"
    )
else()
    set_target_properties(whisper_wrapper PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../x64_linux"
    )
endif()

