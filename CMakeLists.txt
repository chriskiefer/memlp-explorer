# Main CMakeLists.txt
cmake_minimum_required(VERSION 3.15)
project(MEMLPexplorer)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Collect all source files
file(GLOB MEMLP_SOURCES "memlp/*.cpp")

# Add the executable
add_executable(MEMLPexplorer main.cpp ${MEMLP_SOURCES})

# Include directories
target_include_directories(MEMLPexplorer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Compiler warnings
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(MEMLPexplorer PRIVATE -Wall -Wextra)
endif()