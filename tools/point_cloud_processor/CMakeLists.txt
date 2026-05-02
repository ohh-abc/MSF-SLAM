cmake_minimum_required(VERSION 3.10)
project(PointCloudProcessor)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# 只需要PCL的common, io, filters
find_package(PCL 1.10 REQUIRED COMPONENTS common io filters)

include_directories(
    ${PCL_INCLUDE_DIRS}
    include
)

link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

# 主程序
add_executable(process_pointcloud
    src/main.cpp
    src/PointCloudProcessor.cpp
)

target_link_libraries(process_pointcloud
    ${PCL_LIBRARIES}
)

message(STATUS "PCL version: ${PCL_VERSION}")
