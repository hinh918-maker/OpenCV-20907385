cmake_minimum_required(VERSION 3.10)
project(armor_detect)

set(CMAKE_CXX_STANDARD 14)

find_package(OpenCV REQUIRED)

include_directories(include)

add_executable(armor_detect
    src/main.cpp
    src/armor_detector.cpp
)

target_link_libraries(armor_detect ${OpenCV_LIBS})