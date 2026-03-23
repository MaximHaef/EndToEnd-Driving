cmake_minimum_required(VERSION 3.20)
project(interfaces)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

if(POLICY CMP0148)
  cmake_policy(SET CMP0148 OLD)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)


# interface generation
rosidl_generate_interfaces(
  ${PROJECT_NAME}
  
  msg/VehicleControlCmd.msg

  DEPENDENCIES 
  std_msgs
)



ament_package()