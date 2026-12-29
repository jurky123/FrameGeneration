cmake_minimum_required(VERSION 3.24)
project(QuadRT LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
add_subdirectory(gpu)
if(WIN32)
  add_library(quad SHARED runtime/interop.cpp runtime/sequence.cu)
  set_property(SOURCE runtime/interop.cpp APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/runtime/raster.hpp;${CMAKE_CURRENT_SOURCE_DIR}/runtime/textures.hpp")
  target_compile_features(quad PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(quad PRIVATE geometry_fg CUDA::cuda_driver d3d12 dxgi dxguid d3dcompiler user32)
endif()
# Separate modules keep the original kernel ABI and MMA tile layouts.
set(FG_SM 89 CACHE STRING "FP8 compute capability without a dot")
foreach(name front warp s2 wide dual resolve)
  set(out "${CMAKE_BINARY_DIR}/sr/${name}.ptx")
  add_custom_command(OUTPUT "${out}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/sr"
      COMMAND ${CMAKE_CUDA_COMPILER} -std=c++17 -arch=sm_${FG_SM} --ptx
              "${CMAKE_CURRENT_SOURCE_DIR}/sr/${name}.cu" -o "${out}"
      DEPENDS sr/${name}.cu VERBATIM)
  list(APPEND modules "${out}")
endforeach()
add_custom_target(sr ALL DEPENDS ${modules})
