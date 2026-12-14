cmake_minimum_required(VERSION 3.18)
project(roboeden_vamp_bindings LANGUAGES C CXX)
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include("${GENERATED_DIR}/sources.cmake")

# All binding implementations are upstream files, instantiated on published headers.
add_library(vamp_dependencies STATIC
    "${VENDOR_DIR}/SIMDxorshift/src/simdxorshift128plus.c"
    "${VENDOR_DIR}/SIMDxorshift/src/xorshift128plus.c"
    "${VENDOR_DIR}/cddlib/lib-src/cddcore.c"
    "${VENDOR_DIR}/cddlib/lib-src/cddlp.c"
    "${VENDOR_DIR}/cddlib/lib-src/cddmp.c"
    "${VENDOR_DIR}/cddlib/lib-src/cddio.c"
    "${VENDOR_DIR}/cddlib/lib-src/cddlib.c"
    "${VENDOR_DIR}/cddlib/lib-src/cddproj.c"
    "${VENDOR_DIR}/cddlib/lib-src/setoper.c")
target_include_directories(vamp_dependencies PRIVATE
    "${VENDOR_DIR}/SIMDxorshift/include" "${VENDOR_DIR}/cddlib/lib-src")
target_compile_options(vamp_dependencies PRIVATE -mavx2 -mfma)
get_target_property(dependency_sources vamp_dependencies SOURCES)
set_source_files_properties(${dependency_sources} PROPERTIES
    OBJECT_DEPENDS "${GENERATED_DIR}/kernel_dependencies.hh")

# Geometry kernels do not depend on nanobind's per-module domain. Their stable
# object target survives binding/source fingerprint changes in this workspace.
add_library(vamp_kernels OBJECT ${KERNEL_SOURCES})
set_target_properties(vamp_kernels PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_include_directories(vamp_kernels PRIVATE
    "${GENERATED_DIR}" "${VAMP_SOURCE}/src/impl" "${EIGEN_INCLUDE}"
    "${VENDOR_DIR}/nigh/src" "${VENDOR_DIR}/pdqsort"
    "${VENDOR_DIR}/SIMDxorshift/include" "${VENDOR_DIR}/cddlib/lib-src")
target_compile_options(vamp_kernels PRIVATE
    -mavx2 -mfma -mbmi2 -Wno-ignored-attributes -Wno-sign-compare)

# Separate nanobind domain permits coexistence with the installed vamp wheel.
nanobind_add_module(${MODULE_NAME} NB_STATIC NOMINSIZE NB_DOMAIN ${MODULE_NAME}
    ${ROBOT_SOURCES} "${GENERATED_DIR}/module.cc"
    "${VAMP_SOURCE}/src/impl/vamp/bindings/python/environment.cc"
    "${VAMP_SOURCE}/src/impl/vamp/bindings/python/settings.cc")
get_target_property(nanobind_sources nanobind-static SOURCES)
set_source_files_properties(${nanobind_sources} PROPERTIES
    OBJECT_DEPENDS "${GENERATED_DIR}/binding_dependencies.hh")
target_include_directories(${MODULE_NAME} PRIVATE
    "${GENERATED_DIR}" "${VAMP_SOURCE}/src/impl" "${EIGEN_INCLUDE}"
    "${VENDOR_DIR}/nigh/src" "${VENDOR_DIR}/pdqsort"
    "${VENDOR_DIR}/SIMDxorshift/include" "${VENDOR_DIR}/cddlib/lib-src")
target_compile_options(${MODULE_NAME} PRIVATE
    -mavx2 -mfma -mbmi2 -Wno-ignored-attributes -Wno-sign-compare)
target_link_libraries(${MODULE_NAME} PRIVATE vamp_dependencies vamp_kernels)
set_target_properties(${MODULE_NAME} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${GENERATED_DIR}")

set(SCENE_SRC "${VAMP_SOURCE}/src/impl/vamp/collision/scene.cc")
target_sources(${MODULE_NAME} PRIVATE "${SCENE_SRC}")
set_source_files_properties("${SCENE_SRC}" PROPERTIES COMPILE_OPTIONS "-O3")
