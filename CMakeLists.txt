cmake_minimum_required(VERSION 3.24)

project(MeshRefineCUDA VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
    set_property(
        CACHE CMAKE_BUILD_TYPE
        PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel
    )
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(
        CMAKE_CUDA_ARCHITECTURES native
        CACHE STRING "CUDA architectures; use native or a semicolon-separated list"
    )
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)

# Shared mesh library: every source under src/ (apps/ and tests/ hold the
# entry points with main()).
file(GLOB_RECURSE MESHREFINE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)
list(FILTER MESHREFINE_SOURCES EXCLUDE REGEX "/ExportDmh[.]cu$")
add_library(meshrefine STATIC ${MESHREFINE_SOURCES})
target_include_directories(meshrefine PUBLIC include)
target_link_libraries(meshrefine PUBLIC CUDA::cudart)
target_compile_options(
    meshrefine
    PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)

function(meshrefine_executable name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE meshrefine)
    target_compile_options(
        ${name}
        PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
    )
endfunction()

meshrefine_executable(octree_to_vtu apps/OcTreeToVtu.cu)
meshrefine_executable(octree_pipeline apps/OcTreePipeline.cu)
meshrefine_executable(quadtree_to_vtu apps/QuadTreeToVtu.cu)
meshrefine_executable(dat_isosurface apps/DatIsoSurface.cu)

set(DMX_MESH_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/dmxMeshAPI"
    CACHE PATH "Directory containing dmx_mesh_api.h and libDmxMeshAPI.so")
if(EXISTS "${DMX_MESH_API_DIR}/dmx_mesh_api.h" AND EXISTS "${DMX_MESH_API_DIR}/libDmxMeshAPI.so")
    add_library(DmxMeshAPI SHARED IMPORTED)
    set_target_properties(DmxMeshAPI PROPERTIES
        IMPORTED_LOCATION "${DMX_MESH_API_DIR}/libDmxMeshAPI.so"
        INTERFACE_INCLUDE_DIRECTORIES "${DMX_MESH_API_DIR}"
    )
    add_library(meshrefine_foundation STATIC src/io/writer/ExportDmh.cu)
    target_link_libraries(meshrefine_foundation PUBLIC meshrefine DmxMeshAPI)
    target_compile_options(meshrefine_foundation PRIVATE -Xcompiler=-Wall,-Wextra)

    target_compile_definitions(octree_to_vtu PRIVATE MESHREFINE_FOUNDATION_EXPORT)
    target_link_libraries(octree_to_vtu PRIVATE meshrefine_foundation)

    meshrefine_executable(octree_export_dmh apps/OcTreeToVtu.cu)
    target_compile_definitions(octree_export_dmh PRIVATE MESHREFINE_FOUNDATION_EXPORT MESHREFINE_DMH_DEFAULT)
    target_link_libraries(octree_export_dmh PRIVATE meshrefine_foundation)

    meshrefine_executable(octree_export_dat apps/OctreeExportDat.cu)
    target_link_libraries(octree_export_dat PRIVATE meshrefine_foundation)
endif()

include(CTest)
if(BUILD_TESTING)
    if(TARGET meshrefine_foundation)
        meshrefine_executable(export_dmh_test tests/ExportDmhTest.cu)
        target_link_libraries(export_dmh_test PRIVATE meshrefine_foundation)
        add_test(NAME export_dmh_test COMMAND export_dmh_test)
    endif()
    foreach(test_name
        overset_test:tests/OversetTest.cu
        overset_coverage_test:tests/OversetCoverageTest.cu
        overset_donors_test:tests/OversetDonorsTest.cu
        overset_io_test:tests/OversetIOTest.cpp
        vtu_reader_test:tests/VtuReaderTest.cpp
        medial_points_test:tests/MedialPointsTest.cpp
        quadtree_test:tests/QuadTreeTest.cu
        stl_reader_test:tests/StlReaderTest.cpp
        surface_mesh_test:tests/SurfaceMeshTest.cpp
        vtu_writer_test:tests/VtuWriterTest.cpp
        stl_writer_test:tests/StlWriterTest.cpp
        surface_data_test:tests/SurfaceDataTest.cu
        medial_axis_test:tests/MedialAxisTest.cu
        surface_curvature_test:tests/SurfaceCurvatureTest.cu
        size_field_test:tests/SizeFieldTest.cu
        feature_tree_test:tests/FeatureTreeTest.cu
        octree_data_test:tests/OcTreeDataTest.cu
        zone_classification_test:tests/ZoneClassificationTest.cu
        refine_region_test:tests/RefineRegionTest.cu
        wall_distance_test:tests/WallDistanceTest.cu
    )
        string(REPLACE ":" ";" pair ${test_name})
        list(GET pair 0 name)
        list(GET pair 1 source)
        meshrefine_executable(${name} ${source})
        add_test(NAME ${name} COMMAND ${name})
    endforeach()
    if(TARGET meshrefine_foundation)
        target_compile_definitions(overset_test PRIVATE MESHREFINE_FOUNDATION_EXPORT)
        target_link_libraries(overset_test PRIVATE meshrefine_foundation)
    endif()
endif()
