cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(
        CMAKE_CUDA_ARCHITECTURES native
        CACHE STRING "CUDA architectures; use native or a semicolon-separated list"
    )
endif()

project(ArborMesh VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
    set_property(
        CACHE CMAKE_BUILD_TYPE
        PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel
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
file(GLOB_RECURSE ARBORMESH_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)
list(FILTER ARBORMESH_SOURCES EXCLUDE REGEX "/ExportDmh[.]cu$")
list(FILTER ARBORMESH_SOURCES EXCLUDE REGEX "/src/mpi/")
list(FILTER ARBORMESH_SOURCES EXCLUDE REGEX "/(MultiGpuIbm3D[.]cu|WindowIbm3D[.]cpp|SplitClosure[.]cu|WindowChanges3D[.]cu|WindowZones[.]cu|PeerMemory[.]cpp)$")
# Preserve the CPU clipping order at coincident donor edges.
set_source_files_properties(src/2D/AdaptiveDonors.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
add_library(arbormesh STATIC ${ARBORMESH_SOURCES})
target_include_directories(arbormesh PUBLIC include)
target_link_libraries(arbormesh PUBLIC CUDA::cudart)
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
    target_link_libraries(arbormesh PRIVATE ZLIB::ZLIB)
    set_property(SOURCE src/io/reader/VtuReader.cpp APPEND PROPERTY
        COMPILE_DEFINITIONS ARBORMESH_HAVE_ZLIB)
endif()
target_compile_options(
    arbormesh
    PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
)

function(arbormesh_executable name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE arbormesh)
    target_compile_options(
        ${name}
        PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>"
    )
endfunction()

arbormesh_executable(arbormesh3d apps/ArborMesh3D.cu)
arbormesh_executable(arbormesh2d apps/ArborMesh2D.cu)
arbormesh_executable(arbormesh_iso apps/IsoSurface.cu)
find_package(Threads REQUIRED)
add_library(arbormesh_multigpu STATIC EXCLUDE_FROM_ALL
    src/3D/MultiGpuIbm3D.cu src/3D/WindowIbm3D.cpp src/3D/SplitClosure.cu src/3D/WindowChanges3D.cu
    src/3D/WindowZones.cu src/3D/PeerMemory.cpp)
add_library(arbormesh_dual ALIAS arbormesh_multigpu)
target_link_libraries(arbormesh_multigpu PUBLIC arbormesh PRIVATE Threads::Threads)
if(TARGET CUDA::cuda_driver)
    target_link_libraries(arbormesh_multigpu PRIVATE CUDA::cuda_driver)
    target_compile_definitions(arbormesh_multigpu PRIVATE ARBORMESH_DRIVER_VMM)
endif()
target_compile_options(arbormesh_multigpu PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")
arbormesh_executable(arbormesh_multi3d apps/ArborMeshMulti3D.cpp)
target_link_libraries(arbormesh_multi3d PRIVATE arbormesh_multigpu)
set_property(TARGET arbormesh_multi3d PROPERTY EXCLUDE_FROM_ALL YES)

option(ARBORMESH_ENABLE_MPI "Build distributed IBM mesh generation" OFF)
if(ARBORMESH_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    add_library(arbormesh_mpi STATIC src/mpi/MpiIbm3D.cpp src/mpi/RankFaces.cpp)
    target_link_libraries(arbormesh_mpi PUBLIC arbormesh_multigpu MPI::MPI_CXX)
    target_compile_options(arbormesh_mpi PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_definitions(arbormesh_mpi PRIVATE OMPI_SKIP_MPICXX=1 MPICH_SKIP_MPICXX=1)
    add_executable(arbormesh_mpi3d apps/ArborMeshMpi3D.cpp)
    target_link_libraries(arbormesh_mpi3d PRIVATE arbormesh_mpi)
    target_compile_definitions(arbormesh_mpi3d PRIVATE OMPI_SKIP_MPICXX=1 MPICH_SKIP_MPICXX=1)
    target_compile_options(arbormesh_mpi3d PRIVATE -Wall -Wextra -Wpedantic)
endif()

set(DMX_MESH_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/dmxMeshAPI"
    CACHE PATH "Directory containing dmx_mesh_api.h and libDmxMeshAPI.so")
option(ARBORMESH_ENABLE_DMH "Build the optional Foundation exporter when the SDK is available" ON)
if(ARBORMESH_ENABLE_DMH AND EXISTS "${DMX_MESH_API_DIR}/dmx_mesh_api.h" AND EXISTS "${DMX_MESH_API_DIR}/libDmxMeshAPI.so")
    add_library(DmxMeshAPI SHARED IMPORTED)
    set_target_properties(DmxMeshAPI PROPERTIES
        IMPORTED_LOCATION "${DMX_MESH_API_DIR}/libDmxMeshAPI.so"
        INTERFACE_INCLUDE_DIRECTORIES "${DMX_MESH_API_DIR}"
    )
    set_target_properties(arbormesh PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(arbormesh_foundation SHARED src/io/writer/ExportDmh.cu)
    set_property(TARGET arbormesh_foundation APPEND PROPERTY BUILD_RPATH "$ORIGIN")
    target_link_libraries(arbormesh_foundation PUBLIC arbormesh DmxMeshAPI)
    target_compile_options(arbormesh_foundation PRIVATE -Xcompiler=-Wall,-Wextra)

    target_compile_definitions(arbormesh3d PRIVATE ARBORMESH_FOUNDATION_EXPORT)
    add_dependencies(arbormesh3d arbormesh_foundation)
    target_link_libraries(arbormesh3d PRIVATE ${CMAKE_DL_LIBS})

    arbormesh_executable(arbormesh_dmh_dat apps/DmhExportDat.cu)
    target_link_libraries(arbormesh_dmh_dat PRIVATE arbormesh_foundation)
endif()

option(BUILD_TESTING "Build the ArborMesh test suite" OFF)
include(CTest)
if(BUILD_TESTING)
    # Hardware acceptance is opt-in. Never probe or occupy GPUs from CTest.
    if(ARBORMESH_ENABLE_MPI)
        add_executable(mpi_ibm_test EXCLUDE_FROM_ALL tests/MpiIbm3DTest.cpp)
        target_link_libraries(mpi_ibm_test PRIVATE arbormesh_mpi)
        target_compile_definitions(mpi_ibm_test PRIVATE OMPI_SKIP_MPICXX=1 MPICH_SKIP_MPICXX=1)
        target_compile_options(mpi_ibm_test PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    arbormesh_executable(multi_ibm_test tests/MultiGpuIbm3DTest.cu)
    target_link_libraries(multi_ibm_test PRIVATE arbormesh_multigpu)
    set_property(TARGET multi_ibm_test PROPERTY EXCLUDE_FROM_ALL YES)
    arbormesh_executable(window_ibm_test tests/WindowIbm3DTest.cpp)
    target_link_libraries(window_ibm_test PRIVATE arbormesh_multigpu)
    set_property(TARGET window_ibm_test PROPERTY EXCLUDE_FROM_ALL YES)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        foreach(tool IN ITEMS arbormesh_multi3d arbormesh_mpi3d)
            if(TARGET ${tool})
                target_compile_definitions(${tool} PRIVATE ARBORMESH_TRACE_ALLOCATIONS)
                target_link_options(${tool} PRIVATE "LINKER:--wrap=cudaMalloc" "LINKER:--wrap=cudaFree"
                                    "LINKER:--wrap=cudaMallocFromPoolAsync" "LINKER:--wrap=cudaFreeAsync")
            endif()
        endforeach()
    endif()
    arbormesh_executable(pitch_flow2d tests/PitchFlow2D.cu)
    arbormesh_executable(pitch3d tests/Pitch3D.cpp)
    arbormesh_executable(refinement_bench tests/RefinementBench3D.cu)
    arbormesh_executable(face_index_bench tests/FaceIndexBench3D.cu)
    arbormesh_executable(zone_bench tests/ZoneBench.cpp)
    arbormesh_executable(visibility_bench tests/VisibilityBench3D.cu)
    arbormesh_executable(proximity_bench tests/ProximityBench3D.cu)
    arbormesh_executable(surface_map_bench tests/SurfaceMapBench3D.cpp)
    arbormesh_executable(motion_field3d_test tests/MotionField3D.cu)
    add_test(NAME motion_field3d_test COMMAND motion_field3d_test)
    arbormesh_executable(pitch_overset3d tests/PitchOverset3D.cpp)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        arbormesh_executable(twin_motion3d tests/TwinMotion3D.cpp)
        target_link_options(twin_motion3d PRIVATE "LINKER:--wrap=cudaMalloc" "LINKER:--wrap=cudaFree")
    endif()
    arbormesh_executable(flow_field2d_test tests/FlowField2DTest.cu)
    add_test(NAME flow_field2d_test COMMAND flow_field2d_test)
    arbormesh_executable(motion2d_test tests/Motion2DTest.cpp)
    arbormesh_executable(device_motion2d_test tests/DeviceMotion2DTest.cu)
    arbormesh_executable(adaptive_motion_profile tests/AdaptiveMotionProfile.cpp)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME inline_vtu_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/inline_vtu.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/wall.vtu)
        add_test(NAME volume_interfaces_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/volume_interfaces.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/near-wall.vtu)
        add_test(NAME volume_quality_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/volume_quality.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/near-wall.vtu)
        add_test(NAME check_surface_cli_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_surface.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/wall.vtu)
        add_test(NAME vtu_encodings_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/vtu_encodings.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples $<BOOL:${ZLIB_FOUND}> 1)
        add_test(NAME vtu_encodings_host_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/vtu_encodings.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples $<BOOL:${ZLIB_FOUND}> 0)
        add_test(NAME cut_faces2d_cli_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cut_faces2d.py $<TARGET_FILE:arbormesh2d>)
        add_test(NAME seed_regions_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/seed_regions.py $<TARGET_FILE:arbormesh2d>
            $<TARGET_FILE:arbormesh3d> ${CMAKE_CURRENT_SOURCE_DIR}/examples)
        add_test(NAME output_paths_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/output_paths.py $<TARGET_FILE:arbormesh2d>
            $<TARGET_FILE:arbormesh3d> $<TARGET_FILE:arbormesh_iso> ${CMAKE_CURRENT_SOURCE_DIR}/examples)
        add_test(NAME root_counts_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/root_counts.py $<TARGET_FILE:arbormesh2d>
            $<TARGET_FILE:arbormesh3d> ${CMAKE_CURRENT_SOURCE_DIR}/examples)
        add_test(NAME background_quality_cli_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/background_quality.py $<TARGET_FILE:arbormesh2d>
            $<TARGET_FILE:arbormesh3d> ${CMAKE_CURRENT_SOURCE_DIR}/examples)
        arbormesh_executable(surface_output3d_test tests/SurfaceOutput3DTest.cpp)
        add_test(NAME surface_output3d_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_output3d.py $<TARGET_FILE:surface_output3d_test>)
        add_test(NAME sampling3d_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/sampling3d.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples)
        add_test(NAME periodic_cli3d_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/periodic3d.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples $<TARGET_EXISTS:arbormesh_foundation>)
        add_test(NAME optional_dmh_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/optional_dmh.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples $<TARGET_EXISTS:arbormesh_foundation>)
        add_test(NAME overset_motion3d_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/overset_motion3d.py $<TARGET_FILE:arbormesh3d>
            $<TARGET_FILE:pitch_overset3d> ${CMAKE_CURRENT_SOURCE_DIR}/examples/overset_pitch3d.py
            $<TARGET_EXISTS:arbormesh_foundation>)
        add_test(NAME fixed_motion3d_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/motion3d.py $<TARGET_FILE:arbormesh3d>
            $<TARGET_FILE:pitch3d> ${CMAKE_CURRENT_SOURCE_DIR}/examples/pitch3d.py $<TARGET_FILE:motion_field3d_test>)
        add_test(NAME deforming_motion_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/deforming_motion.py $<TARGET_FILE:arbormesh3d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples)
        add_test(NAME pitch_flow2d COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/flow2d.py
            $<TARGET_FILE:pitch_flow2d> ${CMAKE_CURRENT_SOURCE_DIR}/examples/pitch2d.py)
        add_test(NAME fixed_motion2d_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/motion2d.py $<TARGET_FILE:arbormesh2d>
            $<TARGET_FILE:motion2d_test> ${CMAKE_CURRENT_SOURCE_DIR}/examples/pitch2d.py
            $<TARGET_FILE:device_motion2d_test>)
        add_test(NAME motion_sizing2d_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/motion_sizing2d.py $<TARGET_FILE:arbormesh2d>)
        add_test(NAME overset2d_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/overset2d.py $<TARGET_FILE:arbormesh2d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/overset2d.xy)
        add_test(NAME periodic_cli2d_test COMMAND ${Python3_EXECUTABLE} -B
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/periodic2d.py $<TARGET_FILE:arbormesh2d>
            ${CMAKE_CURRENT_SOURCE_DIR}/examples)
    endif()
    if(TARGET arbormesh_foundation)
        arbormesh_executable(export_dmh_test tests/ExportDmhTest.cu)
        target_link_libraries(export_dmh_test PRIVATE arbormesh_foundation)
        add_test(NAME export_dmh_test COMMAND export_dmh_test)
    endif()
    foreach(test_name
        mesh_access3d_test:tests/MeshAccess3DTest.cu
        face_patches3d_test:tests/FacePatches3DTest.cu
        face_patch_scan_test:tests/FacePatchScan3D.cpp
        partition3d_test:tests/Partition3DTest.cpp
        rank_balance_test:tests/RankBalanceTest.cpp
        background_quality_test:tests/BackgroundQualityTest.cu
        cut_faces3d_test:tests/CutFaces3DTest.cu
        periodic3d_test:tests/Periodic3DTest.cu
        periodic2d_test:tests/Periodic2DTest.cu
        layer_front2d_test:tests/LayerFront2DTest.cpp
        leaf_map3d_test:tests/LeafMap3DTest.cu
        segment_hit3d_test:tests/SegmentHit3DTest.cu
        refinement3d_test:tests/Refinement3DTest.cu
        surface_frame3d_test:tests/SurfaceFrame3DTest.cu
        proximity3d_test:tests/Proximity3DTest.cu
        distance_band3d_test:tests/DistanceBand3DTest.cu
        surface_map3d_test:tests/SurfaceMap3DTest.cu
        shared_sites3d_test:tests/SharedSites3DTest.cu
        wall_extension_test:tests/WallExtensionTest.cu
        overset_test:tests/OversetTest.cu
        overset_coverage_test:tests/OversetCoverageTest.cu
        overset_donors_test:tests/OversetDonorsTest.cu
        overset_io_test:tests/OversetIOTest.cpp
        vtu_reader_test:tests/VtuReaderTest.cpp
        medial_points_test:tests/MedialPointsTest.cpp
        quadtree_test:tests/QuadTreeTest.cu
        stl_reader_test:tests/StlReaderTest.cpp
        surface_mesh_test:tests/SurfaceMeshTest.cpp
        surface_quality_test:tests/SurfaceQualityTest.cpp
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
        arbormesh_executable(${name} ${source})
        add_test(NAME ${name} COMMAND ${name})
    endforeach()
    # In-memory all-to-all reference. Does not require an MPI installation.
    target_sources(partition3d_test PRIVATE src/mpi/RankFaces.cpp)
    if(TARGET arbormesh_foundation)
        target_compile_definitions(overset_test PRIVATE ARBORMESH_FOUNDATION_EXPORT)
        target_link_libraries(overset_test PRIVATE arbormesh_foundation)
    endif()
endif()
