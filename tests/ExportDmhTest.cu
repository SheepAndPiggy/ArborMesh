#include "ExportDmh.hpp"
#include "OcTreeData.hpp"
#include "SurfaceData.hpp"
#include "VtuReader.hpp"
#include "dmx_mesh_api.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

DmxObjHandle cellWithId(DmxObjHandle mesh, DmxObjId id) {
    for (long long i = 0; i < dmxGetMeshObjCuboidsNumber(mesh); ++i) {
        const auto cell = dmxGetMeshObjCell(mesh, i);
        if (dmxGetCellId(cell) == id) return cell;
    }
    throw std::runtime_error("face references an unknown cuboid ID");
}

void checkConformalCorners(DmxObjHandle mesh) {
    // Foundation's Hex8 side tables and permutation codes, in VTK order.
    constexpr int faces[][4] = {
        {0, 3, 2, 1}, {0, 1, 5, 4}, {1, 2, 6, 5},
        {2, 3, 7, 6}, {3, 0, 4, 7}, {4, 5, 6, 7},
    };
    constexpr int vtkToBits[] = {0, 1, 3, 2, 4, 5, 7, 6};
    auto corners = [&](DmxObjId id, int side, int perm) {
        require(side >= 0 && side < 6 && perm >= 0 && perm < 8, "invalid conformal face code");
        double lo[3], hi[3];
        dmxGetCuboidGeometry(cellWithId(mesh, id), &lo[0], &hi[0], &lo[1], &hi[1], &lo[2], &hi[2]);
        std::array<std::array<double, 3>, 4> points;
        for (int k = 0; k < 4; ++k) {
            const int index = (perm / 2 + ((perm % 2 == 0) ? k : 4 - k)) % 4;
            const int bits = vtkToBits[faces[side][index]];
            for (int axis = 0; axis < 3; ++axis) points[k][axis] = (bits & (1 << axis)) ? hi[axis] : lo[axis];
        }
        return points;
    };
    for (int i = 0; i < 12; ++i) {
        DmxObjId a, b;
        int sideA, sideB, permA, permB;
        dmxGetConformalConnectivityParam(dmxGetMeshObjConformalConnectivity(mesh, i),
                                         &a, &sideA, &permA, &b, &sideB, &permB);
        require(a != b && corners(a, sideA, permA) == corners(b, sideB, permB),
                "conformal face permutations pair different world-space corners");
    }
}

void testExport() {
    // Two anisotropic roots with the first split, so the interface owns four
    // ordered quadrants. The wall spans the domain and its distance varies
    // in all three axes, so swapping the solution-point ordering is visible.
    octree::OcTreeData tree({{0, 0, 0}, {4, 3, 1}}, {2, 3, 1});
    gpu::DeviceArray<std::uint8_t> split;
    split.upload(std::vector<std::uint8_t>{1, 0});
    tree.splitLeaves(split.data());
    tree.classifyZones({0.25, 0.5, 0.25});
    mesh::Geometry wall;
    wall.positions = {{-10, -10, 10.25}, {10, -10, 0.25}, {10, 10, -9.75}, {-10, 10, 0.25}};
    wall.triangles = {{0, 1, 2}, {0, 2, 3}};

    char scratch[] = "/tmp/meshrefine-foundation.XXXXXX";
    require(mkdtemp(scratch) != nullptr, "mkdtemp failed");
    const std::filesystem::path out = scratch;
    foundation::exportDmh(out, tree, wall);
    const auto meshPath = out / "mesh.dmh";
    const std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> mesh(
        dmxReadMeshObjectFromFile(meshPath.c_str()), dmxDestroyMeshObject);
    require(mesh != nullptr, "Foundation could not read the mesh");
    require(dmxGetMeshObjCuboidsNumber(mesh.get()) == 9, "wrong number of cuboids");
    require(dmxGetMeshObjConformalConnectivityNumber(mesh.get()) == 12, "wrong conformal count");
    checkConformalCorners(mesh.get());
    require(dmxGetMeshObjNonConformalConnectivityNumber(mesh.get()) == 4, "missing coarse/fine quadrant");
    require(dmxGetMeshObjBoundaryConnectivityNumber(mesh.get()) == 25, "wrong exterior face count");
    std::array<int, 7> bcCounts{};
    constexpr int bcToSide[] = {-1, 4, 2, 1, 3, 0, 5};
    for (int i = 0; i < 25; ++i) {
        DmxObjId id;
        int side, type, bc;
        dmxGetBoundaryConnectivityParam(dmxGetMeshObjBoundaryConnectivity(mesh.get(), i),
                                         &id, &side, &type, &bc);
        require(bc >= 1 && bc <= 6 && side == bcToSide[bc] && type == bc, "wrong outer boundary tags");
        ++bcCounts[bc];
    }
    require(bcCounts == std::array<int, 7>{0, 4, 1, 5, 5, 5, 5}, "wrong counts by boundary");
    for (int quadrant = 0; quadrant < 4; ++quadrant) {
        DmxObjId coarse, fine;
        int cSide, fSide, position;
        dmxGetNonConformalConnectivityParam(dmxGetMeshObjNonConformalConnectivity(mesh.get(), quadrant),
                                             &coarse, &cSide, &fine, &fSide, &position);
        require(cSide == 4 && fSide == 2 && position == quadrant, "wrong orientation/order on coarse face");
        const auto small = cellWithId(mesh.get(), fine);
        double x0, x1, y0, y1, z0, z1;
        dmxGetCuboidGeometry(small, &x0, &x1, &y0, &y1, &z0, &z1);
        require(x1 == 2 && y0 == (quadrant == 0 || quadrant == 3 ? 1.5 : 0) &&
                z0 == (quadrant >= 2 ? 0.5 : 0), "fine cell assigned to wrong quadrant");
    }
    std::ifstream xml(out / "FluidZone.vtu");
    const std::string vtu((std::istreambuf_iterator<char>(xml)), {});
    require(vtu.find(R"(format="ascii")") != std::string::npos, "missing ASCII VTU");

    const auto readWall = mesh::readVtu((out / "geom.vtu").string());
    require(readWall.geometry.triangles.size() == 2, "Foundation wall VTU cannot be read back");
    surface::SurfaceData surface(readWall);
    for (const int order : {1, 3, 4, 7}) {
        const auto path = out / ("order" + std::to_string(order) + ".dmh.dat");
        foundation::exportDat(meshPath, path, surface, order);
        const std::unique_ptr<void, decltype(&dmhDestroyDat)> dat(dmhReadDatFromFile(path.c_str()), dmhDestroyDat);
        require(dat != nullptr, "Foundation could not read the DAT");
        require(dmhGetReconstructionOrder(dat.get()) == order, "wrong DAT order");
        require(dmhGetElemLocalNum(dat.get()) == 9 && dmhGetEquationDataNumber(dat.get()) == 1,
                "wrong DAT shape");
        const auto count = (order + 1) * (order + 1) * (order + 1);
        for (int i = 0; i < 9; ++i) {
            const auto cell = dmxGetMeshObjCell(mesh.get(), i);
            for (int p = 0; p < count; ++p) {
                double x, y, z, value;
                dmhGetCellSolutionPointLocation(dat.get(), cell, p, &x, &y, &z);
                dmhGetCellSolutionPointEquationData(dat.get(), i, p, 0, &value);
                const double distance = std::abs(x + y + 2 * z - 0.5) / std::sqrt(6.0);
                require(std::abs(value - distance) < 1e-6, "incorrect solution-point wall distance or layout");
            }
        }
    }

    const std::unique_ptr<void, decltype(&dmxDestroyMeshContext)> mixedContext(
        dmxCreateMeshContext(), dmxDestroyMeshContext);
    const auto cuboid = dmxAddMeshContextCuboidCell(mixedContext.get());
    dmxSetCuboidGeometry(cuboid, 0, 1, 0, 1, 0, 1);
    const auto tetra = dmxAddMeshContextTetraK2Cell(mixedContext.get());
    require(cuboid && tetra, "cannot create mixed DMH fixture");
    const std::unique_ptr<void, decltype(&dmxDestroyMeshObject)> mixed(
        dmxConvertMeshContextToMeshObject(mixedContext.get()), dmxDestroyMeshObject);
    require(mixed != nullptr, "cannot convert mixed DMH fixture");
    dmxWriteMeshObjectToFile(mixed.get(), (out / "mixed.dmh").c_str());
    bool rejected = false;
    try {
        foundation::exportDat(out / "mixed.dmh", out / "mixed.dmh.dat", surface, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && !std::filesystem::exists(out / "mixed.dmh.dat"), "DAT accepted a mesh containing TetraK2");
}
}  // namespace

int main() {
    try {
        testExport();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
