#include "Overset.hpp"
#include "TecplotDat.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

overset::Background background() {
    mesh::VolumeData data;
    data.points = {0,0,0, 1,0,0, 1,1,0, 0,1,0, 0,0,1, 1,0,1, 1,1,1, 0,1,1,
                   2,0,0, 2,1,0, 2,0,1, 2,1,1};
    data.connectivity = {0,1,2,3,4,5,6,7, 1,8,9,2,5,10,11,6};
    data.level = {1, 2};
    data.zone = {0, 0};
    data.boundaryMask = {0, 0};
    data.pointDistance.assign(12, 0.25);
    overset::Background bg;
    bg.mesh = mesh::VolumeMesh(std::move(data));
    bg.topBlock = {0, 2};
    return bg;
}

void roundTrip(const std::filesystem::path& directory) {
    const auto bg = background();
    std::vector<overset::Block> blocks(2);
    auto& first = blocks[0].volume;
    first.types = {29, 24};
    first.offsets = {0, 27, 37};
    for (unsigned i = 0; i < 37; ++i) {
        first.points.push_back({double(i % 3), double((i / 3) % 3), double(i / 9)});
        first.pointDistance.push_back(i + 0.5);
        first.connectivity.push_back(36 - i);
    }
    auto& second = blocks[1].volume;
    second.types = {10, 12};
    second.offsets = {0, 4, 12};
    second.points.assign(first.points.begin(), first.points.begin() + 8);
    second.connectivity = {0,1,2,4, 0,1,2,3,4,5,6,7};
    second.pointDistance.assign(8, 1.25);

    for (bool ascii : {false, true}) {
        const auto file = directory / (ascii ? "ascii.vtu" : "raw.vtu");
        overset::writeVtu(file, bg, blocks, ascii);
        const auto result = overset::readVolume(file);
        check(result.types == std::vector<std::uint8_t>{12,12,29,24,10,12}, "cell types");
        check(result.offsets == std::vector<std::uint32_t>{0,8,16,43,53,57,65}, "cell offsets");
        check(result.points.size() == 57 && result.points[48].z == 4, "point order");
        for (std::size_t i = 0; i < first.connectivity.size(); ++i) {
            check(result.connectivity.at(16 + i) == 12 + first.connectivity[i], "high-order node order");
        }
        check(result.connectivity.at(53) == 49 && result.connectivity.back() == 56, "second block");
        check(result.pointDistance.size() == 57 && result.pointDistance[0] == 0.25 &&
              result.pointDistance[48] == 36.5 && result.pointDistance.back() == 1.25, "wall distance");
    }

    const auto backgroundPart = directory / "background.vtu";
    const auto nearPart = directory / "near.vtu";
    overset::writeVtu(backgroundPart, bg, {});
    overset::writeVtu(nearPart, {}, blocks);
    check(overset::readVolume(backgroundPart).types.size() == 2, "background only");
    check(overset::readVolume(nearPart).pointDistance.size() == 45, "near-wall only");

    const auto dat = directory / "zones.dat";
    overset::writeTecplot(dat, bg, blocks);
    const auto zone = mesh::readTecplotDat(dat.string());
    check(zone.cellVariables.at(zone.cellVariable("level")) == std::vector<double>{1,2}, "level");
    check(zone.cellVariables.at(zone.cellVariable("overset_state")) == std::vector<double>{1,2}, "state");
    check(zone.cellVariables.at(zone.cellVariable("block_id")) == std::vector<double>{0,2}, "block");
    const auto hex = mesh::readTecplotDat(dat.string(), "near_wall_1_hex");
    check(hex.nodeCount() == 8 && hex.elementCount() == 1 && hex.connectivity.back() == 7,
          "linearized hex");
    check(hex.pointVariables.at(hex.pointVariable("wall_distance")).front() == 36.5, "corner distance");
    std::ifstream input(dat);
    const std::string text{std::istreambuf_iterator<char>(input), {}};
    check(text.find("near_wall_1_tet\", NODES=4, ELEMENTS=1, DATAPACKING=BLOCK, ZONETYPE=FETETRAHEDRON")
          != std::string::npos, "linearized tet");
}

void donorCsv(const std::filesystem::path& directory) {
    const auto file = directory / "donors.csv";
    std::vector<overset::Connection> links;
    std::string expected = "receiver,side,donor\n";
    // Cross several buffer boundaries with short and full-width IDs.
    for (unsigned i = 0; i < 12345; ++i) {
        links.push_back({{i, int(i % 6)}, UINT32_MAX - i});
        expected += std::to_string(i) + "," + std::to_string(i % 6) + "," +
                    std::to_string(UINT32_MAX - i) + "\n";
    }
    overset::writeConnections(file, links);
    bool rejected = false;
    try { overset::writeConnections(file, {}); }
    catch (const std::runtime_error&) { rejected = true; }
    std::ifstream in(file, std::ios::binary);
    check(rejected && std::string(std::istreambuf_iterator<char>(in), {}) == expected,
          "donor CSV changed or overwritten");
    const auto empty = directory / "empty.csv";
    overset::writeConnections(empty, {});
    std::ifstream header(empty, std::ios::binary);
    check(std::string(std::istreambuf_iterator<char>(header), {}) == "receiver,side,donor\n",
          "empty donor CSV");
}

void rejectInvalid(const std::filesystem::path& file) {
    for (const char* indices : {"0 1 2", "0 1 2 4", "0 1 2 2"}) {
        std::ofstream(file) << R"(<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece>
            <Points><DataArray type="Float64" NumberOfComponents="3">0 0 0 1 0 0 0 1 0 0 0 1</DataArray></Points>
            <Cells><DataArray type="Int32" Name="connectivity">)" << indices << R"(</DataArray>
            <DataArray type="Int32" Name="offsets">4</DataArray>
            <DataArray type="UInt8" Name="types">10</DataArray></Cells></Piece></UnstructuredGrid></VTKFile>)";
        try {
            overset::readVolume(file);
        } catch (const std::runtime_error&) {
            continue;
        }
        throw std::runtime_error("accepted invalid volume");
    }
}

}  // namespace

int main() {
    try {
        const auto directory = std::filesystem::temp_directory_path() /
            ("arbormesh_overset_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        check(std::filesystem::create_directory(directory), "test directory");
        roundTrip(directory);
        donorCsv(directory);
        rejectInvalid(directory / "invalid.vtu");
        std::cout << "Overset IO tests passed in " << directory << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Overset IO test failed: " << error.what() << '\n';
        return 1;
    }
}
