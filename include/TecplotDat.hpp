#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mesh {

// Unstructured hexahedral zone in Tecplot ASCII form (FEBRICK).
//
// The file written by writeTecplotDat is
//
//   TITLE = "<title>"
//   VARIABLES = "X" "Y" "Z" "<point var 1>" ... "<cell var 1>" ...
//   ZONE T="<zone>", NODES=<n>, ELEMENTS=<e>, DATAPACKING=BLOCK,
//        ZONETYPE=FEBRICK, VARLOCATION=([<cell var indices>]=CELLCENTERED)
//   <X of every node> <Y ...> <Z ...> <each point var> <each cell var>
//   <8 one-based node ids per element>
//
// BLOCK packing is required for cell-centered variables. The reader
// accepts what the writer produces plus the common variants: POINT
// packing (node variables only), N=/E= instead of NODES=/ELEMENTS=,
// ET=BRICK, comments (#), any whitespace, and several zones (read the
// first FEBRICK zone, or a named one).
struct TecplotZone {
    std::string title;
    std::string zoneName;
    std::vector<double> points;              // x, y, z per node
    std::vector<std::int32_t> connectivity;  // 8 zero-based node ids per element
    std::vector<std::string> pointVariableNames;
    std::vector<std::vector<double>> pointVariables;  // one value per node each
    std::vector<std::string> cellVariableNames;
    std::vector<std::vector<double>> cellVariables;   // one value per element each

    std::size_t nodeCount() const noexcept {
        return points.size() / 3;
    }
    std::size_t elementCount() const noexcept {
        return connectivity.size() / 8;
    }

    // Index of a point / cell variable by name (case-insensitive), or -1.
    int pointVariable(const std::string& name) const;
    int cellVariable(const std::string& name) const;
};

// Writes an ASCII Tecplot FEBRICK file. Values are written with 17
// significant digits (round-trips double precision); integers stored in
// cell variables are written exactly. Throws on inconsistent sizes.
// Returns the file size in bytes.
std::uint64_t writeTecplotDat(const std::string& path, const TecplotZone& zone);

// Reads a Tecplot ASCII file. With zoneName empty the first FEBRICK zone is
// returned. The first three variables must be the coordinates.
TecplotZone readTecplotDat(const std::string& path, const std::string& zoneName = "");

}  // namespace mesh
