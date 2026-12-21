#include "Overset.hpp"

#include <stdexcept>

#if __has_include(<boost/property_tree/json_parser.hpp>)
#include <boost/property_tree/json_parser.hpp>
#endif

namespace overset {

std::vector<BlockFiles> readBlockList(const std::filesystem::path& path) {
#if __has_include(<boost/property_tree/json_parser.hpp>)
    namespace pt = boost::property_tree;
    pt::ptree config;
    pt::read_json(path.string(), config);
    std::vector<BlockFiles> files;
    const auto list = config.get_child_optional("blocks");
    const auto& task = config.get_child("final_mesh_info", config);
    if (list && task.get_child_optional("block_mesh_list")) {
        throw std::invalid_argument("choose either blocks or block_mesh_list");
    }
    for (const auto& [key, block] : list ? *list : task.get_child("block_mesh_list")) {
        const bool full = list ? block.get<std::string>("type") == "full_overset"
                               : block.get<int>("block_mesh_type") == 2;
        if (!key.empty() || !full) {
            throw std::invalid_argument("OverSet blocks must all have type full_overset");
        }
        auto input = [&](const char* name, const char* legacy) {
            std::string file;
            if (list) {
                file = block.get<std::string>(name);
            } else {
                const auto& items = block.get_child(legacy);
                if (items.size() != 1) {
                    throw std::invalid_argument(std::string("expected one file per block in ") + legacy);
                }
                file = items.front().second.get<std::string>("file_path");
            }
            if (file.empty()) throw std::invalid_argument(std::string("missing OverSet ") + name);
            return (path.parent_path() / file).lexically_normal().string();
        };
        files.push_back({input("geometry", "surface_mesh_list"), input("near_wall", "volume_mesh_list"),
                         input("top", "top_face_mesh_list")});
    }
    if (files.empty()) throw std::invalid_argument("empty OverSet block list");
    return files;
#else
    throw std::invalid_argument("JSON input requires Boost.PropertyTree headers at build time; "
                                "use --overset-block wall volume top");
#endif
}

} // namespace overset
