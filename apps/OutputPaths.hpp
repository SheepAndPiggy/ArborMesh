#pragma once

#include <filesystem>
#include <stdexcept>
#include <vector>

namespace mesh_io {

// Check the selected files before any writer runs. Different path strings
// may name the same inode. Also catch two new files under aliased parents.
inline void checkOutputs(const std::vector<std::filesystem::path>& inputs,
                         const std::vector<std::filesystem::path>& outputs) {
    namespace fs=std::filesystem;
    std::vector<fs::path> seen;
    for (const auto& path:outputs) {
        if (path.empty()) continue;
        const bool exists=fs::exists(path);
        if (!exists && fs::is_symlink(path))
            throw std::invalid_argument("dangling output path: "+path.string());
        const auto name=fs::weakly_canonical(fs::absolute(path));
        const auto same=[&](const fs::path& other) {
            return exists && !other.empty() && fs::exists(other) && fs::equivalent(path,other);
        };
        for (const auto& input:inputs) if (same(input))
            throw std::invalid_argument("output path would overwrite input: "+input.string());
        for (const auto& other:seen) if (name==other || same(other))
            throw std::invalid_argument("duplicate output path: "+path.string());
        seen.push_back(name);
    }
}
} // namespace mesh_io
