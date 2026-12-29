#pragma once
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>

namespace motion_io {

// Keep every published prefix readable if a later frame fails.
class Collection {
    std::ofstream out_;
    void publish() {
        const auto next=out_.tellp();
        out_ << "</Collection>\n</VTKFile>\n";
        out_.flush();
        out_.seekp(next);
    }
public:
    explicit Collection(const std::filesystem::path& path,bool xmlDeclaration=false) : out_(path) {
        out_.exceptions(std::ios::badbit | std::ios::failbit);
        if (xmlDeclaration) out_ << "<?xml version=\"1.0\"?>\n";
        out_ << std::setprecision(17) << "<VTKFile type=\"Collection\" version=\"0.1\" "
                "byte_order=\"LittleEndian\">\n<Collection>\n";
        publish();
    }
    void add(double time,const std::string& filename) {
        out_ << "<DataSet timestep=\"" << time << "\" part=\"0\" file=\"" << filename << "\"/>\n";
        publish();
    }
    void close() {out_.close();}
};

} // namespace motion_io
