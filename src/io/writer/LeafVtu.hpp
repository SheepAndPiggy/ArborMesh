#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <ostream>
#include <vector>

namespace octree::leaf_vtu {

// A size word and all payload chunks form a single Base64 packet.
class Packet {
    std::ostream& out;
    bool encode;
    char buffer[65536];
    unsigned used=0,bits=0,pending=0;
    static constexpr char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    void put(char c) {
        buffer[used++]=c;
        if (used==sizeof(buffer)) {
            out.write(buffer,used);
            used=0;
        }
    }
public:
    Packet(std::ostream& output,bool binary):out(output),encode(binary) {}
    void append(const void* data,std::size_t n) {
        if (!encode) {
            out.write(static_cast<const char*>(data),n);
            return;
        }
        const auto* p=static_cast<const unsigned char*>(data);
        for (std::size_t i=0;i<n;++i) {
            bits=(bits<<8)|p[i];
            pending+=8;
            while (pending>=6) {
                pending-=6;
                put(alphabet[(bits>>pending)&63]);
            }
        }
    }
    void finish() {
        if (pending) put(alphabet[(bits<<(6-pending))&63]);
        while (used%4) put('=');
        if (used) out.write(buffer,used);
    }
};

struct Field {
    enum Source {Array,Offsets,Types};
    const char* type;
    const char* name;
    std::uint64_t bytes;
    const void* data;
    Source source=Array;
};

inline void payload(std::ostream& out,const Field& f,bool binary) {
    Packet packet(out,binary);
    packet.append(&f.bytes,sizeof(f.bytes));
    if (f.source==Field::Array) {
        packet.append(f.data,f.bytes);
    } else if (f.source==Field::Offsets) {
        // Monotone offsets and constant VTK_HEXAHEDRON types need not
        // occupy a full extra nine bytes per leaf on the host.
        std::array<std::int64_t,8192> offsets;
        const auto count=f.bytes/sizeof(std::int64_t);
        for (std::size_t i=0;i<count;i+=offsets.size()) {
            const auto n=std::min(offsets.size(),count-i);
            for (std::size_t k=0;k<n;++k) offsets[k]=8*(i+k+1);
            packet.append(offsets.data(),n*sizeof(offsets[0]));
        }
    } else {
        std::array<std::uint8_t,65536> types;
        types.fill(12);
        for (std::size_t i=0;i<f.bytes;i+=types.size())
            packet.append(types.data(),std::min(types.size(),f.bytes-i));
    }
    packet.finish();
}

inline void write(std::ostream& out,const std::vector<double>& points,
                  const std::vector<std::int32_t>& connectivity,const std::vector<std::uint8_t>& level,
                  const std::vector<std::uint8_t>& surface,const std::vector<std::uint8_t>& zone,
                  const std::vector<double>& targets,bool inlineData) {
    const auto cells=level.size();
    const Field fields[]={
        {"Float64","Points",points.size()*sizeof(double),points.data()},
        {"Int32","connectivity",connectivity.size()*sizeof(std::int32_t),connectivity.data()},
        {"Int64","offsets",cells*sizeof(std::int64_t),nullptr,Field::Offsets},
        {"UInt8","types",cells,nullptr,Field::Types},
        {"UInt8","level",cells,level.data()},
        {"UInt8","surface",cells,surface.data()},
        {"UInt8","zone",zone.size(),zone.data()},
        {"Float64","target_size",targets.size()*sizeof(double),targets.data()}
    };
    std::uint64_t offset=0;
    auto field=[&](unsigned i) {
        const auto& f=fields[i];
        if (!f.bytes) return;
        out<<"        <DataArray type=\""<<f.type<<"\" Name=\""<<f.name<<"\" ";
        if (!i) out<<"NumberOfComponents=\"3\" ";
        if (inlineData) {
            out<<"format=\"binary\">\n";
            payload(out,f,true);
            out<<"\n        </DataArray>\n";
        } else {
            out<<"format=\"appended\" offset=\""<<offset<<"\"/>\n";
            offset+=sizeof(offset)+f.bytes;
        }
    };
    out<<"<?xml version=\"1.0\"?>\n"
          "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
          "  <UnstructuredGrid>\n"
          "    <Piece NumberOfPoints=\""<<points.size()/3<<"\" NumberOfCells=\""<<cells<<"\">\n"
          "      <Points>\n";
    field(0);
    out<<"      </Points>\n      <Cells>\n";
    field(1); field(2); field(3);
    out<<"      </Cells>\n      <CellData Scalars=\"level\">\n";
    field(4); field(5); field(6); field(7);
    out<<"      </CellData>\n    </Piece>\n  </UnstructuredGrid>\n";
    if (!inlineData) {
        out<<"  <AppendedData encoding=\"raw\">\n_";
        for (const auto& f:fields) if (f.bytes) payload(out,f,false);
        out<<"\n  </AppendedData>\n";
    }
    out<<"</VTKFile>\n";
}
} // namespace octree::leaf_vtu
