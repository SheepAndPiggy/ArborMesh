#include "WindowZones.cuh"
#include <algorithm>

namespace octree::partition {
namespace {
using gpu::check;
constexpr unsigned threads=256;
unsigned blocks(unsigned n) {return (n-1)/threads+1;}

// The local component IDs are sorted, while their output spans are
// grouped by exterior component. Use the same ballot in both passes.
__global__ void collect(const unsigned* labels,unsigned n,const GroupMember* members,unsigned count,
                        unsigned* offsets,ExteriorZones::Word* words) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned slot=count;
    if (i<n) {
        const unsigned label=labels[i];
        unsigned lo=0,hi=count;
        while (lo<hi) {
            const auto mid=lo+(hi-lo)/2;
            if (members[mid].local<label) lo=mid+1;
            else hi=mid;
        }
        if (lo<count && members[lo].local==label) slot=lo;
    }
    unsigned todo=__ballot_sync(0xffffffffu,slot<count);
    while (todo) {
        const unsigned lane=__ffs(todo)-1;
        const auto selected=__shfl_sync(0xffffffffu,slot,lane);
        const auto mask=__ballot_sync(0xffffffffu,slot==selected);
        if ((i&31)==lane) {
            const auto pos=atomicAdd(offsets+selected,1u);
            if (words) words[pos]={i&~31u,mask};
        }
        todo&=~mask;
    }
}

__global__ void changeWords(std::uint8_t* zones,const ExteriorZones::Word* words,unsigned n,
                            std::uint8_t zone) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto word=words[i];
    for (unsigned bits=word.mask;bits;bits&=bits-1) zones[word.first+__ffs(bits)-1]=zone;
}

__global__ void changeGhosts(HaloLeaf3D* ghosts,const unsigned* slots,unsigned n,std::uint8_t zone) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) ghosts[slots[i]].zone=zone;
}

// Group common root keys before downloading. A long probe rejects the
// entire tentative table. The bounded packet path can cover any root count.
constexpr unsigned slots=4096;
template<bool grouped>
__device__ void emit(ExteriorZones::Impact* out,unsigned* status,ExteriorZones::Impact entry,
                     unsigned shift) {
    if constexpr (!grouped) {
        out[atomicAdd(status,1u)]=entry;
    } else {
        const auto key=entry.code+1; // Morton zero is a valid root
        const auto ordinal=entry.code>>shift;
        unsigned slot=unsigned(ordinal^(ordinal>>12)^(ordinal>>32))&(slots-1);
        for (int i=0;i<32;++i,slot=(slot+1)&(slots-1)) {
            auto& row=out[slot];
            const auto prior=atomicCAS(&row.code,0ull,key);
            if (prior && prior!=key) continue;
            atomicAdd(&row.count,entry.count);
            if (entry.faces) atomicOr(&row.faces,entry.faces);
            return;
        }
        atomicExch(status,1u);
    }
}

// A word can straddle several roots. Emit one record for each root it
// intersects, without visiting other components or pulling back leaf arrays.
template<bool grouped>
__global__ void describeWords(PartitionView3D view,const ExteriorZones::Word* words,unsigned n,
                              ExteriorZones::Impact* result,unsigned* status) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto word=words[i];
    const auto mask=~lastDescendant(view.grid,0,kBaseLevel);
    const unsigned shift=3*(view.grid.unitLevel-kBaseLevel);
    ExteriorZones::Impact entry{};
    for (unsigned bits=word.mask;bits;bits&=bits-1) {
        const unsigned k=word.first+__ffs(bits)-1;
        const auto key=view.codes[k];
        if ((key&mask)!=entry.code) {
            if (entry.count) emit<grouped>(result,status,entry,shift);
            entry={key&mask,0,0};
        }
        ++entry.count;
        entry.faces|=touched(view.grid,key,view.levels[k]);
    }
    emit<grouped>(result,status,entry,shift);
}
} // namespace

void ExteriorZones::build(const unsigned* labels,unsigned n,const Stitch& links) {
    auto entries=links.groups;
    std::sort(entries.begin(),entries.end(),[](auto a,auto b){return a.local<b.local;});
    gpu::DeviceArray<GroupMember> ids;
    gpu::DeviceArray<unsigned> offsets;
    std::vector<unsigned> counts;
    if (!entries.empty()) {
        ids.upload(entries);
        offsets.resizeDiscard(entries.size());
        offsets.fillBytes(0);
        collect<<<blocks(n),threads>>>(labels,n,ids.data(),entries.size(),offsets.data(),nullptr);
        check(cudaGetLastError(),"count exterior component words");
        counts=offsets.download();
    }
    std::map<unsigned,Group> byId;
    for (unsigned i=0;i<entries.size();++i) byId[entries[i].group].count+=counts[i];
    for (auto member:links.ghostGroups) ++byId[member.group].ghostCount;
    unsigned total=0,ghosts=0;
    for (auto& [id,g]:byId) {
        g.id=id;
        g.first=total;
        g.ghostFirst=ghosts;
        total+=g.count;
        ghosts+=g.ghostCount;
        groups.push_back(g);
    }
    if (total) {
        for (unsigned i=0;i<entries.size();++i) {
            auto& g=byId.at(entries[i].group);
            const auto n=counts[i];
            counts[i]=g.first;
            g.first+=n;
        }
        words.resizeDiscard(total);
        offsets.upload(counts);
        collect<<<blocks(n),threads>>>(labels,n,ids.data(),entries.size(),offsets.data(),words.data());
        check(cudaGetLastError(),"store exterior component words");
    }
    std::vector<unsigned> slots(ghosts);
    for (auto m:links.ghostGroups) slots[byId.at(m.group).ghostFirst++]=m.local;
    ghostSlots.upload(slots);
}

void ExteriorZones::describe(PartitionView3D view,std::span<const unsigned> target,
                             std::map<MortonCode,RootChange3D>& changed) {
    gpu::DeviceArray<Impact> data;
    gpu::DeviceArray<unsigned> used;
    for (auto& g:groups) {
        if (!g.count || g.open==std::binary_search(target.begin(),target.end(),g.id)) continue;
        if (g.impact.empty()) {
            // Cache only components that actually flip and are reported.
            // Bound the temporary storage even for a large cavity.
            std::map<MortonCode,Impact> rows;
            used.resizeDiscard(1);
            if (g.count>=slots/4) {
                data.resizeDiscard(slots);
                data.fillBytes(0);
                used.fillBytes(0);
                describeWords<true><<<blocks(g.count),threads>>>(view,words.data()+g.first,g.count,
                                                                data.data(),used.data());
                check(cudaGetLastError(),"group exterior label changes");
                if (!used.download()[0]) {
                    for (auto entry:data.download()) if (entry.code) {
                        --entry.code;
                        rows.emplace(entry.code,entry);
                    }
                }
            }
            if (rows.empty()) for (unsigned i=0;i<g.count;) {
                const auto n=std::min(4096u,g.count-i);
                data.resizeDiscard(32*n);
                used.fillBytes(0);
                describeWords<false><<<blocks(n),threads>>>(view,words.data()+g.first+i,n,data.data(),used.data());
                check(cudaGetLastError(),"inspect exterior label changes");
                const auto size=used.download()[0];
                if (!size || size>data.size()) throw std::logic_error("invalid exterior changes");
                data.resizeDiscard(size);
                for (const auto& entry:data.download()) {
                    auto& row=rows[entry.code];
                    row.code=entry.code;
                    row.count+=entry.count;
                    row.faces|=entry.faces;
                }
                i+=n;
            }
            g.impact.reserve(rows.size());
            for (const auto& [code,row]:rows) g.impact.push_back(row);
        }
        for (const auto& entry:g.impact) {
            auto& row=changed[entry.code];
            row.code=entry.code;
            row.region=0;
            row.relabeled+=entry.count;
            row.labelFaces|=entry.faces;
        }
    }
}

void ExteriorZones::prepare(PartitionView3D view,std::span<const unsigned> target) {
    const auto wanted=[&](const Group& g){return std::binary_search(target.begin(),target.end(),g.id);};
    prepared=false;
    if (std::none_of(groups.begin(),groups.end(),[&](const Group& g){return g.open!=wanted(g);})) return;
    // Only the first change (or retry after a failure) needs a complete
    // copy. Later updates patch differences against the alternate state.
    const bool initialize=!valid;
    valid=false;
    if (initialize) {
        if (!words.empty()) {
            alternate.resizeDiscard(view.count);
            check(cudaMemcpyAsync(alternate.data(),view.zones,view.count,cudaMemcpyDeviceToDevice),
                  "copy exterior zones");
        }
        if (!ghostSlots.empty()) {
            alternateGhosts.resizeDiscard(view.ghostCount);
            check(cudaMemcpyAsync(alternateGhosts.data(),view.ghosts,view.ghostCount*sizeof(HaloLeaf3D),
                                  cudaMemcpyDeviceToDevice),"copy exterior ghosts");
        }
    }
    for (const auto& g:groups) {
        const bool open=wanted(g);
        if ((initialize ? g.open : g.saved)==open) continue;
        const auto zone=open ? mesh::FLUID_ZONE : mesh::GEOM_ZONE;
        if (g.count) {
            changeWords<<<blocks(g.count),threads>>>(alternate.data(),words.data()+g.first,g.count,zone);
            check(cudaGetLastError(),"update exterior zones");
        }
        if (g.ghostCount) {
            changeGhosts<<<blocks(g.ghostCount),threads>>>(alternateGhosts.data(),ghostSlots.data()+g.ghostFirst,
                                                          g.ghostCount,zone);
            check(cudaGetLastError(),"update exterior ghost zones");
        }
    }
    prepared=true;
}

void ExteriorZones::publish(gpu::DeviceArray<std::uint8_t>& zones,gpu::DeviceArray<HaloLeaf3D>& ghosts,
                            std::span<const unsigned> target) noexcept {
    if (!prepared) return;
    if (!words.empty()) alternate.swap(zones);
    if (!ghostSlots.empty()) alternateGhosts.swap(ghosts);
    for (auto& g:groups) {
        g.saved=g.open;
        g.open=std::binary_search(target.begin(),target.end(),g.id);
    }
    valid=true;
    prepared=false;
}
} // namespace octree::partition
