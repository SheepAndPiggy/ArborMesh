// Included by Donors.cu to use identical inverse maps and face samples.
namespace overset {
namespace {

struct ReceiverKey {
    octree::MortonCode code;
    unsigned level, side;
};

__device__ double maximum(Vec3d p) { return fmax(fabs(p.x),fmax(fabs(p.y),fabs(p.z))); }

// Let B be the inverse centre Jacobian. In the reference cube,
// B(F(q)-F(0)) = q + R(q). R is trilinear, so the maximum corner
// defect e bounds |R|_inf and 3e bounds its Jacobian norm. For e<.03,
// a first Newton iterate at least 2e inside the cube stays inside:
// its next correction is <= e/(1-3e), then decreases quadratically.
// Leave extra room for roundoff and skip poorly scaled elements.
__device__ double interiorLimit(Cell cell, const InitialMap& m) {
    if (cell.count!=8 || !(m.inverse>0 && isfinite(m.inverse) && m.scale>0 && isfinite(m.scale))) return 0;
    const auto rowNorm=[](Vec3d d){ return fabs(d.x)+fabs(d.y)+fabs(d.z); };
    const double norm=m.inverse*fmax(rowNorm(m.yz),fmax(rowNorm(m.zx),rowNorm(m.xy)));
    const Vec3d origin=cell[0];
    double span=0, error=0;
    for (unsigned k=0;k<8;++k) {
        const auto p=cell[k]-origin;
        span=fmax(span,maximum(p));
        const auto r=p-m.p;
        const auto q=m.inverse*Vec3d{dot(r,m.yz),dot(r,m.zx),dot(r,m.xy)};
        if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z)) return 0;
        const Vec3d corner{k&1 ? 1. : -1.,k&2 ? 1. : -1.,k&4 ? 1. : -1.};
        error=fmax(error,maximum(q-corner));
    }
    if (!(norm*span<16 && norm*maximum(origin)<1.e6 && error<.03)) return 0;
    return 1.-2.*error-1.e-5;
}

__global__ void seedNewton(const Cell* cells, unsigned count, InitialMap* initial) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const auto cell=cells[i];
    if (cell.count!=8) { initial[i]={}; return; }
    const auto m=mapHex<2>(cell,{});
    const auto yz=cross(m.dy,m.dz);
    const double d=dot(m.dx,yz);
    InitialMap value{m.p,yz,cross(m.dz,m.dx),cross(m.dx,m.dy),d>0. && isfinite(d) ? 1./d : 0.,
                     2.*length(m.p),0.};
    value.interior=interiorLimit(cell,value);
    initial[i]=value;
}

__global__ void trackBounds(surface::LbvhView volume, surface::BoxF* prior, bool valid,
                            unsigned* displacement) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= volume.triangleCount) return;
    const auto box = volume.boxes[volume.triangleCount-1+i];
    if (valid) {
        float delta = 0;
        for (int a = 0; a < 3; ++a) {
            delta = fmaxf(delta,fabsf(box.lo[a]-prior[i].lo[a]));
            delta = fmaxf(delta,fabsf(box.hi[a]-prior[i].hi[a]));
        }
        // Leaf extrema also bound displacement of every internal box.
        atomicMax(displacement,__float_as_uint(nextafterf(delta,CUDART_INF_F)));
    }
    prior[i] = box;
}

__device__ surface::BoxD probeSlab(const octree::GridGeometry& grid, ReceiverKey key, int direction) {
    auto slab=octree::cellBox(grid,key.code,key.level);
    const int axis=direction/2;
    const double plane=direction%2 ? slab.hi[axis] : slab.lo[axis];
    static_assert(kProbeWidth<=.001);
    const double width=(slab.hi[axis]-slab.lo[axis])*.001;
    slab.lo[axis]=nextafter(plane-width,-CUDART_INF);
    slab.hi[axis]=nextafter(plane+width,CUDART_INF);
    return slab;
}

__global__ void previousFaces(Search s, const Face* faces, unsigned n, ReceiverKey* keys,
                              const ReceiverKey* old, unsigned prior, const Candidates* previous,
                              Candidates* current, const unsigned* displacement) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto f = faces[i];
    const unsigned leaf = s.leaves[f.cell];
    const ReceiverKey key{s.tree.codes[leaf],s.tree.levels[leaf],unsigned(f.side)};
    keys[i] = key;
    // A missing equal/coarser neighbor covers all 37 samples. Recheck on
    // each frame, including frames that reuse the volume candidate list.
    constexpr int normal[] = {4,2,1,3,0,5};
    const int direction = normal[f.side], a = direction/2;
    unsigned u[3], neighbor;
    morton::decode(key.code,u[0],u[1],u[2]);
    const bool wholeHole=octree::faceNeighbor(s.tree.grid,s.tree.codes,s.tree.count,u,
        octree::cellUnits(s.tree.grid,key.level),a,direction%2,neighbor) &&
        s.tree.levels[neighbor]<=key.level && s.compact[neighbor]==kMissing;
    unsigned lo = 0, hi = prior;
    while (lo < hi) {
        const auto mid = lo+(hi-lo)/2;
        const auto p = old[mid];
        if (p.code < key.code || (p.code == key.code && p.side < key.side)) lo = mid+1;
        else hi = mid;
    }
    const float movement = __uint_as_float(*displacement);
    if (lo < prior && old[lo].code == key.code && old[lo].level == key.level &&
        old[lo].side == key.side && previous[lo].clearance > movement) {
        current[i] = previous[lo];
        current[i].clearance = __fsub_rd(previous[lo].clearance,movement);
        current[i].reused = 1;
        current[i].wholeHole = wholeHole;
        current[i].interiorSlot = 0; // the bounds, not the old winner, survive motion
        return;
    }

    // The 37 samples share a thin face slab. Keep a margin around it so
    // a small motion can reuse this candidate set, even across cell edges.
    const auto cell=octree::cellBox(s.tree.grid,key.code,key.level);
    const double h = cell.hi[a]-cell.lo[a];
    const auto slab=probeSlab(s.tree.grid,key,direction);
    const int base = s.bvh.triangleCount-1;
    int stack[surface::kLbvhStackSize], depth = 0;
    stack[depth++] = 0;
    Candidates list{};
    list.wholeHole=wholeHole;
    list.clearance = CUDART_INF_F;
    while (depth) {
        const int node = stack[--depth];
        const auto box = s.bvh.boxes[node];
        double gap = 0;
        for (int d=0; d<3; ++d) {
            gap = fmax(gap,__dsub_rd(box.lo[d],slab.hi[d]));
            gap = fmax(gap,__dsub_rd(slab.lo[d],box.hi[d]));
        }
        if (gap > h*.5) {
            list.clearance = fminf(list.clearance,__double2float_rd(gap));
        } else if (node < base) {
            stack[depth++] = s.bvh.left[node];
            stack[depth++] = s.bvh.right[node];
        } else if (list.count == Candidates::capacity) {
            // A crowded face uses the original unbounded per-sample search.
            ++list.count;
            list.clearance = 0;
            break;
        } else {
            list.nodes[list.count++] = node;
        }
    }
    current[i] = list;
}

__global__ void checkWholeFaces(Search s, const ReceiverKey* keys, unsigned n, Candidates* lists) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto& list=lists[i];
    if (!list.wholeHole || list.count>Candidates::capacity) return;
    const ReceiverKey key=keys[i];
    constexpr int normal[] = {4,2,1,3,0,5};
    const auto box=probeSlab(s.tree.grid,key,normal[key.side]);
    const auto query=surface::toBoxF(box);
    int found=-1;
    for (unsigned k=0;k<list.count;++k) {
        if (!surface::overlaps(s.bvh.boxes[list.nodes[k]],query)) continue;
        if (found>=0) return;
        found=k;
    }
    if (found<0) return;
    const auto cell=s.sortedIds[list.nodes[found]-(s.bvh.triangleCount-1)];
    const auto& m=s.initial[cell];
    if (m.interior<=0) return;
    const Vec3d lo{box.lo[0],box.lo[1],box.lo[2]},hi{box.hi[0],box.hi[1],box.hi[2]};
    const auto half=.5*(hi-lo);
    const auto r=lo-s.cells[cell][0]+half-m.p;
    const auto safe=[&](Vec3d row){
        const double extent=fabs(row.x)*half.x+fabs(row.y)*half.y+fabs(row.z)*half.z;
        return m.inverse*(fabs(dot(row,r))+extent)<m.interior;
    };
    if (safe(m.yz) && safe(m.zx) && safe(m.xy)) list.interiorSlot=unsigned(found)+1;
}

__global__ void updateSamples(Search s, const Face* faces, unsigned first, unsigned count, unsigned background,
                              const Candidates* lists, const unsigned* old, unsigned prior,
                              unsigned* next, Hit* hits, unsigned* counters, const std::uint64_t* previous) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    const auto f = first+i/kSamples, k = i%kSamples;
    if (f >= first+count) return;
    if (f < background) {
        const auto& list=lists[f];
        if (list.interiorSlot) {
            if (!k) {
                atomicAdd(counters+4,1u);
                if (list.reused) atomicAdd(counters+1,kSamples);
            }
            const unsigned leaf=list.nodes[list.interiorSlot-1]-(s.bvh.triangleCount-1);
            hits[i]={s.backgroundCount+s.sortedIds[leaf],true};
            return;
        }
        hits[i] = sampleDonor(s,faces[f],k,nullptr,lists+f,counters+1);
        return;
    }
    const auto j = (f-background)*kSamples+k;
    unsigned hint = prior ? old[j] : kMissing;
    if (previous && hint != kMissing) hint = previous[hint];
    hits[i] = sampleDonor(s,faces[f],k,&hint,nullptr,counters+1);
    next[j] = hits[i].id >= s.backgroundCount ? kMissing : hint;
}

// One thread per receiver. Mirror the strict/relaxed and mixed quadrant
// checks of the static path, then sort a unique row directly in hit storage.
__global__ void reduceFaces(unsigned first, unsigned count, Hit* hits, std::uint64_t* offsets,
                            unsigned* counters, unsigned* starts, unsigned* ids, unsigned capacity) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    auto* row = hits+std::size_t(i)*kSamples;
    unsigned holes = 0, occupied = 0, strictHoles = 0;
    bool strict = false;
    for (int j = 0; j < kSamples; ++j) {
        const auto h = row[j];
        holes |= h.holeBit;
        if (h.id != kMissing) occupied |= h.holeBit;
        if (h.strict) { strict = true; strictHoles |= h.holeBit; }
    }
    const bool mixed = holes && holes != 15;
    int n = 0;
    for (int j = 0; j < kSamples; ++j) {
        const auto h = row[j];
        const bool required = mixed && h.holeBit ? (strictHoles & h.holeBit) != 0 : strict;
        if (h.id == kMissing || h.strict != required) continue;
        int k = 0;
        while (k < n && row[k].id < h.id) ++k;
        if (k < n && row[k].id == h.id) continue;
        for (int m = n; m > k; --m) row[m].id = row[m-1].id;
        row[k].id = h.id;
        ++n;
    }
    if (!n || (mixed && occupied != holes)) atomicMin(counters+2,first+i);
    offsets[first+i] = n;
    if (!i) offsets[first+count] = 0;
    // The temporary pool is unordered. Offsets below restore the exact
    // receiver order without keeping all raw samples for the whole grid.
    const unsigned start=atomicAdd(counters+3,unsigned(n));
    starts[first+i]=start;
    if (start+n<=capacity) {
        for (int j=0; j<n; ++j) ids[start+j]=row[j].id;
    }
}

__global__ void emitLinks(const Face* faces, unsigned count, const std::uint64_t* offsets,
                          const unsigned* starts, const unsigned* ids, Connection* links) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    for (auto j = offsets[i]; j < offsets[i+1]; ++j) {
        links[j] = {faces[i],ids[starts[i]+(j-offsets[i])]};
    }
}
} // namespace

struct DonorCache {
    interface::Receivers receivers;
    gpu::DeviceArray<ReceiverKey> keys, nextKeys;
    gpu::DeviceArray<unsigned> hints, nextHints;
    gpu::DeviceArray<Candidates> lists, nextLists;
    gpu::DeviceArray<surface::BoxF> boxes;
    gpu::DeviceArray<unsigned> counters, starts, ids;
    gpu::DeviceArray<std::uint64_t> offsets;
    gpu::DeviceArray<Connection> links;
    unsigned prior = 0;
    std::size_t padding = 0;
};

std::shared_ptr<DonorCache> makeDonorCache(const std::vector<Block>& blocks, const MotionView& view) {
    auto cache = std::make_shared<DonorCache>();
    const auto top = interface::topFaces(blocks);
    cache->receivers.top.upload(top);
    std::vector<unsigned> ends;
    unsigned end = 0;
    for (const auto& block : blocks) ends.push_back(end += block.volume.types.size());
    for (const auto f : top) {
        const auto i = std::upper_bound(ends.begin(),ends.end(),f.cell)-ends.begin();
        if (blocks[i].volume.types[f.cell-(i ? ends[i-1] : 0)] == 10) cache->padding += kSamples-kTetSamples;
    }
    cache->boxes.resizeDiscard(view.nearCount);
    cache->counters.resizeDiscard(5);
    cache->counters.fillBytes(0xff);
    checkJacobians<<<(view.nearCount+127)/128,128>>>(view.nearCells,view.nearCount,cache->counters.data());
    gpu::check(cudaGetLastError(),"check moving near-wall cells");
    if (cache->counters.download()[0] != kMissing) throw std::invalid_argument("invalid moving cell Jacobian");
    return cache;
}

void connectFrame(DonorCache& c, MotionView& view, const unsigned* neighbors,
                  surface::LbvhView volume, const unsigned* ids, const std::uint64_t* previous,
                  octree::LocalGraph graph, gpu::DeviceArray<unsigned>& compact,
                  gpu::DeviceArray<std::byte>& scratch) {
    auto& r = c.receivers;
    r.build(view.tree,view.active,view.backgroundCount,neighbors,compact,graph);
    if (r.faces.size() > (UINT32_MAX-128)/kSamples) throw std::length_error("too many motion donor samples");
    const unsigned count = r.faces.size(), samples = count*kSamples;
    // Owner records are dead after partitioning. Fit the first Newton
    // step and the sample tile within the previous combined footprint.
    constexpr std::size_t stride=kSamples*sizeof(Hit);
    static_assert(alignof(InitialMap)>=alignof(Hit));
    const unsigned limit=std::min(count,16384u);
    const auto budget=scratch.size()+limit*stride;
    const auto bytes=std::size_t(view.nearCount)*sizeof(InitialMap);
    const bool cache=bytes+std::min(limit,8192u)*stride<=budget;
    const unsigned batch=cache ? std::min<std::size_t>(limit,(budget-bytes)/stride) : limit;
    const std::size_t offset=cache ? bytes : 0;
    scratch.resizeDiscard(offset+batch*stride);
    auto* hits=reinterpret_cast<Hit*>(scratch.data()+offset);
    auto* initial=cache ? reinterpret_cast<InitialMap*>(scratch.data()) : nullptr;
    if (cache) {
        seedNewton<<<(view.nearCount+127)/128,128>>>(view.nearCells,view.nearCount,initial);
        gpu::check(cudaGetLastError(),"cache donor inverse starts");
    }
    const Search search{view.tree,view.active,compact.data(),view.backgroundCount,volume,ids,view.nearCells,
                        initial};
    c.nextLists.resizeDiscard(r.background);
    c.nextKeys.resizeDiscard(r.background);
    c.nextHints.resizeDiscard(r.top.size()*kSamples);
    c.starts.resizeDiscard(count);
    c.ids.resizeDiscard(std::max<std::size_t>(4ull*count,c.ids.size()));
    c.offsets.resizeDiscard(count+1);
    c.counters.fillBytes(0);
    gpu::check(cudaMemset(c.counters.data()+2,0xff,sizeof(unsigned)),"reset missing receivers");
    const unsigned prior = c.prior;
    c.prior = 0; // no stale certificates after a failed update
    trackBounds<<<(view.nearCount+127)/128,128>>>(volume,c.boxes.data(),prior != 0,c.counters.data());
    gpu::check(cudaGetLastError(),"bound donor motion");
    previousFaces<<<(r.background+127)/128,128>>>(search,r.faces.data(),r.background,c.nextKeys.data(),
        c.keys.data(),prior,c.lists.data(),c.nextLists.data(),c.counters.data());
    gpu::check(cudaGetLastError(),"match previous receiver faces");
    if (cache && r.background) {
        checkWholeFaces<<<(r.background+127)/128,128>>>(search,c.nextKeys.data(),r.background,c.nextLists.data());
        gpu::check(cudaGetLastError(),"classify interior receiver faces");
    }
    std::vector<unsigned> counters;
    for (;;) {
        for (unsigned first=0; first<count; first+=batch) {
            const auto n=std::min(batch,count-first);
            updateSamples<<<(n*kSamples+127)/128,128>>>(search,r.faces.data(),first,n,r.background,
                c.nextLists.data(),c.hints.data(),prior,c.nextHints.data(),hits,c.counters.data(),previous);
            gpu::check(cudaGetLastError(),"incremental donor search");
            reduceFaces<<<(n+127)/128,128>>>(first,n,hits,c.offsets.data(),c.counters.data(),
                c.starts.data(),c.ids.data(),c.ids.size());
            gpu::check(cudaGetLastError(),"check moving receivers");
        }
        counters=c.counters.download();
        if (counters[2]!=kMissing || counters[3]<=c.ids.size()) break;
        // Dense donor fans can exceed the initial estimate. Grow to the
        // measured total and replay with the same unmodified input hints.
        c.ids.resizeDiscard(std::min<std::size_t>(samples,counters[3]+counters[3]/8ull));
        c.counters.fillBytes(0);
        gpu::check(cudaMemset(c.counters.data()+2,0xff,sizeof(unsigned)),"reset donor retry");
    }
    if (counters[2] != kMissing) {
        Face f;
        gpu::check(cudaMemcpy(&f,r.faces.data()+counters[2],sizeof(f),cudaMemcpyDeviceToHost),"failed face");
        throw std::runtime_error("missing moving donor or mixed quadrant at cell "+std::to_string(f.cell)+
                                 " side "+std::to_string(f.side));
    }
    auto* offsets = c.offsets.data();
    thrust::exclusive_scan(thrust::device,offsets,offsets+count+1,offsets);
    const auto total=counters[3];
    c.links.resizeDiscard(total);
    emitLinks<<<(count+127)/128,128>>>(r.faces.data(),count,offsets,c.starts.data(),c.ids.data(),c.links.data());
    gpu::check(cudaGetLastError(),"pack moving donor links");
    c.keys.swap(c.nextKeys);
    c.lists.swap(c.nextLists);
    c.hints.swap(c.nextHints);
    c.prior = r.background;
    view.links = c.links.data();
    view.linkCount = total;
    view.reusedSamples = counters[1];
    view.totalSamples = samples-c.padding;
    view.interiorFaces = counters[4];
    view.compact = compact.data();
    view.receiverOffsets = r.offsets.data();
    view.receiverMasks = r.masks.data();
    view.receivers = r.faces.data();
    view.linkOffsets = offsets;
    view.backgroundReceivers = r.background;
    view.receiverCount = count;
}
} // namespace overset
