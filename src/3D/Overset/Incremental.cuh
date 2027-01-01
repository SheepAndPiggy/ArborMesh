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
// defect e_i bounds |R_i| and each mixed partial in that component.
// With e=max(e_i), r=1-3e, Newton corrections after the first iterate
// satisfy d0 <= e/r, d(n+1) <= (3e/r)*d(n)^2 in the infinity norm.
// Each component obeys the same bounds with e_i in the numerator.
// For e < 1/8 the geometric ratio 3(e/r)^2 is at most .12. Summing
// gives the componentwise inset e_i*r/(r*r-3e*e) used below.
__device__ void interiorLimits(Cell cell, InitialMap& m) {
    if (!(m.inverse>0 && isfinite(m.inverse) && m.scale>0 && isfinite(m.scale))) return;
    const auto rowNorm=[](Vec3d d){ return fabs(d.x)+fabs(d.y)+fabs(d.z); };
    const double norm=m.inverse*fmax(rowNorm(m.yz),fmax(rowNorm(m.zx),rowNorm(m.xy)));
    const Vec3d origin=cell[0];
    double span=0;
    Vec3d defect{};
    for (unsigned k=0;k<8;++k) {
        const auto p=cell[k]-origin;
        span=fmax(span,maximum(p));
        const auto r=p-m.p;
        const auto q=m.inverse*Vec3d{dot(r,m.yz),dot(r,m.zx),dot(r,m.xy)};
        if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z)) return;
        const Vec3d corner{k&1 ? 1. : -1.,k&2 ? 1. : -1.,k&4 ? 1. : -1.};
        defect.x=fmax(defect.x,fabs(q.x-corner.x));
        defect.y=fmax(defect.y,fabs(q.y-corner.y));
        defect.z=fmax(defect.z,fabs(q.z-corner.z));
    }
    const double e=maximum(defect);
    if (!(norm*span<16 && norm*maximum(origin)<1.e6 && e<.125)) return;
    const double r=1.-3.*e, factor=r/(r*r-3.*e*e);
    const auto limit=[&](double x){return __double2float_rd(1.-factor*x-1.e-5);};
    m.inner={limit(defect.x),limit(defect.y),limit(defect.z)};
    // Include the permitted world residual transformed by the inverse
    // centre Jacobian. Store both bounds conservatively in the same space.
    m.strictBase=__double2float_ru(1.+kStrict+kStrict*norm*m.scale+1.e-5);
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
                     2.*length(m.p),{},0.f};
    interiorLimits(cell,value);
    initial[i]=value;
}

struct BlockRange {unsigned first,last;int root;};

__global__ void trackBounds(Search s,surface::BoxF* prior,bool valid,unsigned* displacement,
                            BlockRange* groups,unsigned groupCount) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    const auto volume=s.bvh;
    if (i<groupCount)
        groups[i].root=surface::groupRoot(volume,groups[i].first,groups[i].last);
    if (i >= volume.triangleCount) return;
    const auto box = volume.boxes[volume.triangleCount-1+i];
    if (valid) {
        float delta = 0;
        for (int a = 0; a < 3; ++a) {
            delta = fmaxf(delta,fabsf(box.lo[a]-prior[i].lo[a]));
            delta = fmaxf(delta,fabsf(box.hi[a]-prior[i].hi[a]));
        }
        // Leaf extrema also bound displacement of every internal box.
        const auto block=groupCount ? s.cells[s.sortedIds[i]].block : 0u;
        atomicMax(displacement+block,__float_as_uint(nextafterf(delta,CUDART_INF_F)));
    }
    prior[i] = box;
}

__device__ double slabGap(const surface::BoxF& box,const surface::BoxD& slab) {
    double gap=0;
    for (int d=0;d<3;++d) {
        gap=fmax(gap,__dsub_rd(box.lo[d],slab.hi[d]));
        gap=fmax(gap,__dsub_rd(slab.lo[d],box.hi[d]));
    }
    return gap;
}

// For each body every omitted cell is bounded both by its prior clearance
// minus the body's motion and by the gap to its current enclosing box.
// Keep a lower bound valid for ALL bodies, including those that may approach
// the slab on a later frame. A missing group root cannot certify a gap.
__device__ float remaining(float margin,const unsigned* displacement,const BlockRange* groups,
                           unsigned n,surface::LbvhView volume,const surface::BoxD& slab) {
    if (!(margin>0)) return 0;
    if (!n) return __fsub_rd(margin,__uint_as_float(*displacement));
    float result=margin;
    for (unsigned b=0;b<n;++b) {
        float bound=__fsub_rd(margin,__uint_as_float(displacement[b]));
        if (!(bound>0)) {
            const auto root=groups[b].root;
            if (root<0) return 0;
            bound=__double2float_rd(slabGap(volume.boxes[root],slab));
            if (!(bound>0)) return 0;
        }
        result=fminf(result,bound);
    }
    return result;
}

__device__ surface::BoxD probeSlab(surface::BoxD slab, int direction) {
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
                              Candidates* current, const unsigned* displacement,
                              const BlockRange* groups,unsigned groupCount,unsigned stationary,
                              const std::uint64_t* offsets,uint2* saved) {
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
    const auto cell=octree::cellBox(s.tree.grid,key.code,key.level);
    const auto slab=probeSlab(cell,direction);
    const bool match=lo<prior && old[lo].code==key.code && old[lo].level==key.level &&
                     old[lo].side==key.side;
    const float margin=match ? remaining(previous[lo].clearance,displacement,groups,groupCount,s.bvh,slab) : 0;
    if (saved) saved[i]={};
    if (margin>0) {
        current[i] = previous[lo];
        current[i].clearance = margin;
        current[i].reused = 1;
        current[i].wholeHole = wholeHole;
        current[i].interiorSlot = 0; // the bounds, not the old winner, survive motion
        // A whole hole has no background donors. Stationary candidates
        // and a positive bound for omitted cells preserve every tie.
        if (saved && wholeHole && previous[lo].wholeHole && previous[lo].valid()) {
            const auto& list=previous[lo];
            for (unsigned k=0;k<list.count;++k) {
                const auto cell=s.sortedIds[list.node(k)-(s.bvh.triangleCount-1)];
                if (!(stationary&(1u<<s.cells[cell].block))) return;
            }
            saved[i]={unsigned(offsets[lo]),unsigned(offsets[lo+1]-offsets[lo])};
        }
        return;
    }

    // The 37 samples share a thin face slab. Keep a margin around it so
    // a small motion can reuse this candidate set, even across cell edges.
    const double h = cell.hi[a]-cell.lo[a];
    const int base = s.bvh.triangleCount-1;
    int stack[surface::kLbvhStackSize], depth = 0;
    stack[depth++] = 0;
    Candidates list{};
    list.wholeHole=wholeHole;
    list.clearance = CUDART_INF_F;
    double padding=h*.5;
    while (depth) {
        const int node = stack[--depth];
        const auto box = s.bvh.boxes[node];
        const double gap=slabGap(box,slab);
        if (gap > padding) {
            list.clearance = fminf(list.clearance,__double2float_rd(gap));
        } else if (node < base) {
            stack[depth++] = s.bvh.left[node];
            stack[depth++] = s.bvh.right[node];
        } else if (!list.append(node)) {
            // First retry the actual slab without any reuse margin.
            // If it still does not fit, volumeDonor traverses the BVH.
            if (!(padding>0)) break;
            padding=0;
            list.count=0;
            list.clearance=CUDART_INF_F;
            stack[0]=0;
            depth=1;
        }
    }
    current[i] = list;
}

__global__ void checkWholeFaces(Search s, const ReceiverKey* keys, unsigned n, Candidates* lists) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto& list=lists[i];
    if (!list.wholeHole || !list.valid()) return;
    const ReceiverKey key=keys[i];
    constexpr int normal[] = {4,2,1,3,0,5};
    const auto box=probeSlab(octree::cellBox(s.tree.grid,key.code,key.level),normal[key.side]);
    const auto query=surface::toBoxF(box);
    const Vec3d lo{box.lo[0],box.lo[1],box.lo[2]},hi{box.hi[0],box.hi[1],box.hi[2]};
    const auto half=.5*(hi-lo);
    unsigned found=0;
    for (unsigned k=0;k<list.count;++k) {
        const auto node=list.node(k);
        if (!surface::overlaps(s.bvh.boxes[node],query)) continue;
        const auto cell=s.sortedIds[node-(s.bvh.triangleCount-1)];
        const auto& m=s.initial[cell];
        if (!m.strictBase) return;
        const auto r=lo-s.cells[cell][0]+half-m.p;
        bool inside=true, outside=false;
        const auto axis=[&](Vec3d row,float limit){
            const double extent=fabs(row.x)*half.x+fabs(row.y)*half.y+fabs(row.z)*half.z;
            const auto d=fabs(dot(row,r));
            inside &= m.inverse*(d+extent)<limit;
            outside |= m.inverse*(d-extent)>m.outer(limit);
        };
        axis(m.yz,m.inner.x); axis(m.zx,m.inner.y); axis(m.xy,m.inner.z);
        if (outside) continue;
        if (found || !inside) return;
        found=k+1;
    }
    list.interiorSlot=found;
}

// Compact only the unresolved rows. The unused prefix of the donor
// pool holds this permutation. Single-link rows store their donor directly.
__global__ void selectRows(Search s, const Candidates* lists, unsigned n, unsigned background,
                           unsigned* active, unsigned* starts, std::uint64_t* lengths,
                           unsigned* counters,const uint2* saved,const Connection* links,
                           unsigned oldCount,unsigned capacity) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (!i) lengths[n]=0;
    if (i<background && lists[i].interiorSlot) {
        const auto& list=lists[i];
        const unsigned leaf=list.node(list.interiorSlot-1)-(s.bvh.triangleCount-1);
        starts[i]=s.backgroundCount+s.sortedIds[leaf];
        lengths[i]=1;
        if (list.reused) atomicAdd(counters+1,kSamples);
    } else if (i<background && saved && saved[i].y) {
        const auto row=saved[i];
        lengths[i]=row.y;
        atomicAdd(counters+1,kSamples);
        atomicAdd(counters+6,1u);
        if (row.y==1) starts[i]=s.backgroundCount+(links[row.x].donor-oldCount);
        else {
            const auto start=atomicAdd(counters+3,row.y);
            atomicAdd(counters+5,row.y-1);
            starts[i]=start;
            if (start+row.y<=capacity) for (unsigned k=0;k<row.y;++k)
                active[std::size_t(n)+start+k]=s.backgroundCount+(links[row.x+k].donor-oldCount);
        }
    } else active[atomicAdd(counters+4,1u)]=i;
}

constexpr unsigned sampleThreads=128;

__global__ void updateSamples(Search s, const Face* faces, const unsigned* active, unsigned count, unsigned background,
                              const Candidates* lists, const unsigned* old, unsigned prior,
                              unsigned* next, Hit* hits, unsigned* counters, const std::uint64_t* previous) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned f=i/kSamples<count ? active[i/kSamples] : kMissing, k=i%kSamples;
    // Each thread can defer at most one hit. Preserve the original slot
    // and mixed-face evidence regardless of the order of queue writes.
    struct Pending { double x,y,z; unsigned slot,holeBit; };
    __shared__ Pending queue[sampleThreads];
    __shared__ unsigned size;
    if (!threadIdx.x) size=0;
    __syncthreads();
    if (f<background) {
        const auto& list=lists[f];
        if (!s.initial || !list.valid()) {
            hits[i]=sampleDonor(s,faces[f],k,nullptr,lists+f,counters+1);
        } else {
            Vec3d point;
            const auto hit=sampleDonor(s,faces[f],k,nullptr,lists+f,counters+1,&point);
            if (hit.id!=kMissing) hits[i]=hit;
            else queue[atomicAdd(&size,1u)]={point.x,point.y,point.z,i,hit.holeBit};
        }
    } else if (f!=kMissing) {
        const auto j = (f-background)*kSamples+k;
        unsigned hint = prior ? old[j] : kMissing;
        if (previous && hint != kMissing) hint = previous[hint];
        hits[i] = sampleDonor(s,faces[f],k,&hint,nullptr,counters+1);
        next[j] = hits[i].id >= s.backgroundCount ? kMissing : hint;
    }
    __syncthreads();
    if (threadIdx.x<size) {
        const auto job=queue[threadIdx.x];
        auto hit=volumeDonor(s,{job.x,job.y,job.z},kMissing,lists+active[job.slot/kSamples]);
        hit.holeBit=job.holeBit;
        hits[job.slot]=hit;
    }
}

// One thread per receiver. Mirror the strict/relaxed and mixed quadrant
// checks of the static path, then sort a unique row directly in hit storage.
__global__ void reduceFaces(const unsigned* active, unsigned count, Hit* hits, std::uint64_t* offsets,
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
    const unsigned f=active[i];
    if (!n || (mixed && occupied != holes)) atomicMin(counters+2,f);
    offsets[f] = n;
    // The temporary pool is unordered. Offsets below restore the exact
    // receiver order without keeping all raw samples for the whole grid.
    if (n==1) {
        starts[f]=row[0].id;
        return;
    }
    if (!n) return;
    const unsigned start=atomicAdd(counters+3,unsigned(n));
    atomicAdd(counters+5,unsigned(n-1));
    starts[f]=start;
    if (start+n<=capacity) {
        for (int j=0; j<n; ++j) ids[start+j]=row[j].id;
    }
}

__global__ void emitLinks(const Face* faces, unsigned count, const std::uint64_t* offsets,
                          const unsigned* starts, const unsigned* ids, Connection* links) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    if (offsets[i+1]-offsets[i]==1) {
        links[offsets[i]]={faces[i],starts[i]};
        return;
    }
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
    gpu::DeviceArray<BlockRange> groups;
    gpu::DeviceArray<unsigned> movement;
    gpu::DeviceArray<uint2> saved;
    unsigned oldCount=0;
    // Counters in order: box motion, reused samples, first missing
    // receiver, pooled donor IDs, unresolved rows, extra links, replayed rows.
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
    if (blocks.size()>1 && blocks.size()<=16) {
        std::vector<BlockRange> groups;
        for (unsigned i=0;i<ends.size();++i) groups.push_back({i ? ends[i-1]:0u,ends[i],-1});
        cache->groups.upload(groups);
        cache->movement.resizeDiscard(groups.size());
    }
    for (const auto f : top) {
        const auto i = std::upper_bound(ends.begin(),ends.end(),f.cell)-ends.begin();
        if (blocks[i].volume.types[f.cell-(i ? ends[i-1] : 0)] == 10) cache->padding += kSamples-kTetSamples;
    }
    cache->boxes.resizeDiscard(view.nearCount);
    cache->counters.resizeDiscard(7);
    cache->counters.fillBytes(0xff);
    checkJacobians<<<(view.nearCount+127)/128,128>>>(view.nearCells,view.nearCount,cache->counters.data());
    gpu::check(cudaGetLastError(),"check moving near-wall cells");
    if (cache->counters.download()[0] != kMissing) throw std::invalid_argument("invalid moving cell Jacobian");
    return cache;
}

void connectFrame(DonorCache& c, MotionView& view, const unsigned* neighbors,
                  surface::LbvhView volume, const unsigned* ids, const std::uint64_t* previous,
                  octree::LocalGraph graph,unsigned stationary,gpu::DeviceArray<unsigned>& compact,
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
    c.ids.resizeDiscard(std::max<std::size_t>(2ull*count,c.ids.size()));
    c.counters.fillBytes(0);
    gpu::check(cudaMemset(c.counters.data()+2,0xff,sizeof(unsigned)),"reset missing receivers");
    const unsigned prior = c.prior;
    c.prior = 0; // no stale certificates after a failed update
    // Per-block bounds pay off on a stationary donor patch. With all
    // bodies moving, retain the cheaper single displacement comparison.
    const unsigned groupCount=stationary ? c.groups.size():0;
    if (groupCount) c.movement.fillBytes(0);
    auto* movement=groupCount ? c.movement.data():c.counters.data();
    trackBounds<<<(view.nearCount+127)/128,128>>>(search,c.boxes.data(),prior!=0,movement,
        c.groups.data(),groupCount);
    gpu::check(cudaGetLastError(),"bound donor motion");
    const bool replay=stationary && prior && r.background;
    if (replay) c.saved.resizeDiscard(r.background);
    auto* saved=replay ? c.saved.data():nullptr;
    if (r.background) {
        previousFaces<<<(r.background+127)/128,128>>>(search,r.faces.data(),r.background,c.nextKeys.data(),
            c.keys.data(),prior,c.lists.data(),c.nextLists.data(),movement,c.groups.data(),groupCount,
            stationary,c.offsets.data(),saved);
        gpu::check(cudaGetLastError(),"match previous receiver faces");
    }
    c.offsets.resizeDiscard(count+1);
    if (cache && r.background) {
        checkWholeFaces<<<(r.background+127)/128,128>>>(search,c.nextKeys.data(),r.background,c.nextLists.data());
        gpu::check(cudaGetLastError(),"classify interior receiver faces");
    }
    std::vector<unsigned> counters;
    unsigned pool=0;
    for (;;) {
        // Replay can write pooled IDs before the pending count is known.
        // Reserve a disjoint work list prefix for that case.
        selectRows<<<(count+127)/128,128>>>(search,c.nextLists.data(),count,r.background,c.ids.data(),
            c.starts.data(),c.offsets.data(),c.counters.data(),saved,c.links.data(),c.oldCount,
            std::min<std::size_t>(samples,c.ids.size()-count));
        gpu::check(cudaGetLastError(),"compact unresolved receiver rows");
        unsigned pending;
        gpu::check(cudaMemcpy(&pending,c.counters.data()+4,sizeof(unsigned),cudaMemcpyDeviceToHost),
                   "read unresolved receiver count");
        pool=replay ? count : pending;
        for (unsigned first=0; first<pending; first+=batch) {
            const auto n=std::min(batch,pending-first);
            const auto* active=c.ids.data()+first;
            updateSamples<<<(n*kSamples+sampleThreads-1)/sampleThreads,sampleThreads>>>(
                search,r.faces.data(),active,n,r.background,
                c.nextLists.data(),c.hints.data(),prior,c.nextHints.data(),hits,c.counters.data(),previous);
            gpu::check(cudaGetLastError(),"incremental donor search");
            reduceFaces<<<(n+127)/128,128>>>(active,n,hits,c.offsets.data(),c.counters.data(),
                c.starts.data(),c.ids.data()+pool,std::min<std::size_t>(samples,c.ids.size()-pool));
            gpu::check(cudaGetLastError(),"check moving receivers");
        }
        counters=c.counters.download();
        if (counters[2]!=kMissing || counters[3]<=c.ids.size()-pool) break;
        // Dense donor fans can exceed the initial estimate. Grow to the
        // measured total and replay with the same unmodified input hints.
        c.ids.resizeDiscard(std::size_t(pool)+std::min<std::size_t>(samples,counters[3]+counters[3]/8ull));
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
    const auto total=count+counters[5];
    c.links.resizeDiscard(total);
    emitLinks<<<(count+127)/128,128>>>(r.faces.data(),count,offsets,c.starts.data(),c.ids.data()+pool,c.links.data());
    gpu::check(cudaGetLastError(),"pack moving donor links");
    c.keys.swap(c.nextKeys);
    c.lists.swap(c.nextLists);
    c.hints.swap(c.nextHints);
    c.prior = r.background;
    c.oldCount = view.backgroundCount;
    view.links = c.links.data();
    view.linkCount = total;
    view.reusedSamples = counters[1];
    view.totalSamples = samples-c.padding;
    view.replayedFaces=counters[6];
    view.interiorFaces = count-counters[4]-view.replayedFaces;
    view.compact = compact.data();
    view.receiverOffsets = r.offsets.data();
    view.receiverMasks = r.masks.data();
    view.receivers = r.faces.data();
    view.linkOffsets = offsets;
    view.backgroundReceivers = r.background;
    view.receiverCount = count;
}
} // namespace overset
