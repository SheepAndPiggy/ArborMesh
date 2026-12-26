// Included by Donors.cu to use identical inverse maps and face samples.
namespace overset {
namespace {

struct ReceiverKey {
    octree::MortonCode code;
    unsigned level, side;
};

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
        // 1.74 exceeds sqrt(3) including float rounding. Internal boxes
        // are extrema of leaf bounds, so the same displacement bound holds.
        atomicMax(displacement,__float_as_uint(1.74f*delta));
    }
    prior[i] = box;
}

__global__ void previousFaces(Search s, const Face* faces, unsigned n, ReceiverKey* keys,
                              const ReceiverKey* old, unsigned prior, unsigned* matches) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto f = faces[i];
    const unsigned leaf = s.leaves[f.cell];
    const ReceiverKey key{s.tree.codes[leaf],s.tree.levels[leaf],unsigned(f.side)};
    keys[i] = key;
    unsigned lo = 0, hi = prior;
    while (lo < hi) {
        const auto mid = lo+(hi-lo)/2;
        const auto p = old[mid];
        if (p.code < key.code || (p.code == key.code && p.side < key.side)) lo = mid+1;
        else hi = mid;
    }
    matches[i] = lo < prior && old[lo].code == key.code && old[lo].level == key.level &&
                 old[lo].side == key.side ? lo : UINT32_MAX;
}

__global__ void updateSamples(Search s, const Face* faces, unsigned count, unsigned background,
                              const unsigned* matches, const Hint* old, unsigned prior,
                              Hint* next, Hit* hits, unsigned* counters, const std::uint64_t* previous) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    const auto f = i/kSamples, k = i%kSamples;
    if (f >= count) return;
    const bool bg = f < background;
    const unsigned oldFace = bg ? matches[f] : prior+f-background;
    Hint hint = prior && oldFace != UINT32_MAX ? old[std::size_t(oldFace)*kSamples+k] : Hint{kMissing,0};
    if (!bg && previous && hint.node != kMissing) hint.node = previous[hint.node];
    const auto hit = sampleDonor(s,faces[f],k,&hint,__uint_as_float(counters[0]),counters+1);
    if (bg && hit.id < s.backgroundCount) hint = {};
    if (!bg && hit.id >= s.backgroundCount) hint = {kMissing,0};
    next[i] = hint;
    hits[i] = hit;
}

// One thread per receiver. Mirror the strict/relaxed and mixed quadrant
// checks of the static path, then sort a unique row directly in hit storage.
__global__ void reduceFaces(unsigned count, Hit* hits, std::uint64_t* offsets, unsigned* invalid) {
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
    if (!n || (mixed && occupied != holes)) atomicMin(invalid,i);
    offsets[i] = n;
    if (!i) offsets[count] = 0;
}

__global__ void emitLinks(const Face* faces, unsigned count, const std::uint64_t* offsets,
                          const Hit* hits, Connection* links) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    for (auto j = offsets[i]; j < offsets[i+1]; ++j) {
        links[j] = {faces[i],hits[std::size_t(i)*kSamples+(j-offsets[i])].id};
    }
}
} // namespace

struct DonorCache {
    interface::Receivers receivers;
    gpu::DeviceArray<ReceiverKey> keys, nextKeys;
    gpu::DeviceArray<Hint> hints, nextHints;
    gpu::DeviceArray<Hit> hits;
    gpu::DeviceArray<surface::BoxF> boxes;
    gpu::DeviceArray<unsigned> matches, counters;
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
    cache->counters.resizeDiscard(3);
    cache->counters.fillBytes(0xff);
    checkJacobians<<<(view.nearCount+127)/128,128>>>(view.nearCells,view.nearCount,cache->counters.data());
    gpu::check(cudaGetLastError(),"check moving near-wall cells");
    if (cache->counters.download()[0] != kMissing) throw std::invalid_argument("invalid moving cell Jacobian");
    return cache;
}

void connectFrame(DonorCache& c, MotionView& view, const unsigned* neighbors,
                  surface::LbvhView volume, const unsigned* ids, const std::uint64_t* previous) {
    auto& r = c.receivers;
    r.build(view.tree,view.active,view.backgroundCount,neighbors);
    if (r.faces.size() > (UINT32_MAX-128)/kSamples) throw std::length_error("too many motion donor samples");
    const unsigned count = r.faces.size(), samples = count*kSamples;
    const Search search{view.tree,view.active,r.compact.data(),view.backgroundCount,volume,ids,view.nearCells};
    c.matches.resizeDiscard(r.background);
    c.nextKeys.resizeDiscard(r.background);
    c.nextHints.resizeDiscard(samples);
    c.hits.resizeDiscard(samples);
    c.offsets.resizeDiscard(count+1);
    c.counters.fillBytes(0);
    gpu::check(cudaMemset(c.counters.data()+2,0xff,sizeof(unsigned)),"reset missing receivers");
    const unsigned prior = c.prior;
    c.prior = 0; // no stale certificates after a failed update
    trackBounds<<<(view.nearCount+127)/128,128>>>(volume,c.boxes.data(),prior != 0,c.counters.data());
    gpu::check(cudaGetLastError(),"bound donor motion");
    previousFaces<<<(r.background+127)/128,128>>>(search,r.faces.data(),r.background,c.nextKeys.data(),
        c.keys.data(),prior,c.matches.data());
    gpu::check(cudaGetLastError(),"match previous receiver faces");
    updateSamples<<<(samples+127)/128,128>>>(search,r.faces.data(),count,r.background,c.matches.data(),
        c.hints.data(),prior,c.nextHints.data(),c.hits.data(),c.counters.data(),previous);
    gpu::check(cudaGetLastError(),"incremental donor search");
    reduceFaces<<<(count+127)/128,128>>>(count,c.hits.data(),c.offsets.data(),c.counters.data()+2);
    gpu::check(cudaGetLastError(),"check moving receivers");
    const auto counters = c.counters.download();
    if (counters[2] != kMissing) {
        Face f;
        gpu::check(cudaMemcpy(&f,r.faces.data()+counters[2],sizeof(f),cudaMemcpyDeviceToHost),"failed face");
        throw std::runtime_error("missing moving donor or mixed quadrant at cell "+std::to_string(f.cell)+
                                 " side "+std::to_string(f.side));
    }
    auto* offsets = c.offsets.data();
    thrust::exclusive_scan(thrust::device,offsets,offsets+count+1,offsets);
    std::uint64_t total;
    gpu::check(cudaMemcpy(&total,offsets+count,sizeof(total),cudaMemcpyDeviceToHost),"moving link count");
    c.links.resizeDiscard(total);
    emitLinks<<<(count+127)/128,128>>>(r.faces.data(),count,offsets,c.hits.data(),c.links.data());
    gpu::check(cudaGetLastError(),"pack moving donor links");
    c.keys.swap(c.nextKeys);
    c.hints.swap(c.nextHints);
    c.prior = r.background;
    view.links = c.links.data();
    view.linkCount = total;
    view.reusedSamples = counters[1];
    view.totalSamples = samples-c.padding;
}
} // namespace overset
