#include "PartitionTransfer.hpp"

#ifdef ARBORMESH_DRIVER_VMM
#include <cuda.h>
#endif

namespace octree::partition {

#if defined(ARBORMESH_DRIVER_VMM) && CUDA_VERSION >= 10020
void* mapOutbound(int owner,std::span<const int> devices,std::size_t capacity,std::size_t& reserved) {
    reserved=0;
    CUdevice source;
    if (cuDeviceGet(&source,owner)!=CUDA_SUCCESS) return nullptr;
    CUmemAllocationProp props{};
    props.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location={CU_MEM_LOCATION_TYPE_DEVICE,source};
    std::vector<CUmemAccessDesc> access;
    for (int id:devices) {
        CUdevice device;
        if (cuDeviceGet(&device,id)!=CUDA_SUCCESS) return nullptr;
        if (id!=owner && !peerCapable(id,owner,false)) continue;
        int supported=0;
        if (cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                 device)!=CUDA_SUCCESS || !supported) return nullptr;
        CUmemAccessDesc entry{};
        entry.location={CU_MEM_LOCATION_TYPE_DEVICE,device};
        entry.flags=id==owner ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_READ;
        access.push_back(entry);
    }
    if (access.size()<2) return nullptr;
    std::size_t granularity=0;
    if (cuMemGetAllocationGranularity(&granularity,&props,CU_MEM_ALLOC_GRANULARITY_MINIMUM)!=CUDA_SUCCESS ||
        !granularity) return nullptr;
    const auto bytes=((capacity-1)/granularity+1)*granularity;
    CUmemGenericAllocationHandle handle;
    if (cuMemCreate(&handle,bytes,&props,0)!=CUDA_SUCCESS) return nullptr;
    CUdeviceptr address;
    if (cuMemAddressReserve(&address,bytes,0,0,0)!=CUDA_SUCCESS) {
        cuMemRelease(handle);
        return nullptr;
    }
    const auto status=cuMemMap(address,bytes,0,handle,0);
    cuMemRelease(handle); // the mapping now holds the only reference
    if (status!=CUDA_SUCCESS) {
        cuMemAddressFree(address,bytes);
        return nullptr;
    }
    if (cuMemSetAccess(address,bytes,access.data(),access.size())!=CUDA_SUCCESS) {
        cuMemUnmap(address,bytes);
        cuMemAddressFree(address,bytes);
        return nullptr;
    }
    reserved=bytes;
    return reinterpret_cast<void*>(address);
}

void unmapOutbound(void* address,std::size_t bytes) noexcept {
    const auto ptr=reinterpret_cast<CUdeviceptr>(address);
    cuMemUnmap(ptr,bytes);
    cuMemAddressFree(ptr,bytes);
}
#else
void* mapOutbound(int,std::span<const int>,std::size_t,std::size_t& reserved) {
    reserved=0;
    return nullptr;
}
void unmapOutbound(void*,std::size_t) noexcept {}
#endif

} // namespace octree::partition
