#include "cuda_tools.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace CUDATools{

void checkCuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return;
    }

    throw std::runtime_error(
        std::string(operation) + " failed: " + cudaGetErrorString(status)
    );
}

namespace {
template <typename T>
struct DeviceBufferDeleter {
    void operator()(T* pointer) const noexcept {
        if (pointer != nullptr) {
            cudaFree(pointer);
        }
    }
};
}

template <typename T>
using DeviceBuffer = std::unique_ptr<T, DeviceBufferDeleter<T>>;


}  // namespace
