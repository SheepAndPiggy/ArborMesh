#include "cuda_demo.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void checkCuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return;
    }

    throw std::runtime_error(
        std::string(operation) + " failed: " + cudaGetErrorString(status)
    );
}

struct DeviceBufferDeleter {
    void operator()(float* pointer) const noexcept {
        if (pointer != nullptr) {
            cudaFree(pointer);
        }
    }
};

using DeviceBuffer = std::unique_ptr<float, DeviceBufferDeleter>;

__global__ void addVectors(
    const float* a,
    const float* b,
    float* result,
    int count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        result[index] = a[index] + b[index];
    }
}

}  // namespace

std::string runCudaVectorAddDemo() {
    constexpr int elementCount = 1 << 20;
    constexpr int threadsPerBlock = 256;
    constexpr float tolerance = 1.0e-5F;

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount == 0) {
        throw std::runtime_error("No CUDA-capable device was found");
    }

    checkCuda(cudaSetDevice(0), "cudaSetDevice");

    cudaDeviceProp properties{};
    checkCuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");

    int runtimeVersion = 0;
    checkCuda(cudaRuntimeGetVersion(&runtimeVersion), "cudaRuntimeGetVersion");

    std::vector<float> hostA(elementCount);
    std::vector<float> hostB(elementCount);
    std::vector<float> hostResult(elementCount);
    for (int index = 0; index < elementCount; ++index) {
        hostA[index] = static_cast<float>(index) * 0.5F;
        hostB[index] = static_cast<float>(index % 17) + 1.0F;
    }

    float* rawA = nullptr;
    float* rawB = nullptr;
    float* rawResult = nullptr;
    const std::size_t byteCount = hostA.size() * sizeof(float);

    checkCuda(cudaMalloc(&rawA, byteCount), "cudaMalloc(a)");
    DeviceBuffer deviceA(rawA);
    checkCuda(cudaMalloc(&rawB, byteCount), "cudaMalloc(b)");
    DeviceBuffer deviceB(rawB);
    checkCuda(cudaMalloc(&rawResult, byteCount), "cudaMalloc(result)");
    DeviceBuffer deviceResult(rawResult);

    checkCuda(
        cudaMemcpy(deviceA.get(), hostA.data(), byteCount, cudaMemcpyHostToDevice),
        "cudaMemcpy(a)"
    );
    checkCuda(
        cudaMemcpy(deviceB.get(), hostB.data(), byteCount, cudaMemcpyHostToDevice),
        "cudaMemcpy(b)"
    );

    const int blocks = (elementCount + threadsPerBlock - 1) / threadsPerBlock;
    addVectors<<<blocks, threadsPerBlock>>>(
        deviceA.get(),
        deviceB.get(),
        deviceResult.get(),
        elementCount
    );
    checkCuda(cudaGetLastError(), "addVectors kernel launch");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    checkCuda(
        cudaMemcpy(
            hostResult.data(),
            deviceResult.get(),
            byteCount,
            cudaMemcpyDeviceToHost
        ),
        "cudaMemcpy(result)"
    );

    for (int index = 0; index < elementCount; ++index) {
        const float expected = hostA[index] + hostB[index];
        if (std::abs(hostResult[index] - expected) > tolerance) {
            std::ostringstream message;
            message << "CUDA result mismatch at index " << index
                    << ": actual=" << hostResult[index]
                    << ", expected=" << expected;
            throw std::runtime_error(message.str());
        }
    }

    std::ostringstream report;
    report << "CUDA device: " << properties.name << '\n'
           << "Compute capability: " << properties.major << '.'
           << properties.minor << '\n'
           << "CUDA runtime: " << runtimeVersion / 1000 << '.'
           << (runtimeVersion % 1000) / 10 << '\n'
           << "CUDA vector-add check: passed (" << elementCount
           << " elements)\n";
    return report.str();
}
