#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpu {

// Only a mesh worker executing on the current device's default stream
// can opt into its private pool. No change to CUDA's process-wide pools.
namespace detail {
inline thread_local cudaMemPool_t workerPool=nullptr;
}

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(status)
        );
    }
}

// Owning, non-copyable array in device memory.
template <typename T>
class DeviceArray {
public:
    DeviceArray() = default;
    explicit DeviceArray(std::size_t count) {
        resizeDiscard(count);
    }
    ~DeviceArray() {
        reset();
    }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    DeviceArray(DeviceArray&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)),
          capacity_(std::exchange(other.capacity_, 0)) {
    }

    DeviceArray& operator=(DeviceArray&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
            capacity_ = std::exchange(other.capacity_, 0);
        }
        return *this;
    }

    // Sets the size; existing contents are NOT preserved when the
    // capacity has to grow. Shrinking keeps the allocation.
    void resizeDiscard(std::size_t count) {
        if (count > capacity_) {
            reset();
            if (count > 0) {
                auto** ptr=reinterpret_cast<void**>(&data_);
                if (detail::workerPool)
                    check(cudaMallocFromPoolAsync(ptr,count*sizeof(T),detail::workerPool,nullptr),
                          "allocate mesh workspace");
                else check(cudaMalloc(ptr,count*sizeof(T)),"cudaMalloc");
            }
            capacity_ = count;
        }
        size_ = count;
    }

    void reset() noexcept {
        if (data_ != nullptr) {
            if (detail::workerPool) cudaFreeAsync(data_,nullptr);
            else cudaFree(data_);
        }
        data_ = nullptr;
        size_ = 0;
        capacity_ = 0;
    }

    void upload(const T* host, std::size_t count) {
        resizeDiscard(count);
        if (count > 0) {
            check(
                cudaMemcpy(data_, host, count * sizeof(T), cudaMemcpyHostToDevice),
                "cudaMemcpy host to device"
            );
        }
    }

    void upload(const std::vector<T>& host) {
        upload(host.data(), host.size());
    }

    std::vector<T> download() const {
        std::vector<T> host(size_);
        if (size_ > 0) {
            check(
                cudaMemcpy(host.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost),
                "cudaMemcpy device to host"
            );
        }
        return host;
    }

    void fillBytes(int value) {
        if (size_ > 0) {
            check(cudaMemset(data_, value, size_ * sizeof(T)), "cudaMemset");
        }
    }

    void swap(DeviceArray& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        std::swap(capacity_, other.capacity_);
    }

    T* data() noexcept {
        return data_;
    }
    const T* data() const noexcept {
        return data_;
    }
    std::size_t size() const noexcept {
        return size_;
    }
    bool empty() const noexcept {
        return size_ == 0;
    }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

}  // namespace gpu
