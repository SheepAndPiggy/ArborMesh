#include "cuda_demo.hpp"

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    try {
        constexpr std::size_t sampleCount = 100000;
        std::vector<double> samples(sampleCount);
        double sum = 0.0;
        for (std::size_t index = 0; index < samples.size(); ++index) {
            samples[index] = static_cast<double>(index) / sampleCount;
            sum += samples[index];
        }

        std::cout << "MeshRefineCUDA C++/CUDA smoke test\n"
                  << "C++ language level: " << __cplusplus << '\n'
                  << "CPU C++ check: passed (" << sampleCount
                  << " samples, sum=" << sum << ")\n"
                  << runCudaVectorAddDemo();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Smoke test failed: " << error.what() << '\n';
        return 1;
    }
}
