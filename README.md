# MeshRefineCUDA

C++20 与 CUDA C++ 的 CMake 项目骨架。当前示例同时执行一项 CPU 计算和一项 GPU
向量加法，并通过 CTest 验证程序可以编译、运行以及使用 CUDA 设备。

## 环境

- CMake 3.24 或更高版本
- 支持 C++20 的 C++ 编译器
- CUDA Toolkit
- 可选：Ninja（更快的本地构建）

当前机器已验证：CMake 3.28.3、G++ 13.3、CUDA 13.4、Ninja 1.11.1。

## 构建与运行

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
./build/meshrefine_cuda_demo
```

Release 构建可使用独立目录：

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
./build-release/meshrefine_cuda_demo
```

配置后会生成 `build/compile_commands.json`，可供 `clangd` 等 C++ 工具使用。

## CUDA 架构

默认使用 `CMAKE_CUDA_ARCHITECTURES=native`，按构建机器的 GPU 自动选择架构。
如需生成可在其他 GPU 上运行的二进制文件，可显式指定：

```bash
cmake -S . -B build-sm80 -G Ninja \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-sm80
```

多个架构可用分号分隔，例如 `-DCMAKE_CUDA_ARCHITECTURES="80;90"`。

## 目录结构

```text
.
├── CMakeLists.txt
├── README.md
└── src
    ├── cuda_demo.cu
    ├── cuda_demo.hpp
    └── main.cpp
```
