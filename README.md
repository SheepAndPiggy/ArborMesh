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

## 可选的几何特征尺寸场

在 `octree_to_vtu` 或 `octree_export_dmh` 的现有命令上添加 `--feature-size`，`--level` 即为全局层级上限。默认命令仍将 CUT 单元统一细分到指定层级。示例（坐标与 STL 单位一致）：

```bash
./build-release/octree_to_vtu --stl surface.stl --domain -4 -4 -2 4 4 2 \
  --root 1 1 0.5 --level 6 --feature-size --seed -3.8 -3.8 -1.8 --out mesh
```

| 选项 | 默认值 | 含义 |
|---|---:|---|
| `--sharp-angle` | 45° | 相邻面的几何法向夹角超过阈值时划为尖锐边，边上的目标层级为上限 |
| `--circle-points` | 20 | 每整圆的目标单元数，曲率尺寸为 `h_c = 2π/(n_d max( abs(k1), abs(k2) ))` |
| `--gap-layers` | 4 | 跨越局部厚度的目标层数，窄隙尺寸为 `h_f = 2r/n_g` |
| `--gradation` | 1.1 | 空间尺寸梯度上界为 `alpha - 1`，要求 `alpha > 1` |

尺寸使用世界坐标。取实际根单元的最长边为 `h_b`，最小允许尺寸为 `h_min = h_b / 2^(max_level-1)`。特征边识别使用绕序一致的三角面，按坐标精确合并 STL 重复顶点。开放边终止曲率平均，非流形边按尖锐边处理。曲率张量只在尖锐边分隔的连续面扇上做等权平均。

每个三角形从重心沿正、负几何法向各采一个球。GPU 在已构建的 LBVH 上逐步缩小可行半径，分别求球与候选三角形面内、边内和顶点的首次相切半径。尺寸场仅需半径不超过 `h_b n_g/2` 的球。`SizeField::medialBalls()` 保存球心、半径和接触三角形编号，顺序跟随 LBVH；`contact == -1` 表示该方向未取得可用球。结果是离散中轴样本。接触检测覆盖整个目标三角形，但每面只有一个发球点，过粗的物面仍可能漏采很局部的薄隙。一个球的约束保守地施加到两个接触面，较大的面可能因此多细分。

表面尺寸取线性插值的顶点曲率尺寸与所在面窄隙尺寸的较小值，并限制在 `[h_min, h_b]`。借用 Bawin 等（2021）式 (18)、(22) 的梯度约束，本实现求连续下包络 `h(x) = min(h_b, min_y [h_surface(y) + (alpha-1) |x-y|])`，其中 `y` 遍历三角面。LBVH 节点存储子树最小尺寸，结合距离下界剪枝。此处用球直径估算局部厚度并在细分时直接查询尺寸场；论文原算法用 Delaunay/Voronoi MEDIAL 并在固定背景树上限制梯度。

CUT 单元查询裁剪到单元内部的三角面尺寸最小值及八角点的场值，非 CUT 单元查询中心。以最长边满足目标尺寸为停止条件，GPU 波前同时传播普通面邻接 2:1 和 CUT 面／边邻接约束。指定的局部加密区可与该模式叠加，其层级须在全局上限内。STL/VTU 读入仍在主机，新几何计算与查询复用设备上的三角面和 LBVH。
