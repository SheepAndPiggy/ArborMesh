# MPI 三维 IBM

## 能力范围

`ARBORMESH_ENABLE_MPI` 默认关闭。启用后提供 `arbormesh_mpi`、`MpiIbm3D.hpp` 和 `arbormesh_mpi3d`。本阶段覆盖一张静态 IBM 网格的面相交加密、跨分区 2:1 和 CUT 约束、按种子分类、周期配对、幽灵叶、双向子面表和分片输出。每个 MPI 进程使用一个不同的 CUDA 设备。单机多卡的 `MultiGpuIbm3D` 保持独立，原来的 C++ 和命令行调用不需要 MPI。

按[多节点运行示例](../README.md#多节点三维-ibm实验)构建。各节点应使用兼容的可执行文件和 MPI 实现，进程间传输的几何记录要求相同的数据表示、字节序和结构布局。若不在目标 GPU 上编译，显式设置 `CMAKE_CUDA_ARCHITECTURES`。两台机器各运行几个进程由启动器决定。不要向同一台机器的多个进程重复分配同一张卡。

## 数据与通信

- 仅通信器的秩 0 需要传入 `MpiIbmInput`。全体进程按相同次序调用 `MpiIbm3D::localDevice(comm)` 与构造函数。也可直接指定当前进程自己的 CUDA 序号。代码核对设备 UUID。调用方持有通信器，调用集体输出时它仍须有效。
- 秩 0 读取物面，广播坐标、三角形、计算域和种子。各秩只生成本秩的完整根区间，交换每段的首尾 Morton 位置。物面仍按秩复制，各自在 GPU 上构建 LBVH。叶数组和局部连通域只覆盖本秩拥有的连续 Morton 根段。`--predict-load` 先对分给自己的根估算工作量，再由秩 0 汇集每根一个权重，求解并广播各段切点。只有切点变化的秩才重新生成自己的根。预测不参与几何判定。
- 使用标准 IBM 的直接平衡。各卡在原始细分树上从叶和 CUT 邻域生成缺失的祖先拆分请求，先在本地把依赖扩展到其他分区，再把去重排序后的远端键按目标秩分段。用 `MPI_Alltoall` 交换数量，`MPI_Alltoallv` 只传远端键，目的卡合并请求后生成平衡叶。首版走主机中转，普通 MPI 可用。参见 [NVIDIA 对支持设备指针的 MPI 和主机中转的说明](https://developer.nvidia.com/blog/introduction-cuda-aware-mpi/)。
- GPU 计算局部面连通分量。相邻秩按根面交换局部编号、层级和连通标签，在本地恢复幽灵叶及子面，只回传邻接表的起始行。全体共享的图仅包含种子及去重后的跨区分量对。详见[根面交换和核验](mpi-scaling.md#相邻分区直接恢复子面)。各进程分别写自己的 VTU，所有分片写入成功后才写 PVTU。应用中的单进程输入、设备和写出错误在下一次传输前集体报告。进程崩溃、网络和 MPI 运行时故障仍受 MPI 自身的错误处理约束。
- Morton 分区、边界副本和本地编号的设计参照 [Burstedde 等的并行八叉树工作](https://doi.org/10.1137/100791634)、[p4est 的幽灵层接口](https://p4est.github.io/api/p4est-latest/ghost.html) 和 [AMReX 的分区映射](https://github.com/AMReX-Codes/amrex/blob/development/Src/Base/AMReX_DistributionMapping.cpp)。这里以完整根为最小单元，包含 ArborMesh 的 CUT 等深约束。

## 求解器接入

```cpp
#include <MpiIbm3D.hpp>

void build(MPI_Comm comm, const octree::MpiIbmInput* inputOnRankZero) {
    const int device=octree::MpiIbm3D::localDevice(comm);
    octree::MpiIbm3D grid(comm,device,inputOnRankZero);
    gpu::check(cudaSetDevice(grid.device()),"select local mesh");
    const auto v=grid.view();
    // Launch local kernels on this device. Finish all readers before grid destruction.
    (void)v;
}
```

`view()` 返回借用的 `PartitionView3D`。当前进程的 `rank` 和 `faces[i].peer` 是所传通信器的秩。`reverse` 是对端完整面表的行号。`base+local` 为当前分区布局的稠密全局号，`remoteId(f)` 通过全体前缀与幽灵记录还原对端全局号。固定晶格中跨布局跟踪叶使用 `(code,level)`，唯一面用 `key(f)`，不能把稠密号当作长期标识。`rectangle(f)` 在本地坐标中给出真实子面矩形。将对端沿面轴平移 `f.shift(grid)` 后，两侧重合。不要单独把分区数组作为完整八叉树调用全域算法。`download()` 只下载本地叶。流场、求积、通量及场量交换由调用方负责。

## 验收

显式开启 `BUILD_TESTING`，单独构建硬件验收程序。普通 CTest 不启动 MPI。测试中的通信器按相反的进程顺序创建，分别核对根层、单种子与双种子。最后把种子放进一个 CUT 叶检查是否全员拒绝。

```bash
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release -DARBORMESH_ENABLE_MPI=ON -DBUILD_TESTING=ON
cmake --build build-mpi --target mpi_ibm_test -j 2
mpirun --host nodeA:3,nodeB:3 -np 6 ./build-mpi/mpi_ibm_test 9
```

仅验收程序会在秩 0 收集全部叶列并另建一张单卡参考树。逐项对照 Morton 码、层级、全部标记和区域，逐条核对幽灵记录、对侧行号、方向、唯一键、周期平移与交叠矩形。再按块读取完整单卡 `FacePatches3D`，筛出跨区项，逐片检查方向、粗面象限、端点和计数。参数 4 至 9 为细化层级，默认 6。

在两台 RTX 4090 D 节点上以 CUDA 12.9、Open MPI 4.0.3 验证。启动器采用 `--bind-to none --mca pml ob1 --mca btl self,vader,tcp --map-by slot`，`TMPDIR=/tmp`。此处默认 OpenFabrics 路径在预检中不可用，数据不代表 RDMA、NVLink 或 CUDA-aware MPI。以下为单种子 X/Z 周期与双种子 XYZ 周期加初始负载预测的两个独立正确性用例，不用于推断预测的速度。面数为无向子面数。

| 两机进程数 | 层级 | 每个用例的叶数 | 两例跨区面数 | 其中粗细面 | 其中周期面 | 两例远端拆分键 |
|---|---:|---:|---:|---:|---:|---:|
| 1 + 0 | 5 | 16,668 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 1 + 1 | 8 | 956,747 | 4,589 / 4,885 | 4 / 264 | 61 / 77 | 3,008 / 3,021 |
| 1 + 2 | 7 | 235,859 | 5,113 / 5,158 | 344 / 348 | 82 / 127 | 3,173 / 3,173 |
| 2 + 2 | 6 | 62,945 | 2,541 / 3,226 | 12 / 580 | 61 / 127 | 1,700 / 1,743 |
| 3 + 3 | 9 | 3,728,474 | 26,905 / 24,880 | 536 / 952 | 106 / 165 | 17,799 / 16,174 |

另以 README 的 `examples/wall.vtu` 生成 24,592 叶。两秩各有 12,296 叶，各发收 256 个键，共 812 对跨区面。四秩各有 6,148 叶，总共 1,096 个远端拆分键和 1,596 对跨区面。用 VTK 9.7.3 和 ParaView 自带的 VTK 9.2 阅读两组内联 PVTU，按单元展开连接后的八顶点坐标、单元类型、偏移、`level`、`surface`、`zone` 与 `arbormesh_multi3d --device 0` 输出完全一致。还检查了拒绝同卡重用、域外种子与已存在的输出目录，拒绝后原有 PVTU 及两个 VTU 的校验和未变。

## 数据口径与限制

- 时间均以秒给出。各阶段分别取进程最大值，包含相应的等待，不能相加作为总时间。`exchange_s` 计拆分键经主机中转和 MPI 交换，回传后的设备合并计入 `balance_s`。`stitch_s` 包括边界传输和连通合并。`build_s` 覆盖构造函数到本地设备视图可用，`total_s` 从解析参数后的同步点到可选写出完成，不含 MPI 初始化和析构。`rss_kib` 是 Linux 单进程主机峰值。
- `split_bytes` 只计发出的远端键，`interface_bytes` 计相邻进程之间的两轮面数据，以及分量对和种子发往其余进程的逻辑字节。均为应用层字节，不含 MPI 协议、元数据、输入广播和设备内部访问。
- 支持标准静态 IBM 和[固定分区动态更新](mpi-motion.md)。每秩至少一个根，根数和每秩叶数使用 32 位索引。层级大于 8 时必须比整数晶格最深层浅至少一级，以便编码。拆分缓冲不足或单秩收发键数超出 `INT_MAX` 时集体报错。
- 各秩保留物面和所有秩的分区端点。选择预测时，秩 0 需要容纳全体根的权重和前缀和，总根数不能超过 `INT_MAX`。面和幽灵单元只存于相关进程。种子和跨区分量关系仍在每个秩上合并，所有记录总计最多 `INT_MAX/2` 对。大量独立孔隙可能显著增加这张图。单个过重的根无法跨卡拆分。强弱扩展与固定局部几何扩大根数的测量见[跨节点测试](mpi-scaling.md)。
