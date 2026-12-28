# 三维动网格 CUDA 接口

从三维 IBM 或 OverSet 运动对象调用 `updateDevice` 或 `updateBodies`，然后在主机上获取 `deviceMesh()`。它返回只读、可按值传入 CUDA 内核的 `mesh3d::DeviceMesh3D`。以下代码放入链接 `arbormesh` 的 .cu 文件即可使用。

```cpp
#include "DeviceMesh3D.hpp"

__global__ void examine(mesh3d::DeviceMesh3D grid, unsigned* neighbors,
                        unsigned* links, double* targets) {
    const auto i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= grid.cellCount()) return;
    unsigned count = 0, rows = 0;
    for (unsigned f=0; f<grid.faceCount(i); ++f) {
        const auto face = grid.adjacent(i,f);
        count += face.count;
        const auto row = grid.donors(i,f);
        rows += row.count;
        // row.data[j].donor is the compact donor ID in this frame.
    }
    neighbors[i] = count;
    links[i] = rows;
    if (grid.hasSizing()) {
        const auto c = grid.center(i);
        const double p[] = {c.x,c.y,c.z};
        targets[i] = grid.sizing.at(p);
    }
}

void inspect(overset::Motion3D& motion, const octree::Pose3D& pose) {
    motion.updateDevice(pose,true);
    const auto grid = motion.deviceMesh();
    const auto n = grid.cellCount();
    gpu::DeviceArray<unsigned> neighbors(n), links(n);
    gpu::DeviceArray<double> targets(grid.hasSizing() ? n : 0);
    examine<<<(n+127)/128,128>>>(grid,neighbors.data(),links.data(),targets.data());
    gpu::check(cudaGetLastError(),"examine");
    gpu::check(cudaDeviceSynchronize(),"complete frame");
}
```

IBM 调用 `motion.updateDevice(pose)` 即可。多个独立姿态传给 `updateBodies(poses)`。视图不拥有显存，更新后重新获取。跨 CUDA 流访问时，由调用方建立依赖并在下一次更新或释放对象之前完成消费。

| 接口 | 说明 |
|---|---|
| `cellCount()`、`vertexCount(i)`、`faceCount(i)` | 当前帧组合 VTU 单元数及本单元的顶点数和面数。调用方应传入有效索引。 |
| `vertex(i,k)`、`center(i)` | VTU 顺序的角点坐标、角点平均位置。 |
| `leafId(i)`、`cellId(leaf)` | 背景活动编号与完整树叶索引互转。近壁单元没有对应背景叶，被挖除的叶没有活动编号，均返回 `mesh3d::missing`。 |
| `level(i)` | 背景层级，近壁单元为 0。 |
| `region(i)`、`blockId(i)` | IBM 的 0、1、2 对应流体、CUT、封闭区域，块号为 0。OverSet 的 1、2、3 对应外部背景、Top 背景、近壁体。块号从 1 开始，外部为 0。 |
| `adjacent(i,f)` | 返回 0–4 个实际相邻单元及反面的编号。六面体局部面顺序 z−、y−、x+、y+、x−、z+。四面体顺序沿用输入体的 Foundation 编号。跨层时按剩余切向坐标轴由小到大编码象限，先出现的轴占低位。 |
| `boundary` | Interior、Domain、Periodic、Wall、Top、Hole、Mixed 分别表示内部、物理域边界、周期面、近壁物面、近壁顶面、被挖除的邻面和部分被挖除的粗面。缺少邻接时为 Unavailable。IBM 的 CUT 通过区域值判断。 |
| `shift`、`coarseQuadrant` | 将相邻单元移到查询侧时，沿对应坐标轴加上 shift。对面更粗时，coarseQuadrant 表示本面在对面上的象限。参见[逐轴周期与叶映射](periodic-3d.md)。 |
| `donors(i,f)` | 对应接收面的只读连接行，长度为 0 时不访问指针。混合面两侧都应检查供体行，不可仅根据边界类型推断。 |
| `view.receivers`、`view.linkOffsets`、`view.links` | 使用 CSR 行偏移直接按接收面遍历，行数为 `view.receiverCount`。偏移为 64 位。只有请求供体时才存在。 |
| `hasSizing()`、`hasDonors()` | 先检查可选数据是否可用。仅在需要完整几何尺寸时访问 `sizing.at(p)`。 |

首次调用 `deviceMesh()` 时会按需生成全域面邻接，固定网格可跨帧复用，自适应网格在更新后重新请求时生成。只需要叶数组时使用 `deviceView()`，可省去额外的每叶 24 字节邻接缓存。首次请求 OverSet 统一视图时，在参考近壁块上匹配内部面、壁面和 Top 并上传固定邻接，后续复用。已有轻量 `deviceView()` 和只输出 VTU 的命令不会触发这项额外初始化。更新过程仍有控制标量同步，获取视图不会把整帧数组下载到主机。完整示例和断言见 [OversetTest.cu](../tests/OversetTest.cu)。
