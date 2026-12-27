# 三维 GPU 网格接入

只需链接 CMake 目标 `arbormesh`，使用公开目录 `include`。示例和回归见 [MeshAccess3DTest.cu](../tests/MeshAccess3DTest.cu)。既有 `FixedMotion3D`、`AdaptiveMotion3D` 和 OverSet 接口继续可用。使用这些接口无需安装 DMH SDK。

## 更新和借用

```cpp
#include <ArborMesh3D.hpp>

void firstFrame(const mesh::Geometry& reference, const mesh::Vec3d* devicePoints,
                octree::MotionGrid3D cfg) {
    cfg.classifyZones = false;
    octree::AdaptiveMotion3D motion(cfg, reference);
    const octree::VertexFrame3D body{
        {devicePoints, reference.positions.size()}, {}, octree::VertexMemory::Device};
    const auto tree = motion.updateVertices({&body, 1});
    const auto surface = motion.surfaceView();
    const auto grid = motion.deviceMesh();
    // Use tree, surface and grid on device before another update or destruction.
}
```

- `tree` 是完整的 IBM 背景。层级 1 为根，叶按 Morton 码递增。读 `flags[i] & octree::LeafSurface` 判断闭盒相交，包含点接触。`cfg.classifyZones` 默认为 true。设为 false 时不要求种子、不建立连通分量，保留所有叶和 CUT，`partitionLeafCount()` 返回零。该选项仅限 IBM。
- `grid` 是[设备网格视图](device-mesh-3d.md)。面序为 z−、y−、x+、y+、x−、z+。先查 `hasRegions()` 和 `hasAdjacency()`。缺少分区时 `region(i)` 返回 `mesh3d::missing`，缺少所需邻接时 `adjacent` 返回 `Boundary::Unavailable`。真实计算域边界仍是 `Boundary::Domain`。
- `surface` 借用当前运动后的三角坐标、包围盒和固定层次树。`surface.bvh` 按排序下标 t 索引，`surface.inputIds[t]` 是按物体顺序拼接的原始面编号 i。`surface.bodyIds[i]` 是从零开始的物体编号，单个物体时指针为空。`surface.parents` 包含节点父索引。默认视图不计算法向，`nearestSurfacePoint` 在缺失相应法向时只返回无符号距离和足点，sign 为 0。
- 传入的顶点按原始编号排列，是应用本帧可选刚体变换前的绝对坐标。设备输入须已就绪。更新沿默认流执行。跨流请在输入与消费两侧建立事件依赖。所有视图均为只读借用，下一次更新尝试前须结束使用，不能依赖指针地址判断几何或拓扑是否仍有效。更新失败后重新提交有效帧再取视图。`surface.revision` 是每个运动对象成功发布的几何帧序号，相同坐标重复提交也会增加。

## 独立构造邻接和持有快照

从同一个 `OcTreeDeviceView` 调用 `octree::indexFaces(tree, buffer)` 可填充 `gpu::DeviceArray<unsigned>`。每个面只保存一个锚点，按 −x、+x、−y、+y、−z、+z 排列，地址是 `direction * count + leaf`。域边界锚点指向自身。需要四个子面时可直接调用 `mesh3d::ibmMesh(tree, buffer)`，再在设备上调用 `adjacent`。输入应为完整、已满足面 2:1 平衡的 IBM 树。缓冲区与原树需同时存活。已有物体网格优先用 `motion.deviceMesh()` 复用其邻接。

当应用需要跨越生产者的下一次更新保存上一帧树时，可以调用 `mesh3d::IbmSnapshot3D::capture(tree)`。返回的三个版本号在该快照内有意义。

| 字段 | 递增条件 |
|---|---|
| frame | 每次捕获 |
| topology | 首次捕获、网格坐标系改变、叶数或任意 Morton 码和层级改变 |
| flags | 拓扑更新、标志或区域内容改变、可选标签出现或消失 |

`snapshot.deviceView()` 和 `snapshot.deviceMesh()` 借用快照自己的设备存储，至该快照下一次 capture 或析构前有效。邻接按需建立，只在拓扑变化后重新生成。快照不持有物面、尺寸场、供体或物理场。已有自有拓扑的调用方可以只用借用视图，避免重复存储。

## 已有层次树的包围盒更新

`surface::refitTriangles(posed, parents, arrivals, boxes)` 复用已有的左右子树及三角形顺序，输入 `posed.triangles` 为更新后坐标。设三角形数为 n，父索引数组长 2n−1，根父索引为 −1，临时计数器长 n−1，输出盒长 2n−1。均为设备指针。将 `posed.boxes` 指向输出后再查询。此函数只更新包围盒，不会刷新法向。使用 `motion.surfaceView()` 时本帧已经完成重拟合，无需再调用。

## 相切和浮点边界

三角形与盒子的相交测试直接使用盒子端点。普通投影用双精度误差界筛选，临界投影使用浮点展开恢复符号。这样可区分贴边与间隔一个浮点单位的真实缝隙。设计参考 [Shewchuk 的自适应几何谓词](https://www.cs.cmu.edu/~quake/robust.html)。测试覆盖精确相切、两种绕序、斜边和斜面的最小间隔。使用正常 IEEE 双精度配置，避免启用会破坏误差补偿的重关联和快速数学选项。

## 有限线段的可见性

在 CUDA 核函数内读取当前姿态，检查两个世界坐标点之间是否有物面。无需法向、区域标签或额外的加速结构。

```cpp
// wall 为 surface::TriangleView3D，a 和 b 为 double[3]。
const auto hit = surface::firstSegmentHit(wall, a, b, tMin);
if (hit.triangle >= 0) {
    // 交点 a + hit.t * (b - a)，原始输入面号 hit.inputId
}
```

也可直接传 `surface::firstSegmentHit(bvh, a, b, tMin, inputIds)`。缺省下界为 0。命中参数位于 `(max(0,tMin), 1]`，下界按**参数**传入。需要跳过物理长度 δ 时用 δ 除以线段长度。参数为双精度，比较的是返回的浮点值。上界命中有效，不能用 t=1 判断未命中。

对两侧均测试，三角形包含共享边和顶点。完全共面、退化面、零长线段、非有限端点与非有限下界不产生横穿。近乎平行时复核有向体积并按需补偿交点参数。参数相同时取较小 inputId。未提供映射时 inputId 等于排序面号。无命中返回 triangle=-1、inputId=UINT32_MAX。此接口不决定法向、边界条件或可微性。见[线段回归](../tests/SegmentHit3DTest.cu)。
