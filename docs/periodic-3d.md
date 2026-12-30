# 三维周期面和动态叶映射

支持三维 IBM 和 OverSet 的完整笛卡尔背景树。可分别选择 x、y、z 中的任意轴，配对该轴两端的平移周期面。网格层负责几何平移、面邻接、子面覆盖、跨面平衡以及两次完成布局之间的交叠关系。边界条件、通量、求积、场量投影及其导数由调用方定义。

双翼独立运动、弯扭变形和靠近周期面的检查见[测试方法、更新速度和显存占用](periodic-validation-3d.md)。

## 直接使用

以下示例从仓库根目录运行。第一例在 x 最小端附近细化一个小区域，以 x 和 z 为周期轴。第二例记录两片机翼相邻保存帧的叶映射。

```bash
mkdir -p results
./build/arbormesh3d --surface examples/wall.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 4 --seed -2.75 1.75 -1.75 \
  --periodic xz --box -2.95 .05 -.3 -2.75 .15 .45 5 volume --out results/paired

python3 -B examples/flexible_wings.py results/twin --modes
./build/arbormesh3d --surface results/twin/wing.vtu --surface results/twin/wing.vtu \
  --body-motion results/twin/rigid.txt --deform results/twin/deform.txt --adaptive-motion \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --level 6 --seed -.9 -.9 -.9 \
  --cut-layers 2 --periodic xyz --leaf-map --export-every 8 --out results/twin/frames
```

| 选项 | 行为 |
|---|---|
| `--periodic xz` | x、z 周期，y 保留物理边界。可写作 `--periodic x --periodic z`。仅接受不重复的小写 x、y、z。省略时不配对。 |
| `--leaf-map` | 可独立用于运动网格。有两个以上保存帧时，从第二个保存帧开始写出映射。 |
| `--export-every N` | 仍计算每个时刻。以保存时刻为准建立表，始终包含首尾帧。例如帧 0、8、16 对应 0→8、8→16。 |

OverSet 沿用现有 `--overset-block wall.vtu volume.vtu top.vtu` 或 `--overset-config` 输入，每个块仍需显式 Top。可同时导出 `--donors`。本功能不替换近壁体网格的内部邻接或供体搜索。使用 ParaView 打开原有 VTU 或 `motion.pvd`，单元坐标保留在主域两端。CSV 提供额外拓扑，VTU 阅读器不会自动施加周期条件。

### 周期面表

静态输出为 `<前缀>_periodic.csv`，运动输出为 `frame_N_periodic.csv`。静态同名表已存在时会报错。单独的 `--dmh`、`--foundation-vtu` 写入其输出目录的 `periodic.csv`。`--dmh-out` 仍使用原生网格旁的表。Foundation 文件保留独立的两侧域边界，周期伙伴只由配套表表达。

每行表示一个不重复的实际交叠面片。表按低端叶号、轴、低端子面次序排列。所有编号从 0 开始。

| 字段 | 含义 |
|---|---|
| `axis`、`period` | 轴名与正周期长度。给低端面片的该轴坐标加上 period 得到高端位置。 |
| `low_leaf`、`high_leaf` | 完整背景树中的低端、高端叶号，包含挖孔位置。 |
| `low_cell`、`high_cell` | 同帧完整 VTU 中的活动背景编号。IBM 等于叶号，OverSet 用 −1 标记挖空位置。 |
| `low_side`、`high_side` | 六面体侧号 0–5 分别为 z−、y−、x+、y+、x−、z+。 |
| `low_part`、`high_part` | 4 表示整个面，0–3 表示粗面的四个象限。切向坐标轴按 x、y、z 递增排列，第一条轴的高半区贡献 1，第二条轴的高半区贡献 2。 |

同级面一对一。粗细交界一对四，四行各覆盖粗面四分之一。使用界面两侧单元盒在两个切向轴上的交集即可恢复面片。某方向只有一层单元时，低端面和高端面可以属于同一单元，仍有两个不同的侧号。

### 动态映射表

`frame_N_map.csv` 包含 `old_frame,new_frame,old_leaf,new_leaf,old_cell,new_cell,count,change`。只记录体积交集为正的叶对，接触面、边、点都不计入体积映射。连续编号压缩成一行，按下表从首项展开第 k 项，0 ≤ k < count。

| change | 旧叶号 | 新叶号 |
|---|---:|---:|
| unchanged | old_leaf + k | new_leaf + k |
| refined | old_leaf | new_leaf + k |
| coarsened | old_leaf + k | new_leaf |

活动单元编号同样递增或保持，−1 始终保持为 −1。遇到活动状态变化会切换记录。`unchanged` 指空间范围相同，编号、分区、挖孔状态和供体仍可能改变。因而固定背景也能标明新暴露和移除的背景位置。近壁体单元没有 Morton 叶号，不进入此表。

## GPU 接口

使用 C++20 和 CUDA 链接 `arbormesh`。头文件和静态库必须来自同一版本。所有设备视图均为借用，下一次更新前完成消费。独立操作可传 CUDA 流，跨流由调用方建立事件依赖。

```cpp
#include <ArborMesh3D.hpp>

void configure(octree::MotionGrid3D& cfg) {
    cfg.periodic = octree::PeriodicAxes::X | octree::PeriodicAxes::Z;
    cfg.trackLeafMap = true;
}

void staticGrid(octree::Domain domain, mesh::Vec3d root) {
    octree::OcTreeData ibm(domain, root, octree::PeriodicAxes::X);
    octree::OcTreeData over;
    over.buildOversetGrid(domain, root, octree::PeriodicAxes::All);
}
```

### 查询邻居

先在主机取 `const auto mesh = motion.deviceMesh();`。下例计算一个邻居在本单元一侧的中心坐标。已有邻接的调用方无需再创建独立配对表。

```cuda
#include <ArborMesh3D.hpp>

__device__ mesh::Vec3d neighborCenter(mesh3d::DeviceMesh3D grid, unsigned i,
                                     unsigned side, unsigned k) {
    const auto face = grid.adjacent(i, side);
    // Caller has checked k < face.count.
    auto q = grid.center(face.cells[k].cell);
    if (side == 2 || side == 4) q.x += face.shift;
    else if (side == 1 || side == 3) q.y += face.shift;
    else q.z += face.shift;
    return q;
}
```

- 完整周期面为 `Boundary::Periodic`，物理域边界为 `Boundary::Domain`。对低端查询，`shift` 为负周期长度，高端查询为正，沿相应的坐标轴相加。OverSet 遇到孔或部分缺失，仍返回 `Hole` 或 `Mixed`，平移量保留。
- `cells[k]` 给出活动邻居编号及其对面侧号。`quadrant[k]` 是当前面上的位置，整面为 0。当前面较细时，`coarseQuadrant` 指示其位于对面粗面的哪个象限。单侧查询采用原有邻接口径，和独立配对表的整面标记 4 有区别。
- 原始 `octree::indexFaces` 的六个方向顺序为 −x、+x、−y、+y、−z、+z，仅保存每面最小角的邻居锚点。相同的叶号本身不足以判定物理边界，需考虑周期自配对。
- 周期轴的 `locatePoints`、`locateLeaf`、种子和点加密请求按半开区间定位，最大端映射到最小端。非周期轴仍接受恰好位于上界的点。可单独调用 `octree::wrapCoordinate(grid, axis, x)`。

### 只取周期面片

```cpp
#include <ArborMesh3D.hpp>

void collect(mesh3d::PeriodicPairs3D& owner, octree::OcTreeDeviceView tree) {
    const auto records = owner.build(tree);
    // records.data() is a device pointer. Pass it and records.size() to a kernel.
}
```

每个 `PeriodicPair3D` 占 12 字节。设备调用 `pair.patch(tree)` 得到低端闭面片的世界坐标盒，法向宽度为零。静态或固定背景只需构造一次。OverSet 用当前 `deviceMesh().cellId(pair.low)` 与 `cellId(pair.high)` 换算活动编号，`mesh3d::missing` 表示孔。单独的配对表不依赖全域六面邻接。构造先排除不可能触及低端的 Morton 块，GPU 计数、扫描、填表。主机回读两个 64 位量，用于确定长度和拒绝未平衡网格。返回数组在同一流消费，至下一次构造或对象析构前有效。

### 动态新旧叶映射

在 `MotionGrid3D` 上开启 `trackLeafMap` 后，IBM 和 OverSet 都可在正常更新后直接调用 `motion.leafMap()`。该选项与周期轴互相独立，默认均关闭。下例只读取几何对应关系。

```cuda
#include <ArborMesh3D.hpp>

__global__ void inspectOverlap(mesh3d::LeafMapView3D map, unsigned* oldCounts) {
    const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < map.newCount) {
        const auto old = map.oldForNew(i);
        oldCounts[i] = old.count();
        // Old indices run from old.begin (inclusive) to old.end (exclusive).
    }
}

void inspect(octree::IbmMotion3D& motion, octree::Pose3D pose,
             gpu::DeviceArray<unsigned>& counts) {
    motion.updateDevice(pose);
    const auto map = motion.leafMap();
    if (!map.oldCount) return;
    counts.resizeDiscard(map.newCount);
    inspectOverlap<<<(map.newCount-1)/128+1,128>>>(map, counts.data());
    gpu::check(cudaGetLastError(), "inspect leaf transitions");
}
```

- 首次成功建网时没有前一帧，`oldCount` 为 0。只推进物面姿态不会产生新的网格映射。如果更新过程中已经开始替换网格却未能完成分区或供体检查，下一次成功建网会重新建立起点，避免复用失败帧。未启用跟踪时调用 `leafMap()` 会抛出异常。
- `newForOld(i)` 和 `oldForNew(j)` 返回正体积相交的叶区间 `[begin,end)`。两者的 `change` 都按从旧到新的方向解释。超出范围时返回空区间和 `LeafChange::Invalid`。
- `Unchanged` 表示同一空间单元。`Refined` 表示一个旧叶对应多个新叶。`Coarsened` 表示多个旧叶合为一个新叶。跨多级时看完整区间，不能假定子单元总是 8 个。固定背景使用 `LeafMapView3D::identity` 表示恒等映射，两个底层指针为空，区间方法仍有效。
- 两端都使用完整背景的 Morton 叶号。OverSet 的洞也在完整划分中。需要上帧的活动编号、分区、几何或应用场时，请在更新前保留相应的旧数据。这里不会为近壁体单元复制一棵八叉树。
- 自动映射在完整更新和最终平衡后发布，至下一次更新尝试前有效。不要把中间拆分的临时序号、近壁供体索引或上一帧的叶号当作新叶号。

### 手动控制映射寿命

两帧都驻留时可直接用 `index.build(oldTree, newTree, stream)`。需要跨过若干步时可先 `capture`，再 `advance`。返回设备视图由索引对象持有。两棵树应是同一格点定义下的完整、无重叠、按 Morton 码递增的背景划分，区域和叶数可以不同。域端点、根划分、周期轴或 IBM / OverSet 格点约定变化时会拒绝映射。

```cpp
#include <ArborMesh3D.hpp>

void compareSaved(octree::IbmMotion3D& motion, mesh3d::LeafMap3D& index,
                  const octree::Pose3D& first, const octree::Pose3D& last) {
    index.capture(motion.updateDevice(first));
    const auto map = index.advance(motion.updateDevice(last));
    // The last layout is now the source for the next advance.
}
```

每个叶覆盖一个完整 Morton 子树，两个同根划分的重叠区间只能嵌套或重合。对于来源叶，目标树中不大于其起始码的最后一个起点给出首个交叠叶。相邻起点的秩确定区间末端。多个同胞对应同一祖先时，其起始索引相等，利用反向索引区分合并和原位保留。大网格每隔 128 叶先求锚点，普通叶仅搜索锚点限定区间。相对偏移猜测始终验证实际键值。矩形根阵列在 Morton 空间的空洞无需补齐。

手动索引的两个方向各占每叶 4 字节及一个末端值。`capture` 另需每个历史叶 8 字节保存起始码。自动路径直接复用单轮更新交换出的旧键。若尺寸场、宽 CUT 邻层或外部请求还需要多轮细分，首轮结束时交换旧键和已用完的偏移缓冲区，避免复制全部起始码。最终的双向数组使用分区、供体计算完成后闲置的工作空间。工作空间容量不足时仍会扩容。映射内核不下载叶数组，也不决定流场的守恒转移方法。

## 范围与约定

1. 本阶段采用直角坐标平移周期。跨面层级差至多 1。IBM 在 CUT 邻接上原有的面、棱约束继续生效，OverSet 使用原有的面约束。OverSet 周期轴的余量由两端根均分，同级配对处两端的法向步长相等。
2. 固定背景预留跨面的 CUT 邻层。局部分区仅在可证明外部连通时收缩外部区域。周期轴有一端留出完整的外部条带时，可以把周期切面放在该条带内。两端都有物体窗口或种子可能在窗口内时，仍做全域检查。
3. `IbmMotion3D` 只在 `classifyZones=false` 且未设 `sizing` 时允许运动包络接触周期轴的端面。例如满展向薄板的两个端点可取主域的 z 最小值和最大值。实际顶点仍须留在包络内，非周期轴仍要求严格内含。需要两端几何一致时由调用方给出两侧的实际三角片。区域分类、尺寸场及 OverSet 保持原限制。不会自动切开越界物体、复制周期镜像、对任意几何最近点查询施加最小镜像，或转换物理向量。世界坐标的几何查询仍使用所给的实际几何。带宽、尺寸场和几何区域按输入坐标计算。
4. 本接口描述几何拓扑与坐标，不包含旋转周期、剪切周期和滑移界面。相邻面上的自由度编号、分量变换、插值阶次和边界通量由使用方决定。
