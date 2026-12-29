# 三维 GPU 网格接入

只需链接 CMake 目标 `arbormesh`，使用公开目录 `include`。示例和回归见 [MeshAccess3DTest.cu](../tests/MeshAccess3DTest.cu)。既有 `FixedMotion3D`、`AdaptiveMotion3D` 和 OverSet 接口继续可用。使用这些接口无需安装 DMH SDK。

头文件与静态库请使用相同版本，升级后重新编译调用方。实测结果、使用限制和复现步骤见[三维网格接入验证](mesh-access-validation-3d.md)。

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

## 唯一面片和逐面反查

六向锚点与组合更新的独立计时见[构建验证](face-index-3d.md)。

要固定每轴根数，可包含 `RootSpacing.hpp`，逐轴调用 `mesh::rootSpacing(域长, 根数)`，用返回值构造树或设置运动的 root。示例为 `mesh::rootSpacing(1.,93)`。直接传入双精度的 `1./93` 会使原有 floor 规则只创建 92 个根。读取实际网格宽度请用 `tree.grid()` 和 `cellBox`，不要把请求步长当成最终宽度。两种维度的命令行均支持 `--root-count`，原有 `--root` 规则不变。

需要按面遍历时，调用 [FacePatches3D](../include/FacePatches3D.hpp)。它覆盖完整的 2:1 平衡背景树，包括物理外边界、平移周期和非共形交界。IBM 保留所有区域；OverSet 编号为挖洞前的叶号。若只处理活动单元，分别检查两侧的 `deviceMesh().cellId(leaf)`，不要将缺失的单元当成物理域边界。近壁体与 Top 仍使用原有连接接口。

```cpp
#include <ArborMesh3D.hpp>

__global__ void areas(octree::OcTreeDeviceView tree, mesh3d::FacePatchView3D faces, double* out) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < faces.count) out[i] = faces.patches[i].area(tree);
}

void assemble(octree::OcTreeDeviceView tree, mesh3d::FacePatches3D& storage,
              gpu::DeviceArray<double>& out, cudaStream_t stream) {
    auto faces = storage.build(tree, stream);
    out.resizeDiscard(faces.count);
    areas<<<(faces.count-1)/256+1,256,0,stream>>>(tree, faces, out.data());
    gpu::check(cudaGetLastError(), "face areas");
}
```

- 每个正面积矩形只出现一次。粗细相接由粗侧持有，按象限 0–3 连续存放，其余双侧面由正向侧持有。外边界由唯一存在的叶持有，`boundary == Boundary::Domain`、`neighbor == missing`、`neighborSide() == -1`。周期自配对允许两个叶号相同。
- `direction` 是 owner 的外法向，顺序为 −x、+x、−y、+y、−z、+z。对面用 `direction ^ 1`。本地六面体编号调用 `ownerSide()` 和 `neighborSide()`。两侧子面用 `ownerPart`、`neighborPart`，4 表示整面，低位对应编号小的切轴。物理域边界编号等于 direction + 1。
- `box(tree)` 是 owner 侧实际坐标矩形。将邻侧坐标沿 `axis()` 加上 `shift(tree.grid)` 即对齐。周期两端直接使用各自端点，避免用根宽累加。求积、积分权重、通量和场量由调用方处理。
- 在设备上调用 `auto r = faces.face(leaf, direction)`，再访问 `faces.patches[r.first + q]`，其中 `q < r.count`。反查返回 1 或 4 个面片，越界返回空。用叶号和方向共同判断正反侧。只需周期面时可以继续用更小的 `PeriodicPairs3D`。
- 输入须是 Morton 顺序的完整背景，包含有效的 codes 和 levels。构建时检查面平衡，拒绝超过 32 位编号容量的表。每叶反查占 24 字节，每面片 12 字节；额外工作区含每叶 2 字节及分块扫描。构建只回读总数和错误标志，最后的写入在指定流上排队。换流前同步，旧视图在下次构建尝试前停止使用。拓扑不变可以复用，几何查询需传入匹配的树。
- [独立物理矩形核对、GPU 整层选择与计时](../tests/FacePatches3DTest.cu)包含 X/Z 周期且 Y 端各一层加密的通道。运行 `face_patches3d_test --bench` 可计时。

## 独立构造邻接和持有快照

从同一个 `OcTreeDeviceView` 调用 `octree::indexFaces(tree, buffer)` 可填充 `gpu::DeviceArray<unsigned>`。每个面只保存一个锚点，按 −x、+x、−y、+y、−z、+z 排列，地址是 `direction * count + leaf`。物理域边界锚点指向自身，周期面指向对侧，也可能自配对。需要四个子面时可直接调用 `mesh3d::ibmMesh(tree, buffer)`，再在设备上调用 `adjacent`。输入应为完整、已满足面 2:1 平衡的 IBM 树。缓冲区与原树需同时存活。已有物体网格优先用 `motion.deviceMesh()` 复用其邻接。

可启用 [逐轴周期、跨面平衡和新旧叶映射](periodic-3d.md)。只需知道新旧单元的对应区间时，启用 `MotionGrid3D::trackLeafMap` 并在更新成功后读取 `motion.leafMap()`，无需额外保存含分区标签的完整快照。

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

## 采样反馈和外部尺寸请求

`octree::Refinement3D` 在设备上接收两个来源的要求。物理模型、误差判据、运动导数和场转移由调用者定义。每个外部目标可给出最低层级、最大边长或两者；零表示不施加该项约束。最大边长与坐标单位相同，非等轴根按三轴最长边处理。

```cpp
#include <ArborMesh3D.hpp>

void advance(octree::IbmMotion3D& motion, octree::Refinement3D& requests,
             std::span<const octree::VertexFrame3D> frames,
             std::span<const octree::PointTarget3D> samples,
             std::span<const octree::Level> levels,
             std::span<const double> sizes) {
    // motion has already published the previous frame.
    requests.setLeafTargets(motion.deviceView(), levels, sizes);
    requests.setPoints(samples);
    const auto next = motion.updateVertices(frames, requests);
    const auto feedback = requests.pointResults();
    const auto oldIntervals = requests.leafResults();
    // next and both result spans point into device memory.
}
```

1. `samples` 是设备上的 `{point, level, maxEdge}` 列表，按点所在的单元加密。内部边界取坐标较大的一侧，域上界取最后一个单元。若一次插值需要多个支撑点，应提交这些位置。指针借用至下次 `setPoints`，跨帧可以原位改值。传空 span 清除。
2. `levels`、`sizes` 是旧叶序上的设备数组，可单独传入，非空时长度必须等于旧树叶数。调用后有效目标已在设备端按原叶的完整 Morton 区间保存，生产者可以换帧。每个区间内的所有后代都须满足该要求。调用 `clearLeafTargets()` 或传入两个空 span 清除。只在同一坐标系、根划分和 Morton 晶格上复用。移动窗口或周期平移须先由调用方统一坐标。
3. `updateDevice(pose, requests)`、`updateBodies(poses, requests)` 和 `updateVertices(frames, requests)` 只对本次更新应用请求。未传请求时恢复原策略，允许额外细化的区域粗化。固定背景仅检查覆盖。需要维护自己的树时，可调用 `layout.update(tree, bvh, level, layers, requests)`。常用的单级旧叶要求和任意点需求可直接参与稀疏拆分传播，几何 CUT 仍只由物面决定。
4. 对已建好的平衡 IBM 树可执行 `requests.apply(tree, maxLevel, wall, layers)` 补充细化。传入与当前 CUT 一致的 `surface::TriangleView3D`（无物面纯背景可省略），该操作不主动合并旧叶。若原布局由静态几何尺寸场生成，可将同一物面的 `feature::SizeField` 作为第五个参数传入，继续检查新子单元。如果拓扑发生变化，原有区域标签、邻接和覆盖映射失效，需重新获取。只诊断则用 `requests.assess(tree.deviceView(), maxLevel)`。
5. `setLeafBudget(n)` 为外部加密设置**最终叶数**上限。开启后用额外设备工作区暂存尝试结果，每次生成子单元之前检查包括平衡修复在内的数量。超限时整个附加加密回退到本帧的几何布局，不删减强制 CUT。基础布局本身已经超限时也会报告 `budgetExceeded`。这是叶数限制，不是显存字节硬限额。零关闭预算。

`pointResults()` 按输入顺序返回设备 span，含当前叶号、边长、要求和实际层级。`leafResults()` 只含有效启用或数值非法的旧叶请求，按原顺序紧凑排列，`sourceIndex` 关联原叶，`actual` 是整个原区间里的最低层级。目标边长小于可表示值时，要求层级以晶格深度加一表示。修改输入或再次执行前须完成消费。

| TargetStatus | 含义 |
|---|---|
| Met / Disabled | 满足 / 无要求 |
| Outside / Invalid | 点在域外 / 非有限坐标或非法边长 |
| LevelLimit | 要求超过允许的最高层 |
| Budget | 叶数预算不允许完成此次细化 |
| Coarse | 诊断或固定背景中当前层级不足 |

`requests.stats()` 可选回读未满足的点数和区间数。融合更新时 initialLeaves 为上次发布的输入树大小，后置加密时为本轮几何树大小。带尺寸场的动网格会保留原几何场，并在加密后修复平衡和 CUT 邻层。`SizeFieldView::at` 仍描述几何场，不包含离散的外部请求。

单独批量查找使用 `octree::locatePoints(tree, devicePoints, deviceLeafIds, hints, stream)`。可不传上次叶号和流，结果与提示允许共用同一缓冲区，仅在当前 Morton 区间仍包含该点时复用提示。周期轴越界时回绕，物理轴越界或非有限坐标返回 UINT32_MAX。对 OverSet 完整树返回挖孔前的叶号，需由 `DeviceMesh3D::cellId` 映射至活动单元。

[回归](../tests/Refinement3DTest.cu)同时检查精确预算、粗细界面和跨层区间。[双翼对照](../tests/RefinementBench3D.cu)使用与 `twin_motion3d` 一样的刚体输入。运行 `refinement_bench DIR 7 0 32768` 逐帧对照后置加密，第三个参数改为 3 可在一个预热周期后测量三个周期。

## 只推进几何、共用运动层次树

当应用只希望更新物面而暂不更新网格时，先保留上一帧自有的拓扑或调用 `IbmSnapshot3D::capture`。再对同一个 IBM 运动对象调用以下任一入口。

- `motion.poseBodies(poses, normals)`，输入一组绝对刚体姿态。
- `motion.poseVertices(frames, normals)`，输入各物体当前顶点和可选刚体变换。
- 正常重划网格时仍用 `motion.updateVertices(frames)` 或 `updateBodies`，之后取 `motion.surfaceView(true)`。同一帧无需再次调用 pose。

前两项返回 `surface::TriangleView3D`，默认 normals=true。只更新几何会让旧网格、分区、尺寸场视图失效，下一次正常更新后恢复。几何帧不能代替尺寸缓存的已验证参考帧。顶点输入为单物体设备数组且无需分区和几何尺寸缓存时，直接从输入读取顶点。现有多物体、主机输入和需要保存历史坐标的路径仍使用自有工作区。所有入口都验证输入点有限性和运动包络。

`surfaceView()` 无参数时不计算法向。`surfaceView(true)` 在同一姿态首次请求时，按当前双精度顶点计算有向面法向、角度加权顶点伪法向和边伪法向。第一次需在设备上索引连接，相同拓扑后续帧复用索引。坐标重合但编号不同的顶点不会跨物体焊接。

| 视图字段 | 顺序和单位 |
|---|---|
| faces[i] | 原始输入面 i 对应的三个顶点编号。顶点和面分别按输入物体顺序拼接 |
| adjacent[3*i+e] | 原始面 i 的 AB、BC、CA 三边相邻的原始面号。−1 是开放边，−2 是非流形或绕序不一致 |
| bvh.normals[t] | 排序面 t 的单位法向 |
| bvh.pseudoNormals[t] | 按 `TriangleFeature` 枚举取伪法向，使用前按需归一化。注意枚举中边的顺序为 AB、AC、BC |
| orientation | Unknown 未检查，Open 有开放边，Closed 每条边有两个反向半边，Inconsistent 存在异常边 |

Closed 仅证明上述边配对，不保证朝外、无自交或物体间无重叠。若需要内外符号，输入应是无自交、封闭且朝外的物面。开放片可进行距离、局部侧向及线段查询。外部已经维护姿态和排序时，也可为每个固定的 faces 与 inputIds 数组建立一个 `surface::NormalCache3D`，调用 `orient(frame)`。输入拓扑和排序映射须保持不变，revision 设置为零时强制重算。见[连接与变形回归](../tests/SurfaceFrame3DTest.cu)。

### 仅判断遮挡

`surface::anySegmentHit(frame, a, b, tMin)` 与检查 `firstSegmentHit(...).triangle >= 0` 使用相同区间与共享特征规则。只要发现一个有效交点就停止。可直接传 `surface::anySegmentHit(bvh, a, b, tMin, parents)`。最后一个参数非空时沿父索引回溯，无需维护遍历栈；为空时使用有界栈。不应通过此接口决定穿越顺序。需要跳过第一个交点时用 `firstSegmentHit` 取命中参数并再次查询。

两种查询都对包围盒做向外舍入的区间筛选。若已能证明下界以后的整段都在平面同侧，就无需精确计算起点自交。剩余情况仍检查双精度几何，包括近掠、共享边和顶点。`visibility_bench wing.vtu` 在四组各 141,161 条射线上逐条比较两种查询，再用 CUDA 事件计时。输入使用 `examples/pitch3d.py` 生成的参考翼，内部按 0.4 缩放。该微基准使用按三角面排序的采样云，只覆盖几何查询。

## 设备最近特征与批量采样

```cpp
#include <ArborMesh3D.hpp>

void sample(octree::IbmMotion3D& motion, std::span<const mesh::Vec3d> sites,
            std::span<surface::SurfaceSample3D> results, std::span<int> hints) {
    surface::QueryOptions3D options;
    options.maxDistance = 0.1;  // world units
    options.tieDistance = 1.e-12;
    options.refineSharedEdges = true;  // optional, default false
    surface::querySurface(motion.surfaceView(true), sites, results, options, hints);
}
```

设备数组等长，hints 可省略。缓存每点占 4 字节，首次将其填为 −1。每次查询都重新验证当前三角片，再用该距离作为搜索上界。缓存只影响访问顺序，即使点或物体换序也不会跳过更近的候选。调用接受可选末参数 CUDA 流，跨流使用需遵守前述事件约定。只需少数字段时，可在自己的 CUDA 内核中直接调用 `surface::closestSurface(frame, xyz, options, hint)`，xyz 为 double[3]，避免写回完整结果数组。

- 默认搜索所有物体，`options.body` 可指定从零开始的物体编号。`maxDistance` 是包含等号的距离上限，默认不截断。无命中或非有限查询点返回 triangle=-1、inputId=UINT32_MAX、distance=正无穷。有限半径下的无命中不提供内外结论。
- `triangle` 为本帧排序面号，`inputId`、`bodyId` 为原始面号和所属物体。缺少映射时排序号就是原始面号。最小距离平方相等时取较小的原始面号。`alternative` 为有效半径内另一个距离差不超过 tieDistance 的排序面号，无并列为 −1。并列可能来自同一个几何特征的多片三角形。改变容差不改变胜出面。
- `feature` 使用 TriangleFeature，`weights` 顺序为 A、B、C，`point` 是当前世界坐标足点。`normal` 为单位特征伪法向，`faceNormal` 为面法向。缺少法向时相应向量为零。`distance` 非负，`sign` 为法向侧 +1、另一侧 −1，面上、切向或未提供方向时为 0。仅封闭、一致朝外实体可将侧向解释为内外。开放片与并列点的物理处理由应用决定。
- 静态几何可传 `surface::TriangleView3D{data.view(),data.sortedTriangleIds().data()}`。外部自建视图须保证 BVH 有效、面排列是完整置换、bodyIds 按原始面号索引。已知方向的动态外部层次树也可直接使用。

查询将每个坐标夹在两个向外舍入的单精度端点之间，按盒间距离下界剪枝，候选比较使用双精度。极近时，足点舍入后可能与探针坐标相同。此时重新比较候选，通过原始坐标的有向体积及投影边判据区分贴面和微小间隙，并使用线性距离避免平方下溢。触发复核的阈值不改变物理查询半径。即使 `maxDistance=0`，薄壁另一侧的正距离也不能当作零。

[高精度穷举回归](../tests/Proximity3DTest.cu)检查移动、错误提示、距离截断、多物体、极细三角形、斜面两侧的单个浮点间隔和坐标尺度。[采样基准](../tests/ProximityBench3D.cu)使用 `proximity_bench wing.vtu 5 30`，每个初始背景叶放置 8 个固定采样点，再让物面运动和弯曲，每帧对照旧距离查询、完整特征查询和带提示查询。

### 共享边附近的可选投影复核

**判断接触请先确认命中，再检查 `distance`。** 开放片上，探针可以与三角形共面但处于它的边界之外。此时最近点在边或顶点上，可能出现 `sign == 0` 且 `distance > 0`。缺少方向信息时侧别同样为零。需要严格接触查询时可将 `maxDistance` 设为 0。

在近共面的两个三角形之间，面内足点与共享边足点到探针的距离平方可能舍入成同一个值。仅按面号决胜可能把一段光滑变化的足点固定在边上，影响重心插值的横向差分。

- 对 `closestSurface`、`querySurface` 和 `SharedSites3D::query` 设置 `QueryOptions3D::refineSharedEdges=true`，并传 `motion.surfaceView(true)`。默认关闭。旧接口 `nearestSurfacePoint` 的行为不变。
- 复核针对前两名候选。它们必须属于同一物体，具备双向邻接和当前姿态的单位几何法向，公共边两端坐标必须按相反方向对应。两个单位法向之差的欧氏范数上限为 1e-10。锐边、非流形边、独立薄片及缺少必要数据时均沿用普通查询。
- 用有向投影面积检查候选面三个重心权重是否严格为正，并核对它相对共享边的改进是否超出舍入误差界。只有几何证据充分时才选用面内投影。真实等距仍按较小的原始面编号择优。复核成功后，按实际几何间隙与 `tieDistance` 判断该边是否仍是并列候选，并复查其他可能竞争的面。
- 此选项不平滑真实折角，也不保证在多重接触或特征切换处可微。使用静态表面时可先通过 `NormalCache3D::orient` 建立对应的邻接和法向。升级后应同步重编使用该选项结构体的调用方。

## 重合位置只查一次

当相邻单元在同一世界坐标各自保存独立数据时，可以让它们共享几何查询。用 `SharedSites3D` 保留原始槽位到独立坐标的索引。原有的单元编号、场值、积分权重和每个槽位的加密请求都无需合并。

```cpp
#include <ArborMesh3D.hpp>

void buildSites(surface::SharedSites3D& sites, std::span<const mesh::Vec3d> coordinates) {
    sites.reset(coordinates);
}

void sampleSites(surface::SharedSites3D& sites, surface::TriangleView3D wall,
                 cudaStream_t stream) {
    const auto hits = sites.query(wall, {}, stream);
    const auto index = sites.indices();
    // In a device kernel with pointers to both arrays, read hits[index[i]].
}
```

- `reset` 读取设备坐标，在 GPU 上按首次出现的顺序编号。只在三个分量都完全相等时共享，正负零按数值相等处理，保留首次出现的表示。相距一个浮点间隔的点保持独立。非有限输入各自保留槽位，查询时返回无命中。哈希冲突需要逐分量比较。
- 建索引时只回读一个计数。返回后可释放输入。`points()` 为独立设备坐标，`indices()` 长度等于输入数。坐标或排列发生变化时重建，物面独自运动则复用。传入空数组释放资源。
- 每次 `query` 都在当前姿态复核上次的面号。结果在下一次查询或重建前有效，同一姿态的多个使用者可直接共用返回的设备数组。同一对象的多次查询须按流排序。不同物体过滤条件、不同查询半径应分别查询。需要逐点的独立物理状态时，只用索引读几何结果。
- 输入本来没有重复时，直接调用 `querySurface`。用 `proximity_bench wing.vtu 6 30 --shared` 可在每个初始叶的 3×3×3 个位置比较独立槽位、共享查询和可选的完整展开。两条查询路径都使用上次面号提示。

## 按世界距离加密

`DistanceBand3D` 指定离三角物面的内、外两侧距离，作用于**与距离带相交的闭单元盒**。带宽使用输入几何的长度单位，不随根步长或层级的改变而重新换算。可以叠加多条、与几何尺寸场和采样点要求合并。

```cpp
#include <ArborMesh3D.hpp>
#include <array>

void setBands(octree::Refinement3D& requests) {
    const std::array bands{
        octree::DistanceBand3D{0.01, 0.04, 6},           // all bodies
        octree::DistanceBand3D{0.02, 0.02, 0, 0.005, 1} // second body
    };
    requests.setBands(bands);
}
```

- 字段顺序为 inside、outside、level、maxEdge、body。body 从零开始，默认全部物体。列表从主机复制一次，传空列表清除。只要单元与物面接触就满足距离为零的条件。外侧带若不需要额外内侧宽度，设 inside=0。
- 对称带适用于开放片、零厚度中面和闭合物面。非对称带要求输入顶点连接闭合、绕序一致且法向朝外。运动对象自动按需计算法向。直接使用 `requests.apply`、`assess` 或 `layout.update` 时，请传递完整的 `surface::TriangleView3D`。单独传 `LbvhView` 时只有单物体对称带可用。
- 设备端先用中心距离和单元半对角线筛选，再检查层次树上的盒间距离下界。对无法排除的候选计算相交和顶点、边对的欧氏距离。仅新拆分的子单元需要继续检查。距离带不会把未相交的单元标记为 CUT。
- `bandShortfalls()` 返回 GPU 上各条带未满足的叶数。`stats().unmetBandLeaves` 对重叠带上的同一叶只计一次。超过层级、预算不足或仅诊断时要检查这些值。某个叶宽要求已经达到，不表示任意物理采样模板都有效。
- [独立测试](../tests/DistanceBand3DTest.cu)比较立方体解析距离和斜面约束极小值，并检查运动、粗化、按物体筛选和预算回退。

## 随物面变形的材料点

一次最近查询可以把参考采样位置投影到三角面。用这组结果绑定材料点，后续帧沿用面号与重心权重，无需重做最近查询。固定空间的探针仍需重新查询。

```cpp
#include <ArborMesh3D.hpp>

void bind(surface::SurfaceMap3D& map, octree::IbmMotion3D& motion,
          std::span<const surface::SurfaceSample3D> hits) {
    map.bind(motion.surfaceView(), hits);
}

void follow(surface::SurfaceMap3D& map, octree::IbmMotion3D& motion,
            std::span<mesh::Vec3d> xyz, std::span<const mesh::Vec3d> nodeMotion,
            std::span<mesh::Vec3d> siteMotion, std::span<const mesh::Vec3d> siteForce,
            std::span<mesh::Vec3d> nodeForce, cudaStream_t stream) {
    map.positions(motion.surfaceView(), xyz, stream);
    map.gather(nodeMotion, siteMotion, stream);
    map.transpose(siteForce, nodeForce, stream);
}
```

- 绑定时使用同一帧生成的有效命中。绑定检查面号、物体号、顶点号和权重，对缺失点报告首个无效下标。失败后应重新绑定。权重和转置索引复制到设备，原查询结果可释放。`stencils()` 借出按点排列的三个原始顶点号及权重。
- 保持同一物面所有者、顶点连接和面排列。每次运动后重新获取帧视图。重建物面、重排或需要改变附着关系时重新绑定。各物体顶点按输入顺序拼接，点位置是当初的**投影足点**随形变更新后的世界坐标。
- `gather` 实施固定权重插值 G，`transpose` 实施 Gᵀ。支持双精度标量与 Vec3d 设备数组。输入和输出不重叠，输出覆盖写入，无贡献顶点置零。绑定后这些操作与 `positions` 均按指定流排队，无每帧主机读回或分配。
- 绑定时按顶点稳定排列贡献项，额外保存至少有 64 项的顶点编号。短列表顺序累加，长列表由一个线程块按固定顺序归约，无浮点原子加。同一构建和设备上重复调用可复现。并行求和与逐项求和可能有末位舍入差异。
- 应用自行计算物理量。若要分配载荷，应先将压力、应力和积分权重换算成各点的合力。总力与关于相同原点的力矩按材料点位置计算，固定权重下满足虚功对偶关系。转置不包含重新选面、移动足点或权重变化的导数。

[材料点回归](../tests/SurfaceMap3DTest.cu)覆盖独立运动、变形、跨流排序、重新绑定、标量和矢量映射及无效输入。开启 `BUILD_TESTING` 后，使用 `surface_map_bench wing.vtu` 可测量机翼的固定材料点映射。每面生成 1、4、32 或 240 组权重，最后一组将 16,384 个点放在同一面。各列为九批 GPU 计时的中位数，单位为微秒。另列出与串行双精度累加的最大绝对差、虚功误差。绑定单独计时，应用操作不包含最近查询、网格更新或文件读写。

## 建网前检查物面

包含 [SurfaceQuality.hpp](../include/SurfaceQuality.hpp)，调用 `mesh::inspectSurface(input.geometry)`，其中 input 为 `mesh::MeshIR`。检查只读主机上的三角形与坐标，复用读入时的拓扑。VTU 中不同编号的重合点仍分离，STL 采用读取器返回的顶点。输入编号越界或非有限坐标会抛出异常。按文件实际读入的三角形绕序计算，与用户另给的法向数组无关。

- `valid()` 允许有开边的流形薄片。`closed()` 还要求没有开边。重复面按同一组三个顶点判断，方向不影响重复计数。退化三角形报告后不参与边和连通分量统计。
- `components` 按共享边连接。检查会分别核对边的关联面数、共边两侧绕向，以及同一顶点的关联面能否绕该点连续走到。只共用一个顶点的两个闭壳会报告非流形顶点。顶点邻域判断可对照 [CGAL 的非流形顶点定义](https://doc.cgal.org/latest/PMP_Mesh_repair/group__PMP__combinatorial__repair__grp.html)。
- `min_shape` 为最小的三角形形状指标，计算为 4√3 乘面积除以三边长平方和。正三角形为 1，退化为 0。细长但非退化的面由调用方按需判定。
- 对通过闭合检查的输入，分别平移各壳体的参考原点后计算有符号体积。正负号分别计数，内腔可能需要负向壳体。即使总和为正也应核对各个壳体的方向。检查不判断三角形自交、壳体相互穿透、嵌套关系或求解所需的外法向。

### 四边形对角线冲突

用 `mesh::QuadSplitReport report;` 和 `mesh::readVtu(path, mesh::QuadSplit::First, &report)` 检查原始连接。将模式改成 `mesh::QuadSplit::ResolveConflicts` 可按需调整显式 VTK_QUAD 的三角化。普通 `readVtu(path)` 不做额外排序。只在同一 Piece 的顶点编号内判断边，不用来源号合并面。

冲突包括多个四边形占用相同对角线，或对角线与输入边、固定多边形扇形拆分边重合。输入周边和已占用的拆分边受到保护。备选两三角形的单位法向点积必须为正。若可保留一条原拆分，就优先保留改换对角线时影响体积最大的那条，其余四边形循环移动一个角，保持绕序、原始编号、区域和点法向对应关系。体积取四个角点的[有符号四面体体积](https://doc.cgal.org/latest/Kernel_23/group__volume__grp.html)绝对值。此选择只在当前冲突组内比较，不搜索跨组的全局重排。找不到安全备选会报错。

变形 VTU 沿用参考帧的连接，即使每帧的翘曲程度不同也不重选。预检通过仅说明索引拓扑满足检查，不能据此推断两种拆分的壁距、面积和供体完全相同。可用 [五顶点回归样例](../examples/quad_seam.vtu) 对照两种模式。该样例的两个四边形故意共享来源号，默认扇形拆分会产生重复三角形。

## CUT 单元与物面三角形

调用 [CutFaces3D](../include/CutFaces3D.hpp) 获取完整背景上的多对多接触表。只在显式构建时分配。传入同一时刻的 IBM 树及物面，树上的 `LeafSurface` 必须准确。静态物面可以传 `surface::TriangleView3D wall{data.view(), data.sortedTriangleIds().data()}`。运动可直接使用 `motion.surfaceView()`。无需网格分区或伪法向。

```cpp
#include <CutFaces3D.hpp>

__global__ void areas(mesh3d::CutFaceView3D rows, octree::OcTreeDeviceView tree,
                      surface::TriangleView3D wall, double* area) {
    const auto i = std::uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < rows.count) area[i] = rows.faces[i].measure(tree, wall).area;
}
```

主机上保留 `mesh3d::CutFaces3D table`，调用 `auto rows = table.build(tree, wall, stream)`。结果在指定流上填充。无接触时 `rows.count` 为 0，跳过空核函数。设备上的 `[offsets[i], offsets[i+1])` 给出叶 i 的所有接触。偏移为 64 位，每个接触占 16 字节。条目中的 `triangle` 是当前 BVH 编号，`inputId` 是物体拼接后的原始三角编号，`bodyId` 是物体编号。用 `inputId` 查输入标签；不要假定行内按输入号排序。跨流使用需同步，物面或布局变化后重新构建。调用方必须在下一次构建或销毁前完成消费。

接触包含闭盒的点和边。测量时将三角形限制到单元盒内，累加面积及一阶矩。恰好位于内部网格面的三角形只在该面的高坐标侧贡献面积，计算域最大端保留。零面积记录的形心无定义。面积使用世界长度单位的平方，未合并重复输入面，域外部分不计入。分片采用双精度，接近退化时只应按绝对误差解释。该接口不计算流体体积分数，也不指定求积或通量。

参见 [GPU 直接对照](../tests/CutFaces3DTest.cu)和[命令行独立回读](../tests/sampling3d.py)。裁剪方法参考 [Sutherland 与 Hodgman 的逐平面裁剪](https://doi.org/10.1145/360767.360802)，遍历结构参考 [NVIDIA 的 GPU 树遍历示例](https://developer.nvidia.com/blog/thinking-parallel-part-ii-tree-traversal-gpu/)。

## 向 ParaView 输出物面和采样数据

三维 IBM 命令会将输入物面的 `region_ids` 和 `source_face_ids` 分别写入物面 VTP 的单元数据和探针 VTP 的点数据。例如同一机翼的上表面、喷口和下表面可以取区域 10、20、30。对原始四边形只填一个区域号；两个子三角共享标签，`input_face_id` 仍分别编号。STL 和省略标签的 VTU 使用区域 0、文件内从 0 开始的原始面序号。自定义来源号允许重复，可用 `body_id` 区分不同物体。形变沿用参考物面的标签，探针跟踪当前命中面。等距时检查 `ambiguous`，未命中时两列填 0，务必先判断 `valid`。这些标签只描述几何归属，不自动指定物理条件或改变 DMH 边界编号。

库调用方可将主机上的 `mesh::Attributes` 作为 `writeSurfaceVtp` 或 `writeSamplesVtp` 的第五个参数。按输入物体和拆三角顺序拼接两列，空列不写。原有四参数接口保留。设备端按需一次上传这两列，用 `SurfaceSample3D::inputId` 查询；请勿使用层次树排序后的 `triangle` 直接取标签。

```cpp
#include <ArborMesh3D.hpp>

void save(surface::TriangleView3D frame,
          std::span<const mesh::Vec3d> referenceOnHost,
          std::span<const mesh::Vec3d> nodalVector,
          std::span<const mesh::Vec3d> sites,
          std::span<const surface::SurfaceSample3D> hits,
          const octree::Refinement3D& requests) {
    surface::writeSurfaceVtp("wall.vtp", frame, referenceOnHost, nodalVector);
    surface::writeSamplesVtp("samples.vtp", sites, hits, requests.pointResults());
}
```

两个函数都显式同步下载所需数据，按 VTK XML PolyData 的追加二进制格式写出，使用双精度坐标及 UInt64 块长度。调用前先完成非默认流上的写入。除主机上的参考坐标外，传入数组均位于设备。只在保存帧调用。读回数据不参与网格更新。

- `writeSurfaceVtp` 前两个参数必需。原始连接中的未引用顶点不输出，`input_vertex_id` 保留拼接前后可追溯的全局编号。面数据有 `input_face_id`、`body_id`、按当前绕序计算的 `face_normal` 和 `area`。面号对应读取后拆三角的顺序。可选参考坐标生成 `displacement`，含刚体位移和形变。可选 `nodal_vector` 可传顶点速度或已分配的载荷，物理单位由调用方定义。
- `writeSamplesVtp` 的前三个参数必需。位置为查询点，`closest_point` 为足点。输出原始样本序号、面号、物体号、特征、权重、法向、距离、侧别和并列标记。先检查 `valid`，缺失命中的距离为正无穷。传入同布局、同顺序的点反馈后，附带 `leaf`、`level`、`max_edge`、`requested_level` 和 `target_status`。域外采样点依然可以命中物面。

## 帧切换与失败恢复

网格几何比较包括各轴精确上界，即使根间距舍入后相同也会识别边界变化。跨网格使用旧叶约束前应确认坐标系和整棵树的 Morton 格点定义相同。以 `Refinement3D` 发起运动更新后，只有该调用成功返回时才能读取本帧反馈。输入校验、几何更新或分区失败都会使这次请求的结果失效。修正输入后重新提交即可。

### 按需读取裁剪多边形

在已取得的 `CutFace3D` 行上调用 `row.polygon(tree, wall, out)`，其中 `out` 是调用方提供的 `mesh3d::CutPolygon3D`。树和三角形视图必须与建表时一致。主机调用须使用主机可访问的数组，设备调用使用对应的显存视图。普通面积查询不分配多边形表。

- `inputId` 和 `bodyId` 沿用接触行身份。顶点保留当前三角形绕向。`vertices[i].xyz[3]` 是世界坐标，`barycentric[3]` 对应 `wall.bvh.triangles[row.triangle].v[0..2]` 及相同顺序的参考三角形。将三个权重用于对应的原始顶点，可回溯材料位置。
- 只访问前 count 项。负值为裁剪缓冲区溢出，必须显式处理。少于三个点或退化片没有正面积。`ownsArea` 只表示共面归属，不能单独判断片面积大于零。
- `planeMask[i]` 的六位顺序为 −X、+X、−Y、+Y、−Z、+Z。`edgePlanes(i)` 返回顶点 i 到下一点所在的共同盒面，末点接首点。两点的线接触仅列第 0 条边。多位表示与棱重合，也可出现整片共面。相交边只对应这一片三角形，未拼接成流体多边形，未消除相邻三角形重复线段。

测试将权重还原为三维坐标，核对几何边界、绕向、分片面积和标签，并检查一个跨盒面且位于两个单元分界上的解析梯形。算法沿用[逐平面裁剪](https://doi.org/10.1145/360767.360802)，与坐标一起插值重心权重。
