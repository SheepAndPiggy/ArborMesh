# 纯二维 IBM 网格实现

ArborMesh 以闭合折线为输入，通过 Morton 四叉树生成四边形背景网格。

## 数据与算法

- `Geometry2D.hpp`、`SurfaceData2D.hpp` 使用双精度二维点和线段，多个闭合环表达物体与孔洞。几何输入为每行 `x y`、空行分环的文本。二维 BVH 在 GPU 上按二维 Morton 编码排序、构建和查询。
- `QuadTreeData.hpp` 使用独立的 62 位 Morton 编码和每轴 31 位整数格点。基础层级为 1，基础尺寸按现有工程的 floor 规则计算。GPU 完成线段相交加密、尺寸约束、面邻居 2:1 平衡、CUT 邻居约束、矩形/圆形局部加密、种子点连通分区。
- `SizeField2D` 在 GPU 上计算折线曲率、尖角约束和双向收缩圆的接触弦长，用线段上的线性尺寸与梯度下包络形成二维尺寸场。
- `Mesh2D` 输出去重顶点与 VTK_QUAD 单元，保留 level、zone、外边界标志和可选有符号壁面距离。VTU 文件容器中 z 恒为 0，Tecplot 保存 x/y，几何算法只用 x/y。
- 三维计算源码移到 `src/3D`，输入输出及通用 CUDA 容器继续共享。既有三维头文件名称和调用接口保持兼容。二维头文件用 `2D` 后缀或 `QuadTree` 区分。

## 轮廓接触表

静态、固定背景及自适应运动的二维 IBM 均支持 `--cut-faces`。CSV 的 `cell` 为同帧 VTU 单元号，`input_edge_id` 为拼接各环后的原始边号，`ring_id` 为输入环号，均从 0 起。不同边可使用同一 `region_ids`。区间 `t0,t1` 沿原边起点到终点，从 0 增至 1。两侧重合记录均保留，只有高坐标侧计入长度，域最大端也计入。点接触和未分配长度的重合记录保留 0 长度及空形心列。

包含 [CutFaces2D.hpp](../include/CutFaces2D.hpp)，持有 `mesh2d::CutFaces2D table`，调用 `auto v = table.build(tree, surface.view(), pose)`。静态可省略位姿。运动时用本帧 `updateDevice` 返回的 `leaves`、初始轮廓及本帧的绝对姿态。设备上读取从 `v.offsets[i]` 到 `v.offsets[i+1]` 之前的 `v.faces`。读取结束前不得更新网格或重建表，换流需同步。程序按需构建，固定运动可复用初始几何的层次树。

最近点查询的 `GeometrySample::segment` 仍按 BVH 排序，`inputSegment` 对应 `hostSegments()` 的原始顺序。通过这个下标或接触记录的 `inputId` 可读取使用方的逐边标签。二维 OverSet 的 Top 插值仍由独立的连接表提供。

## 平移周期边

二维树的第三个构造参数是 `quadtree::PeriodicAxes`，默认 `None`，可用 `X`、`Y`、`X|Y` 或 `All`。运动使用 `mesh2d::MotionGrid::periodic`。更新后请用同一版本的头文件和库重新编译调用方。

在 GPU 上对完整背景调用 `quadtree::adjacent(tree.deviceView(), leaf, dir)`，其中 `deviceView()` 由主机取得后传给核函数。方向 0–3 依次是 −x、+x、−y、+y。物理边界返回 count=0，跨周期边返回非零 shift，即使邻居恰好是自身。将对侧坐标沿法向坐标轴加上 shift 即落在当前侧。平衡后 count 为 1 或 2，两个邻居按切向从小到大排列。coarsePart 表示当前边覆盖对面粗边的低半段 0、高半段 1 或完整边 2。固定或自适应运动可直接使用已缓存的 `DeviceMesh2D::neighbor` 与 `shift`。流场转移的线性重构使用平移后的邻居中心，改变周期方向需要重新初始化。

导出时 `boundary_mask` 仍标记几何端点。CSV 的 low_cell、high_cell 是同一帧 VTU 的低端和高端单元号，已考虑 OverSet 压缩编号。局部边号 low_edge、high_edge 按四边形节点 k 到 (k+1) mod 4 编号。X 两端为 3、1，Y 两端为 0、2。begin 和 end 始终按切向坐标递增排列，与局部边的绕向无关。low_part、high_part 用 0、1、2 表示低半、高半、整边。将低端沿 axis 加上 period 即得到高端。每个公共区间只写一行。

种子点使用原始半开域。周期只连接背景边，物面查询、距离和尺寸场不生成额外的周期镜像。Top 相交单元必须与外边界有间隔。跨缝移动的几何需要使用方另行处理。验证见 [GPU 邻接和重建对照](../tests/Periodic2DTest.cu)、[VTU 实际边段回读](../tests/periodic2d.py)和[跨缝线性重构](../tests/FlowField2DTest.cu)。

## 执行与验证

1. 完成旧会话的三维接触弦长修复，补充偏离法向接触和大半径短弦长回归。
2. 添加二维测试，验证 Morton 往返、二维线段查询、网格面积守恒、无重复叶子、CUT 判断、2:1 与 CUT 邻居约束、种子点分区、孔洞、局部加密、尺寸约束和壁面距离。
3. 实现独立二维数据与 GPU 算法，接入 `arbormesh2d` 命令行，覆盖固定层级与可选特征尺寸两种模式。
4. 完成源码目录移动，重新构建全部目标并执行二维和三维 CTest。检查导出文件的拓扑、字段、二维坐标和独立解析结果，运行 CUDA 内存检查。

## 数值范围

输入环需简单、闭合、互不相交，允许多物体和嵌套孔洞。CUT 单元保留完整四边形，局部加密之间允许悬挂点。曲率与收缩圆按输入折线离散化，每条线段从中点向两侧取样。接触距离使用发射点与第二切点之间的弦长。
