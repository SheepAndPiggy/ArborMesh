# MeshRefineCUDA

C++20 / CUDA 自适应 IBM 网格生成。支持三维线性八叉树与纯二维线性四叉树，
包括几何相交加密、平衡、种子点分区、特征尺寸场和壁面距离。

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
./build/quadtree_to_vtu --help
```

Release 构建可使用独立目录：

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
./build-release/quadtree_to_vtu --help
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
apps/               三维和二维命令行入口
include/            公共头文件，二维使用 2D 后缀及 QuadTreeData 名称
src/2D/             二维线段几何、LBVH、四叉树、尺寸场和导出
src/3D/             三维表面、八叉树、尺寸场、壁面距离和等值面
src/io/             现有三维网格读写与 Foundation 导出
src/tools/          共用 CUDA 工具
tests/              CTest 测试
```

## 三维静态 Full OverSet

每个物体需要三个输入文件，依次为真实壁面、现有近壁体网格和显式提供的近壁外壳 Top。
普通单物面命令走 IBM。OverSet 只允许完整近壁块，拒绝 IBM 混合、Half NW 和缺少 Top 的输入。
物面和 Top 可用 STL 或 VTU，体网格使用 VTK 顺序的 HEX8、HEX27、TET4 或 TET10。
VTU 支持 ASCII 和未压缩的 appended raw。所有文件和计算域使用同一坐标系与单位。

```bash
./build-release/octree_to_vtu \
  --surface wall.vtu --near-wall volume.vtu --near-wall-top top.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 7 --seed -2.8 1.8 1.8 \
  --co-resident-extra-level 2 --wall-distance --parts --dat --out sphere
```

多个物体共享同一棵 Morton 树。用重复的 `--overset-block` 替换上面的三个输入选项。
种子点放在待保留的背景流体中，应远离壁面和 Top，可重复指定以保留多个流体连通域。

```bash
./build-release/octree_export_dmh \
  --overset-block body1.stl nw1.vtu top1.vtu \
  --overset-block body2.stl nw2.vtu top2.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 7 --seed -2.8 1.8 1.8 \
  --out pair_dmh
```

构建环境有 Boost.PropertyTree 头文件时，也可用 `--overset-config blocks.json` 替换输入选项。
相对路径以配置所在目录为基准，编号按输入顺序从 1 开始。

```json
{
  "blocks": [
    {"type": "full_overset", "geometry": "body1.stl", "near_wall": "nw1.vtu", "top": "top1.vtu"},
    {"type": "full_overset", "geometry": "body2.stl", "near_wall": "nw2.vtu", "top": "top2.vtu"}
  ]
}
```

也可从 Foundation JSON 的 `final_mesh_info.block_mesh_list` 或顶层 `block_mesh_list` 读取块。
要求每块 `block_mesh_type=2`，`surface_mesh_list`、`volume_mesh_list`、`top_face_mesh_list`
各提供一条带 `file_path` 的记录。计算域、种子点、层级和输出仍由命令行指定。

- OverSet 的 `--root` 指定内部根单元宽度。余量小于半个步长时两端平分吸收，余量达到半个步长时在低端增加一个单元。域长不足 1.5 个步长时使用单个根单元。C++ 入口用 `tree.buildOversetGrid(domain, rootSize)` 初始化，按面执行 2:1 平衡和界面邻域约束。
- GPU 通过近壁体单元的包围盒查询控制背景尺寸。背景单元最短边大于相交包围盒最短边的一半时，细分至满足要求或达到 `--level`。
- `--feature-size`、`--medial-points` 和壁距使用真实物面。Top 参与界面平衡和 `--cut-layers`。局部加密区的 `surface` 模式同时检查物面和 Top，`volume` 模式检查整个区域。
- 同块物面和 Top 落在同一叶节点时，`--co-resident-extra-level` 允许额外细分，默认 0。单元跨物面分区时 `--seam-extra-level` 默认 4。层级耗尽仍有物面与 Top 共存时报告错误，避免导出有缺口的网格。
- 第一次面连通搜索以物面为屏障，第二次同时阻挡物面和 Top。逐块从物面邻域识别被近壁网格覆盖的区域。其他块的单一 Top 可穿过，多 Top 相交单元先保留一次，显示最小块号。
- 对残余流体和待保留的 Top 单元再检查近壁体覆盖。角点预筛只用于快速排除。只有整个背景盒均落在有效 HEX8 或 TET4 的并集内才额外挖洞。局部细分耗尽预算、扭曲导致无法确定或仅有高阶单元时保留。日志 `near-wall coverage` 给出最后一轮额外移除的单元数。
- 输出阶段仅提取有效背景叶节点，再追加原始近壁体网格。粗面同时连接活动区和挖洞区时会细分并重新判定。若相邻层级的挖洞边界错位，修复可能沿平坦的 Top 扩展到指定加密区之外。

在 ParaView 中打开 `sphere.vtu`，按 `overset_state` 着色，1 为外部背景，2 为 Top 相交背景，3 为近壁体网格。
`block_id` 的 0 代表公共背景，`level` 的 0 代表近壁体单元。
`--parts` 额外输出 `_background.vtu` 和 `_near_wall.vtu`。Tecplot `--dat` 按块和单元类型分区，使用高阶单元的角点，VTU 保留全部节点。

启用 Foundation SDK 后，`--foundation-vtu` 输出 ASCII `FluidZone.vtu`、六个外边界、物面和 Top。
`--dmh` 另外组装 `mesh.dmh`，输出目录须新建或为空。流体 zone 为 1，计算域边界编号为 1–6，物面编号为 7 起。
DMH 要求近壁外露面角点与对应的物面或 Top 匹配。重叠面通过 37 个六面体面采样点或 21 个四面体面采样点搜索供体，允许一面对多单元，无供体时报错。
导出前按供体单元累计接收面数量，超过 Foundation 的 128 上限会终止发布。加 `--repair-overlap` 可在 DMH 输出副本中将超限的纯 HEX8 近壁块整体做 2×2×2 细分，每轮重建拓扑并复查。每轮受影响块的体单元数量增至 8 倍，物面和 Top 归属由父面继承。修复后 `FluidZone.vtu` 与 `mesh.dmh` 使用相同的体网格。峰值不再下降、背景单元超限或超限块含其他单元类型时报告错误，保留原始输入文件。
日志分别列出空间索引、加密、平衡、邻接、分区、覆盖、面修复与压缩、DMH 拓扑、供体搜索及写出耗时。缩进的子项计入对应阶段总时间，`Full OverSet total` 从 CUDA 上下文初始化完成后开始计时。
原生 `octree_export_dat` 的 SDK 9356 路径支持 HEX8/HEX27 的 1、3、4、7 阶和 TET4 的 1 阶，TET10 暂不可用。
混合单元的切片与等值面可在 ParaView 中处理。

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
| `--gap-layers` | 4 | 跨越局部厚度的目标层数，窄隙尺寸为 `h_f = contactDistance/n_g` |
| `--gradation` | 1.1 | 空间尺寸梯度上界为 `alpha - 1`，要求 `alpha > 1` |

尺寸使用世界坐标。取实际根单元的最长边为 `h_b`，最小允许尺寸为 `h_min = h_b / 2^(max_level-1)`。特征边识别使用绕序一致的三角面，按坐标精确合并 STL 重复顶点。开放边终止曲率平均，非流形边按尖锐边处理。曲率张量只在尖锐边分隔的连续面扇上做等权平均。

每个三角形从重心沿正、负几何法向各采一个球。GPU 在已构建的 LBVH 上逐步缩小可行半径，分别求球与候选三角形面内、边内和顶点的首次相切半径。搜索以无穷大半径起始，避免截断大半径、短接触弦长的有效约束。`SizeField::medialBalls()` 保存球心、半径、接触三角形编号及发球点到第二切点的弦长 `contactDistance`，顺序跟随 LBVH。`contact == -1` 表示该方向未取得可用球。接触检测覆盖整个目标三角形，每面只有一个发球点，过粗的物面可能漏采局部薄隙。一个球的约束施加到两个接触面，较大的面可能因此多细分。

表面尺寸取线性插值的顶点曲率尺寸与所在面窄隙尺寸的较小值，并限制在 `[h_min, h_b]`。借用 Bawin 等（2021）式 (18)、(22) 的梯度约束，本实现求连续下包络 `h(x) = min(h_b, min_y [h_surface(y) + (alpha-1) |x-y|])`，其中 `y` 遍历三角面。LBVH 节点存储子树最小尺寸，结合距离下界剪枝。局部厚度采用发球点到第二切点的直线距离。

二维和三维中轴样本附带 `classification` 与 `contactAngleDegrees`，类别为
`smooth_local`、`sharp_feature`、`gap`、`uncertain`。接触角是球心到两切点向量的夹角，
使用 `2 asin(chord / (2 radius))` 计算。只有确认属于同一局部光滑边界的近邻小角接触
会退出窄隙尺寸约束。原始最小相切圆/球保留，锐角/锐边、非局部接触及不确定样本继续贡献尺寸。

当前采用保守的局部判据，接触角小于 10°，拓扑路径最多四跳，路径长度不超过弦长的四倍，
跨越转角不超过 5°且具有连续转向证据。二维要求邻近转角同号且幅度比在 `[0.5, 2]`；
三维检查局部流形面邻接和法向连续变化。孤立浅折角、异常拓扑和证据不足时保留为待判。
真实特征使用 `--sharp-angle` 保护，缺少 CAD 特征标签的离散输入仍具有几何意图歧义。

二维 `--medial-axis-csv path` 保留全部有效原始样本，追加 `classification`、
`contact_angle_degrees` 和 `contributes_to_gap` 列。`--size-field-csv path` 导出实际单元中心
的目标尺寸，需同时启用 `--feature-size`。两项导出用于核对接触类别与尺寸场的对应关系。

二维 `quadtree_to_vtu`、三维 `octree_to_vtu` / `octree_export_dmh` 可追加
`--medial-points medial.vtp --feature-size`，输出经过分类筛选的中轴采样点。VTP 为
PolyData 顶点，可直接在 ParaView 中显示并按点字段着色。导出保留 `sharp_feature`、
`gap` 和 `uncertain`，类别为 `smooth_local` 的伪分支样本不进入该点文件。每点字段包括
`radius`、`chord`、`contact_angle_degrees`、`classification` 和两个尺寸字段。

- `feature_size` 为接触弦长除以 `gap-layers`，再限制在 `[h_min, h_b]`，表示该中轴接触
  对表面施加的窄隙尺寸。
- `target_size` 为中轴点位置查询得到的最终尺寸场值，包含曲率、有效窄隙及梯度约束。
- `classification` 的数值 0、2、3 分别表示待判、锐角/锐边、窄隙。

二维点的 z 坐标为 0，同一个圆/球可能从多个发射点获得相同或接近的中轴点。输出保留
采样关系，尚未重建中轴连线或面。该参数独立于网格文件路径，Foundation 导出模式下需
将 VTP 放在 Foundation 输出目录之外的现有目录中。

```bash
./build-release/quadtree_to_vtu --geometry outline.xy \
  --domain 0 0 1 1 --root 0.5 0.5 --level 5 --seed 0.05 0.05 \
  --feature-size --medial-points medial2d.vtp --out mesh2d

./build-release/octree_to_vtu --stl surface.stl \
  --domain -4 -4 -2 4 4 2 --root 1 1 0.5 --level 6 --seed -3.8 -3.8 -1.8 \
  --feature-size --medial-points medial3d.vtp --out mesh3d
```

CUT 单元查询裁剪到单元内部的三角面尺寸最小值及八角点的场值，非 CUT 单元查询中心。以最长边满足目标尺寸为停止条件，GPU 波前同时传播普通面邻接 2:1 和 CUT 面／边邻接约束。指定的局部加密区可与该模式叠加，其层级须在全局上限内。STL/VTU 读入仍在主机，新几何计算与查询复用设备上的三角面和 LBVH。

三维入口 `octree_to_vtu` 和 `octree_export_dmh` 支持 `--cut-layers N`。以 CUT 为第 0 层，
向两侧按面邻接扩展 N 层，每个单元至少达到影响到它的 CUT 中最高的层级，已有更细单元
保留其层级。GPU 在细分后重新识别 CUT，并重复层级传播及平衡直到收敛。该步骤在局部加密
之后、分区之前执行，特征尺寸模式继续检查新单元的尺寸要求。默认 N=0，使用原有平衡规则。
例如在三维网格命令上追加 `--cut-layers 2`。

## 纯二维网格

二维输入是闭合折线文本，每行两个坐标 `x y`，空行分隔不同闭合环，`#` 引入注释。
末尾可以重复首点，也可以由程序自动闭合。支持多个物体和嵌套孔洞，环的方向任意。
重叠边、自交、环间相交、零长度边和非有限坐标会被拒绝。

例如将以下内容保存为 `outline.xy`。

```text
0.31 0.32
0.69 0.32
0.69 0.68
0.31 0.68
```

```bash
./build-release/quadtree_to_vtu --geometry outline.xy \
  --domain 0 0 1 1 --root 0.5 0.5 --level 5 --seed 0.05 0.05 \
  --out mesh2d --wall-distance --tecplot
```

输出 `mesh2d.vtu` 和 `mesh2d.dat`。VTU 单元类型为 `VTK_QUAD`，Tecplot 类型为
`FEQUADRILATERAL`。两者保存 `level`、`zone` 和 `boundary_mask`，启用壁面距离后另存
顶点上的 `wall_distance`。`boundary_mask` 的位 0、1、2、3 分别表示 xmin、xmax、ymin、ymax。
VTU 的 z 坐标恒为 0，所有几何计算、空间编码和加密使用二维坐标。

基础层级为 1。每轴根单元数为 `max(1, floor(domain_extent / requested_root_size))`，
实际根尺寸均匀覆盖计算域。每轴 Morton 格点采用 31 位，根单元数决定可用最大层级，
超出编码范围或浮点坐标精度的层级会被拒绝。

默认将 CUT 单元细分到 `--level`，执行普通边邻接 2:1 平衡，并让接触 CUT 的非 CUT
边/角邻居达到对应 CUT 的层级。使用 `--feature-size` 时，CUT 查询被单元裁剪的线段尺寸
与四角场值，其他单元查询中心。加密与平衡收敛后，用 CUT 单元作为阻隔，种子点所在
边连通分量标记为 FLUID，其余非 CUT 单元标记为 GEOM。种子点须位于计算域内且避开 CUT。

可选尺寸参数与三维入口同名，包括 `--gradation`、`--circle-points`、`--gap-layers`
及 `--sharp-angle`。二维曲率由连续三个折线顶点的外接圆估算，超过转角阈值的顶点使用
最小尺寸。每条线段中点向两侧发射收缩圆，考虑候选线段内部和端点接触，用两切点
弦长除以 `gap-layers` 约束两个接触线段。同一最小半径存在多个切点时，在相对浮点容差
内选择最宽弦长，避免圆形离散曲线的近邻接触产生过小尺寸。端点尺寸取曲率和窄隙约束
的较小值，再线性插值，通过连续距离下包络限制梯度为 `gradation - 1`。这些计算在 GPU 完成。

局部加密可多次指定，末尾的模式取 `surface` 或 `volume`。局部层级不能超过全局 `--level`。

```bash
./build-release/quadtree_to_vtu --geometry outline.xy \
  --domain 0 0 1 1 --root 0.5 0.5 --level 6 --seed 0.05 0.05 \
  --feature-size --gradation 1.5 \
  --region-box 0.2 0.2 0.8 0.8 5 surface \
  --region-circle 0.1 0.1 0.08 6 volume --out mesh2d_feature
```

网格保留整个计算域和所有三类四边形。CUT 四边形保留完整单元，层级交界处允许悬挂点。
`--cut-layers N` 将距 CUT 最多 N 次面邻接的单元加密到对应 CUT 层级，双侧传播，
重叠时采用较细要求，保留已经更细的单元。该约束在尺寸场和局部加密之后迭代至收敛，
同时维护 2:1 平衡，随后进行种子点分区。默认 N=0，沿用原有邻居平衡规则。
壁面距离采用最近线段距离，环嵌套的奇偶规则决定正负，物体内为负、孔洞和外部为正。
几何文件读取、输入校验、顶点去重和文件写出在 CPU 完成。
收缩圆每线段仅取一个发射点，局部薄隙的采样密度取决于输入折线分辨率。
