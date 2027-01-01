# ArborMesh

ArborMesh 在 NVIDIA GPU 上生成自适应笛卡尔网格。支持浸入边界法（IBM）、重叠网格（OverSet）、壁面距离和等值面提取。默认使用二进制 VTU，DMH 为可选导出模块。

二维刚体运动可选择[固定背景](#二维固定背景动网格)或[局部自适应](#二维自适应动网格)。三维 [IBM](#三维-ibm-固定背景动网格) 和 [OverSet](#三维-overset-动网格) 也支持这两种更新方式。

| 想完成的任务 | 命令 | 主要输出 |
|---|---|---|
| 从闭合轮廓生成二维四边形网格 | [`arbormesh2d`](#二维-ibm) | VTU、Tecplot DAT、中轴 VTP、诊断 CSV |
| 组合二维近壁网格和四叉树背景 | [`arbormesh2d`](#二维-overset) | VTU、双向插值 CSV、Tecplot DAT |
| 从 STL 或 VTU 物面生成三维六面体网格 | [`arbormesh3d`](#三维-ibm) | VTU、分区、切片、Tecplot DAT |
| 在三维 IBM 或 OverSet 背景上更新刚体运动 | [`arbormesh3d --motion`](#三维-ibm-固定背景动网格) | ParaView PVD、逐帧 VTU、可选供体表和 DMH |
| 将近壁体网格与自适应背景网格组合 | [`arbormesh3d --near-wall … --near-wall-top …`](#三维静态-overset) | 组合 VTU、分块 VTU、Tecplot DAT |
| 从 Tecplot 体数据提取等值面 | [`arbormesh_iso`](#提取等值面) | STL 或 VTU 三角面 |
| 生成 Foundation 网格和求解点壁距 | [`arbormesh3d --dmh` 与 `arbormesh_dmh_dat`](#foundation-导出) | DMH、原生 DMH.DAT，需另备 SDK |

## 编译与快速开始

使用 Linux、支持 C++20 的主机编译器、CMake ≥ 3.24、CUDA Toolkit 和兼容的 NVIDIA 驱动。在项目根目录执行以下命令。示例使用 Ninja，已在 GCC 13.3、CMake 3.28、CUDA 13.4、RTX 5070 Ti 上验证。未安装 Ninja 时可去掉 `-G Ninja`。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
mkdir -p results

./build/arbormesh2d --geometry examples/square.xy \
  --domain 0 0 1 1 --root 0.5 0.5 --level 6 --seed 0.05 0.05 \
  --wall-distance --tecplot --out results/square
```

在 ParaView 打开 `results/square.vtu`，点击 **Apply**，将显示方式设为 **Surface With Edges**，按 `level` 查看加密，按 `zone` 查看流体、相交和物体内部单元。该示例生成 592 个四边形，其中 96 个为 CUT。还可用 Tecplot 打开 `results/square.dat`。

后续示例均从仓库根目录运行，使用 [examples](examples/) 中的几何。每个程序都支持 `--help`。

| CMake 参数 | 用法 |
|---|---|
| `-DCMAKE_CUDA_ARCHITECTURES=native` | 默认针对本机 GPU。跨机器编译时显式指定目标架构，如 `-DCMAKE_CUDA_ARCHITECTURES=89`，多个架构可写成 `-DCMAKE_CUDA_ARCHITECTURES="80;89"`。 |
| `-DBUILD_TESTING=ON` | 编译测试程序，默认关闭。 |
| `-DCMAKE_DISABLE_FIND_PACKAGE_ZLIB=ON` | 关闭 zlib 压缩输入。默认在找到系统 zlib 开发包时自动启用。 |
| `-DDMX_MESH_API_DIR=/path/to/sdk` | 启用可选的 Foundation 导出，详见下文。 |

## 通用网格参数

所有几何、计算域、种子点、半径和距离使用同一坐标系及长度单位。三维输入按 **所有最小坐标在前、所有最大坐标在后** 排列。

| 参数 | 二维 | 三维 | 说明 |
|---|---|---|---|
| `--domain` | `xmin ymin xmax ymax` | `xmin ymin zmin xmax ymax zmax` | 计算域范围，每轴最大值须大于最小值。 |
| `--root` | `dx dy` | `dx dy dz` | 正的基准单元边长，各轴可不同。 |
| `--root-count` | `nx ny` | `nx ny nz` | 用每轴正整数指定根网格数量，替代 `--root`，适合固定网格数或周期方向。 |
| `--level L` | 与下一项二选一 | 与下一项二选一 | 基准层为 1，每升一级，各轴边长减半。可用上限随根单元数量变化。 |
| `--finest-edge h` | 正数 | 正数 | 自动选择最浅的层级，使该层各轴的名义最大边长不超过 h。可用于多卡命令。 |
| `--seed` | `x y` | `x y z` | 选在域内目标流体中，避开 CUT 和 Top。静态 IBM 可重复指定，保留所有被选中的连通域。二维与 OverSet 必填。三维静态 IBM 省略时仅生成未分区网格。 |
| `--cut-layers N` | 默认 0 | 默认 0 | 以 CUT 为第 0 层，沿面邻接向两侧扩展 N 层，至少加密到对应 CUT 层级。多重约束取较细要求。 |
| `--out` | 文件前缀 | 文件前缀或目录 | 普通输出自动追加扩展名，父目录须已存在。Foundation 模式使用新目录或空目录。 |

要求确定的根单元数时使用 `--root-count`。例如域长为 1、每轴 2 个根单元时，L6 单元边长为 0.015625。使用 `--root` 时，实际边长可能与请求值不同，建议追加 `--check-background` 核对。

例如实际根单元最长边为 1 时，用 `--finest-edge 0.03125` 可替代 `--level 6`。终端会打印 `selected_level=6`。这个值控制最细层的分辨率，远离物面或尺寸场允许较粗的区域仍会出现更大的单元。输入太小而无法表示时，程序会报错。请按可用显存逐步提高分辨率。

### 检查完整背景网格

二维或三维命令追加 `--check-background`。静态网格检查一次，动网格检查每个时间步，包括 `--export-every` 跳过的帧。检查失败会停止本次运行并报告原因。成功时终端显示 `background OK`、叶数、最小和最大层级、实际最短和最长边、最大长宽比及其首个叶号、粗细交接处的细侧子面数。长宽比使用同一单元的最长边除以最短边。

检查范围为完整笛卡尔背景，包含 IBM 内部和 OverSet 挖洞前的叶单元。检查内容包括编码顺序、层级对齐、无重叠和无缺口、边长正且有限，以及跨周期面的 2:1 平衡。近壁体网格、供体覆盖、流场守恒需另行验证。库调用方可包含 [BackgroundQuality.hpp](include/BackgroundQuality.hpp)，用 `mesh::checkBackground(tree.deviceView())` 读取汇总；该操作会等待指定 CUDA 流上的检查完成。

### 保留多个流体区域

静态 IBM 算例若包含封闭内腔和外部流体，可在两者各放一个种子。下面的二维方环会同时保留外流场和方环内的流体。用 ParaView 按 `zone` 查看，两个流体区均为 0，环内实体为 2，与轮廓相交的单元为 1。

```bash
./build/arbormesh2d --geometry examples/annulus.xy \
  --domain 0 0 1 1 --root-count 4 4 --level 5 \
  --seed .05 .05 --seed .5 .5 --out results/annulus
```

二维和三维静态 IBM 的 C++ 接口 `tree.classifyZonesFromSeeds(seeds)` 接收主机上的点数组。多个种子落在同一区域只计一次；任意一个种子无效会拒绝整次选择。单点可继续调用 `tree.classifyZones(seed)`。动网格和二维 OverSet 使用一个外部流体种子。三维静态 OverSet 仍可重复传入背景流体种子。

## 二维 IBM

`--geometry` 接收纯文本闭合折线。每行写一对 `x y`，空行分隔不同的环，`#` 后为注释。可重复首点或由程序自动闭合。支持多个物体和嵌套孔洞，轮廓须无自交、环间交叉、重叠边和零长度边。参见 [square.xy](examples/square.xy)。

在快速开始的基础上，下面的命令启用尺寸场，在方形右侧增加矩形体加密区，并在左边界的圆形范围内加密 CUT 单元。

```bash
./build/arbormesh2d --geometry examples/square.xy \
  --domain 0 0 1 1 --root 0.5 0.5 --level 7 --seed 0.05 0.05 \
  --feature-size --gradation 1.2 --cut-layers 2 \
  --region-box 0.65 0.3 0.95 0.7 5 volume \
  --region-circle 0.31 0.5 0.12 7 surface \
  --medial-axis-csv results/contacts.csv --size-field-csv results/sizes.csv \
  --medial-points results/axis2d.vtp --out results/adaptive2d
```

| 选项 | 作用 |
|---|---|
| `--tecplot` | 额外写出二维 `FEQUADRILATERAL` 格式的 `.dat` 文件。 |
| `--wall-distance` | 在顶点写入有符号距离 `wall_distance`，物体内部为负，外部及孔洞内为正。 |
| `--medial-axis-csv 路径` | 导出全部有效收缩圆，包括圆心、接触点、半径、弦长、分类和是否参与窄隙约束。 |
| `--size-field-csv 路径` | 需启用 `--feature-size`，导出各单元编号、中心坐标与目标尺寸。 |

二维 VTU 的所有点都位于 `z=0`。单元字段 `boundary_mask` 的位 0、1、2、3 分别对应 xmin、xmax、ymin、ymax。二维和三维 IBM 分区的 `zone` 均为 0 流体、1 CUT、2 物体或其他未连通区域。

### 二维 IBM 的边界分组和 CUT 边段

```bash
./build/arbormesh2d --geometry examples/annulus.xy --domain 0 0 1 1 \
  --root-count 4 4 --level 5 --seed .05 .05 --seed .5 .5 \
  --cut-faces --edge-regions examples/annulus.regions --out results/rings
```

`--cut-faces` 保存每个 CUT 单元碰到的全部轮廓边。可选的 [区域文件](examples/annulus.regions) 每行一个无符号 32 位整数，沿轮廓输入顺序给出从当前点到下一点的边号分组。末点连回首点，重复的闭合点不另计一条边。空行和 `#` 注释不计。不提供文件时区域为 0。

查看 `results/rings_cut_faces.csv`，按 `ring_id` 与 `region_ids` 分组累加 `length`。外环周长为 2.8，内环为 0.96。运动时读取同帧的 `frame_N_cut_faces.csv`，原始边号不随网格重排改变。[设备端查询与编号](docs/2d-meshing.md#轮廓接触表)

## 二维 OverSet

每个物体提供一个分层闭合折线文件，见 [overset2d.xy](examples/overset2d.xy)。每行写 `x y`，用空行分隔各圈。第一圈是物面，末圈必须显式给出 Top，中间各圈为近壁层。各圈点数相同，起点对应且绕向一致，相邻圈按下标连接成凸四边形。可以重复首点闭合。

```bash
./build/arbormesh2d --overset-block examples/overset2d.xy \
  --domain -2 -2 2 2 --root 1 1 --level 5 --seed -1.8 1.8 \
  --wall-distance --tecplot --out results/overset2d
```

多个物体重复指定 `--overset-block`，最多 255 块。各块 Top 须彼此分离且位于域内。种子位于公共外流场。与 IBM 的 `--geometry` 互斥。若物面与 Top 共用叶单元、不同 Top 共用叶单元或孔洞无法分辨，请增加 `--level` 或减小根尺寸。当前支持结构化环形近壁块，不支持近壁块互相穿插或二维 DMH。

背景先按真实物面应用可选的 `--feature-size`，随后将 Top 加密至 `--level`。二维 OverSet 的 `--cut-layers` 和局部加密的 `surface` 模式以 Top 为界面，尾流加密可用 `--region-box` 的 `volume` 模式。GPU 负责四叉树加密、平衡、连通分区和可选壁距，CPU 负责组装和接收边裁剪。中轴与尺寸场诊断文件仅适用于二维 IBM。

- `results/overset2d.vtu` 包含全部保留单元。按 `overset_state` 着色，1 为外部背景，2 为与 Top 相交的背景，3 为近壁层。公共背景的 `block_id` 为 0，其余从 1 开始按输入顺序编号。近壁单元的 `level` 为 0。可用 `--tecplot` 同时输出 DAT。
- `results/overset2d_links.csv` 每行对应接收边上的一段。单元编号与 VTU 一致，从 0 开始。`receiver` 的 `edge=i` 从局部节点 i 指向 (i+1) mod 4。`t0,t1` 是该段在边上的归一化区间。用 `w0..w3` 加权 `donor` 的四个节点值，可得到区间中点的双线性插值。背景孔边和近壁 Top 双向查找供体。此文件不包含守恒通量修正。

## 二维周期边界

二维 IBM 和 OverSet 都可以加 `--periodic x`、`--periodic y` 或 `--periodic xy`，也适用于固定背景和自适应运动。

```bash
./build/arbormesh2d --geometry examples/square.xy \
  --domain -2 -2 2 2 --root 1 1 --level 5 --seed -1.8 1.8 \
  --region-box -2 -0.4 -1.9 0.4 5 volume --periodic x --out results/channel
```

在 `results/channel_periodic.csv` 查找 VTU 两端的配对边。每一行给出一个公共区间，两边的单元编号均从 0 开始。动网格读取同帧的 `frame_N_periodic.csv`。周期选项处理平移邻接、跨边加密和平衡、流体连通性。物面和 Top 仍应留在域内，程序不会复制周期几何或设置物理通量。详见[配对列及设备接口](docs/2d-meshing.md#平移周期边)。

## 二维 GPU 原生访问与按需导出

固定背景和自适应动网格均提供 [DeviceMesh2D](include/DeviceMesh2D.hpp) 只读视图。调用 `updateDevice(pose)` 后，可直接将视图传入 CUDA 核函数读取背景叶子、邻接、近壁单元及供体插值数据。需要主机网格时调用 `download()`。原有 `update(pose)` 仍逐帧返回主机网格。

下方任一运动命令均可追加 `--export-every 8`，保留首尾帧并每 8 步导出一次。中间步骤照常计算，不下载整帧数组。默认仍导出全部帧。详见 [CUDA 调用示例、指针有效期和性能对照](docs/device-motion-2d.md)。

## 二维动态尺寸场

先准备参考轮廓和运动轨迹，再添加 `--feature-size`。以下命令生成 33 帧二维网格。

```bash
python3 examples/pitch2d.py pitch --steps 32
./build/arbormesh2d --geometry pitch/wall.xy --domain -1.5 -1.5 2.5 1.5 \
  --root .25 .25 --level 7 --seed -1 1 --cut-layers 2 \
  --motion pitch/poses.txt --pivot .25 0 --adaptive-motion \
  --feature-size --circle-points 20 --gap-layers 4 --gradation 1.3 \
  --check-background --out pitch/adaptive-sizes
```

用 ParaView 打开 `pitch/adaptive-sizes/motion.pvd`，按 `target_size` 显示每帧的单元中心目标边长，按 `level` 查看实际加密。去掉 `--adaptive-motion` 可保持背景编号，固定背景可能需要更多显存。使用 OverSet 时将 `--geometry pitch/wall.xy` 改为 `--overset-block pitch/layers.xy`。目标尺寸取自真实壁面，近壁块跟随刚体运动。每次重跑请更换输出目录。启用自适应运动和尺寸场后，可在 `steps.csv` 查看 `sizing_roots`，它表示本帧参与尺寸加密的根单元数。姿态不变并沿用上帧时为 0。`bounded` 统计由参考尺寸样点直接确定的非切割单元中心数量，`certified` 统计沿用上帧判定的数量。

可追加 `--export-every 4` 减少写出帧。运动模式的尺寸结果随 VTU 保存，单文件 `--size-field-csv`、中轴输出及局部加密区域只用于静态命令。多条轮廓共用同一刚体姿态。

## 二维 GPU 流场转移

需要在运动步之间保留单元平均值时，可在 C++ 中使用 [FlowField2D](include/FlowField2D.hpp)。首次网格调用 `field.initialize(mesh)`，随后每次 `grid.updateDevice(pose)` 后调用 `field.transfer(mesh)`，可直接从 CUDA 核函数读写返回的设备视图。支持固定背景和自适应 IBM、OverSet。原有网格命令不会自动分配流场。

详见[流场接入、守恒范围、俯仰试验和 ParaView 诊断](docs/flow-field-2d.md)。

## 二维固定背景动网格

在二维 IBM 或 OverSet 命令上加 `--motion poses.txt`。每行按 `时间 角度(度) x平移 y平移` 填写，时间严格递增，可用 `#` 注释。每帧从原始坐标绕 `--pivot x y`（默认原点）逆时针旋转，再平移。所有物体共用同一刚体变换。保留一个始终位于外部流体的种子点，所有时刻的物面或 Top 应在域内并与外边界留出间距。

用 [pitch2d.py](examples/pitch2d.py) 生成闭尾缘 NACA 0012 和显式的近壁层。以下两条命令分别输出 65 帧，`--out` 指定新目录或空目录。

```bash
python3 examples/pitch2d.py pitch --steps 64
./build/arbormesh2d --geometry pitch/wall.xy \
  --domain -1.5 -1.5 2.5 1.5 --root .25 .25 --level 7 --seed -1 1 \
  --cut-layers 2 --motion pitch/poses.txt --pivot .25 0 --out pitch/ibm
./build/arbormesh2d --overset-block pitch/layers.xy \
  --domain -1.5 -1.5 2.5 1.5 --root .25 .25 --level 7 --seed -1 1 \
  --cut-layers 2 --motion pitch/poses.txt --pivot .25 0 --out pitch/overset
```

- 在 ParaView 中打开各目录的 `motion.pvd`。IBM 按 `zone` 着色，OverSet 按 `overset_state` 着色。动网格保留原始背景编号，OverSet 的挖洞单元标为 0 并设为 VTK 隐藏单元。读取 Tecplot 时请过滤状态 0。
- 二维固定和自适应运动都可以在运行中打开 `motion.pvd` 查看已保存的帧。若后续姿态覆盖种子点，程序会报错退出，已有帧仍可打开。调整种子点后请换新目录重新运行。
- `frame_N_links.csv` 对应当帧 VTU 中的固定单元编号。`steps.csv` 记录更新毫秒数、区域状态改变数、新露出单元数和插值段数，首帧将全部背景单元记为初始化。更新时间不含壁距和文件写出。
- 程序将所有输入姿态的界面范围预加密到 `--level`，按 `--cut-layers` 扩展并预留一圈邻居。支持 `--wall-distance` 和 `--tecplot`。当前运动模式不叠加特征尺寸场、额外局部加密和中轴输出。无 `--motion` 时仍使用原静态模式。
- [C++ 更新接口、性能对照及范围限制](docs/moving-mesh.md)。

## 二维自适应动网格

在 `--motion` 后增加 `--adaptive-motion`，即可让局部细网格随物体移动。GPU 自动处理加密、粗化和供体复核，命令与输出格式不变。详见[性能与传输量对照](docs/adaptive-motion-2d.md#gpu-更新性能)。沿用上节生成的输入文件，分别运行两种方法。

```bash
./build/arbormesh2d --geometry pitch/wall.xy \
  --domain -1.5 -1.5 2.5 1.5 --root .25 .25 --level 7 --seed -1 1 \
  --cut-layers 2 --motion pitch/poses.txt --pivot .25 0 --adaptive-motion --out pitch/local-ibm
./build/arbormesh2d --overset-block pitch/layers.xy \
  --domain -1.5 -1.5 2.5 1.5 --root .25 .25 --level 7 --seed -1 1 \
  --cut-layers 2 --motion pitch/poses.txt --pivot .25 0 --adaptive-motion --out pitch/local-overset
```

打开 `motion.pvd`，选择 Surface With Edges 并按 `level` 着色。自适应模式的编号可能随帧改变。OverSet 导出时压缩已挖除的背景，`frame_N_links.csv` 必须配合同帧 VTU 使用。每帧自动复核前一帧的供体，重新计算覆盖区间和权重。

`steps.csv` 中的 `leaves` 为挖洞前背景叶数，`cells` 为实际输出数，`splits` 和 `merges` 为相邻帧的四叉树拆分和合并数，`retained` 为位置和层级不变的叶数。`reused_links` 为复核后沿用的供体配对数，`cached_edges` 和 `searched_edges` 分别统计旧配对足以覆盖和需要补查的接收边。首帧无历史数据。查看[基准和 C++ 接口](docs/adaptive-motion-2d.md)。

## 三维 IBM

建网前可在 CPU 上单独检查 STL 或表面 VTU，不生成网格，也不修改文件。未压缩 VTU 可直接读取 ASCII、内嵌 Base64、附加 Base64 和附加原始二进制，支持大小端和 UInt32、UInt64 数据头。

若 ParaView 打开三维 IBM 文件时显示 XML 解析错误或零单元，重新生成时可加 `--inline-vtu`。适用于完整静态网格、运动帧和多卡分片，文件通常更大。切片、分区诊断和 Full OverSet 不使用此选项。

ParaView 保存 VTU 时可将 `Compressor Type` 设为 `ZLib`。如果提示需要 zlib，请安装 zlib 开发包后重新配置并编译，或另存为不压缩的 VTU。当前不支持 LZ4 和 LZMA。输入压缩选项不影响输出格式。

```bash
./build/arbormesh3d --check-surface examples/wall.vtu --require-closed
```

开放薄片可省略 `--require-closed`。发现退化面、重复面、绕向冲突、非流形边或顶点时，命令返回非零退出码并列出首个问题的三角形编号及输入标签。若有开边，`first_boundary` 给出其中一个边界面。可以通过 `source_face_id` 回查拆三角之前的输入面。检查按读入后的顶点编号进行，不自动焊接、补洞或翻转物面。详见[检查范围与数值含义](docs/mesh-access-3d.md#建网前检查物面)。

带 VTK_QUAD 的表面另报原始边连接超过两个面的数量 `original_nonmanifold_edges` 和拆分对角线冲突数量 `diagonal_conflicts`。若出现后者，可以先在检查命令中试用 `--resolve-quad-diagonals`。

```bash
./build/arbormesh3d --check-surface examples/quad_seam.vtu --resolve-quad-diagonals --require-closed
```

用 `rotated_quads` 确认更换了多少条对角线。确认后在三维建网命令中加同一个选项，作用于物面和显式 Top。用同一物面导出壁距时也可在 `arbormesh_dmh_dat` 命令末尾加此选项。默认仍从第一个顶点拆分。非平面四边形可能改变局部形状和挖洞结果，需复核连接与面积。此选项不能消除原始的非流形边。

用 `--surface 文件.vtu` 读取表面网格，或用 `--stl 文件.stl` 读取 ASCII / 二进制 STL。计算有符号壁距时，使用闭合、法向一致且朝外的物面。

```bash
./build/arbormesh3d --surface examples/wall.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8 \
  --wall-distance --parts --dat --slice 2 0 --out results/cube
```

示例的 `results/cube.vtu` 包含 4,912 个六面体，`results/cube_slice.vtu` 显示与 z=0 切片对应的一层单元。

| 选项 | 输出与要求 |
|---|---|
| `--parts` | 需种子点。按非空区域写出 `_fluid.vtu`、`_cut.vtu`、`_geom.vtu` 及计算域六个边界面文件。 |
| `--slice 轴 坐标` | 提取指定位置的一层完整单元，轴 0、1、2 对应 x、y、z。 |
| `--no-full` | 跳过完整 VTU，适合只输出切片、分区或 Tecplot 的大算例。 |
| `--dat` | 需种子点。额外输出 Tecplot ASCII `FEBRICK` 体网格。 |
| `--wall-distance` | 需种子点。与 `--parts` 或 `--dat` 配合保存顶点壁距。完整 VTU 和切片包含 `level`、`surface`，分区后还有 `zone`。 |
| `--iso 数值` | 需 `--wall-distance`。提取该壁距等值面，结果非空时生成 `_iso.stl`。 |
| `--cut-faces` | 为完整三维 IBM VTU 生成 `_cut_faces.csv`。每行记录一个单元与一个物面三角形的接触，含区域、来源面号、分片面积和形心。 |

### 按区域查看 CUT 单元接触的物面

```bash
./build/arbormesh3d --surface examples/wall.vtu \
  --domain -2 -2 -2 2 2 2 --root-count 4 4 4 --level 5 --seed -1.8 1.8 1.8 \
  --surface-frames --cut-faces --check-background --out results/contacts
```

将 `results/contacts_cut_faces.csv` 的 `cell` 对应到 `contacts.vtu` 的单元序号，`input_face_id` 对应到 `contacts_surface.vtp` 的三角形序号，均从 0 开始。同一单元可有多个区域。按 `body_id` 和 `region_ids` 汇总 `area` 即得域内表面积，只有正面积行提供 `cx,cy,cz`。仅接触点、边或重合面另一侧的记录仍保留。动网格按保存帧读取 `frame_N_cut_faces.csv`。重跑请换前缀。该表不改变体单元形状。详见[设备接口和面积归属](docs/mesh-access-3d.md#cut-单元与物面三角形)。

## 三维 IBM 固定背景动网格

默认固定背景。在下例中追加 `--adaptive-motion` 可启用 GPU 局部加密与粗化，减少大范围运动所需的叶单元。自适应模式下每步重新获取单元索引，支持同样的二进制 VTU 和可选 `--dmh-out`。

下例生成有限展长的 NACA 0012 机翼，绕四分之一弦长处的展向轴俯仰 ±10°。一个周期含 65 帧，计算每一帧并保存其中 9 帧。

```bash
python3 examples/pitch3d.py pitch3d
./build/arbormesh3d --surface pitch3d/wing.vtu \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --seed -.9 -.9 -.9 \
  --level 7 --cut-layers 2 --motion pitch3d/poses.txt \
  --pivot .25 0 0 --axis 0 0 1 --export-every 8 --out pitch3d/frames
```

在 ParaView 中打开 `pitch3d/frames/motion.pvd`，按 `zone` 着色，用 Threshold 选择 1 查看 CUT 层。输出目录应为新目录或空目录。

- `--motion` 每行填写 `时间 角度(度) tx ty tz`，时间严格递增，支持空行和 `#` 注释。每帧从原始坐标按右手规则旋转后平移。
- `--pivot` 为旋转中心，默认原点。`--axis` 为非零旋转轴方向，默认正 z 轴。`--export-every N` 默认 1，始终保存首尾帧。
- 需要一个始终位于目标流体内的 `--seed`。所有姿态应严格位于计算域内部。程序预加密整个运动范围和邻居层，随后固定单元编号和层级，只更新物面和分区。运动范围较大时会占用更多显存。
- 此模式默认生成完整二进制 VTU，可按需追加 `--dmh-out 目录`。支持动态尺寸场，暂不叠加额外区域或壁距。无 `--motion` 时沿用静态流程。参见 [GPU 接口和逐帧对照](docs/fixed-motion-3d.md)。

## 三维 IBM 距离带与空间探针

静态网格和运动网格都可按物理距离或采样点要求加密。下面给两片独立运动、弯扭变形的机翼设置近壁距离带，并对尾流中的指定位置提出网格尺寸要求。

```bash
python3 -B examples/flexible_wings.py pair3d --modes
printf '0.5 0 0\n1.1 .45 0 6\n1.1 -.45 0 0 .015625\n' > pair3d/sites.txt
./build/arbormesh3d --surface pair3d/wing.vtu --surface pair3d/wing.vtu \
  --body-motion pair3d/rigid.txt --deform pair3d/deform.txt --adaptive-motion \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --seed -.9 -.9 -.9 \
  --level 6 --cut-layers 2 --feature-size --gradation 1.5 --stable-contacts \
  --distance-band .015625 .046875 6 --body-band 1 .03125 .0625 6 \
  --sample-points pair3d/sites.txt --surface-frames --export-every 8 --out pair3d/frames
```

在 ParaView 同时打开 `motion.pvd`、`surface.pvd` 和 `samples.pvd`。按 `level` 看背景分辨率，按 `displacement` 看物面运动，按 `target_status` 看探针要求。每条时间序列只含保存帧。静态模式输出 `<前缀>_surface.vtp` 和 `<前缀>_samples.vtp`，请使用新的诊断文件名。

| 参数 | 用法 |
|---|---|
| `--distance-band 内宽 外宽 L` | 与距离带相交的闭单元盒至少细化到 L。宽度按几何长度单位，可重复。开放片用等宽带。两侧宽度不同时，要求共享顶点的封闭网格、绕序一致且法向朝外。 |
| `--body-band ID 内宽 外宽 L` | 仅对指定物体应用，ID 从 0 开始，按输入顺序。多条约束取更细者。 |
| `--sample-points 文件` | 每行 `x y z [最低层级 [最大边长]]`，允许空行和 `#` 注释。坐标固定在世界空间。0 关闭对应约束。仅三列时只查询足点、法向、距离和所在单元。 |
| `--leaf-budget N` | 对距离带和采样点引入的额外细分设置网格总叶数上限，包括平衡与 CUT 邻层。若容纳不下，保留该帧本来的几何网格并报告未满足项。原网格自身可以超过 N。 |
| `--surface-frames` | 导出三角形物面、区域和来源面号、顶点号、物体号、面积、法向和相对参考位置的位移。 |

要区分同一物体上的不同边界，在物面 VTU 的 `CellData` 给每个原始面填一个 `region_ids`（UInt32）。可另填 `source_face_ids`（UInt64）。用 `--surface-frames` 导出后，在 ParaView 按 `region_ids` 着色或筛选。四边形拆出的两个三角形保留相同的区域和来源面号。用 `--sample-points` 时，探针也会写出最近物面的这两个字段。多物体请结合 `body_id` 区分。详见[物面和探针输出](docs/mesh-access-3d.md#向-paraview-输出物面和采样数据)。

静态和自适应运动模式在 `--level` 上限内执行加密。固定背景只检查保存帧的覆盖情况。`target_status` 的 0–6 依次表示已满足、仅查询、域外、输入无效、层级受限、预算受限、背景过粗。诊断与常规 VTU 可配合 `--dmh-out`。这些 IBM 参数不用于 OverSet。

对于相邻单元的重合采样位置，C++ 接口 `surface::SharedSites3D` 可共享几何查询，保留各自的单元数据。对于随物面移动的材料点，`surface::SurfaceMap3D` 可保留重心权重，更新附着位置、插值顶点量或反向分配点载荷。参见[设备端查询、材料点与二进制输出](docs/mesh-access-3d.md)。

## 尺寸场与局部加密

二维和三维 IBM 默认将 CUT 加密至 `--level`。加上 `--feature-size` 后，由曲率、锐角或锐边、窄隙和尺寸过渡共同确定目标尺寸，以 `--level` 限制尺寸场加密深度。OverSet 的尺寸场使用真实物面，另叠加近壁体网格尺寸约束。

```bash
./build/arbormesh3d --surface examples/wall.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8 \
  --feature-size --sharp-angle 45 --circle-points 20 --gap-layers 4 \
  --gradation 1.25 --cut-layers 2 --box 0.35 -0.5 -0.5 2 0.5 0.5 4 volume \
  --medial-points results/axis3d.vtp --out results/adaptive3d
```

| 尺寸场参数 | 默认值 | 调整效果 |
|---|---:|---|
| `--sharp-angle` | 45° | 锐边或折线转角阈值，范围 0–180 度。降低阈值会让更多转折采用最小尺寸。 |
| `--circle-points` | 20 | 每整圆的目标单元数，取正数。增大后曲率区域更细。 |
| `--gap-layers` | 4 | 窄隙目标层数，取正数。用两接触点之间的弦长除以该值估算局部尺寸。 |
| `--stable-contacts` | 关闭 | 仅三维，需 `--feature-size`。多个面提供完全相等的切球半径时按输入三角面编号选取，适合将动态网格和重新排序的静态网格作对照。 |
| `--gradation` | 1.1 | 必须大于 1。尺寸增长率上限为该值减 1，越接近 1，细网格向外延伸越远。 |
| `--medial-points 路径.vtp` | 关闭 | 需 `--feature-size`。导出筛选后保留的中轴采样点。 |

在 ParaView 中打开 VTP，选择 **Points** 显示并按 `target_size` 着色。`feature_size` 是该次接触给出的限幅后窄隙尺寸，`target_size` 是采样点位置的最终尺寸场值。另有 `radius`、`chord`、`contact_angle_degrees` 和 `classification`（0 待判、2 锐角或锐边、3 窄隙）。局部光滑边界造成的伪分支保留在二维诊断 CSV 中。[中轴诊断结果说明](docs/medial-contact-filter.md)

局部加密选项可重复指定。`L` 是该区目标层级，`mode` 取 `surface` 或 `volume`。前者只作用于区域内的界面单元，OverSet 同时检查物面和 Top。后者作用于整个区域。二维或启用尺寸场时，局部层级须小于等于全局 `--level`。

| 形状 | 命令行参数 |
|---|---|
| 二维矩形 | `--region-box xmin ymin xmax ymax L mode` |
| 二维圆 | `--region-circle cx cy r L mode` |
| 三维长方体 | `--box xmin ymin zmin xmax ymax zmax L mode` |
| 三维球 | `--sphere cx cy cz r L mode` |
| 三维圆柱 | `--cylinder x0 y0 z0 x1 y1 z1 r L mode`，前六个数为两端面中心 |
| 三维封闭几何 | `--region-mesh 文件.stl或.vtu L mode`，需闭合且法向朝外 |

## 三维动网格几何尺寸场

在三维 IBM 或 OverSet 运动命令中追加 `--feature-size --gradation 1.5`。可同时使用 `--circle-points`、`--gap-layers`、`--sharp-angle` 和 `--cut-layers`。打开 PVD，用 `target_size` 查看每帧单元中心的几何目标尺寸。尺寸场按当前物面计算，原始近壁体单元的尺寸不变。

- 自适应 IBM 允许按场值降低平缓区域的 CUT 层级。自适应 OverSet 保留物面和 Top 的目标加密带，在此基础上按真实物面尺寸场补充加密。
- 固定背景按运动包围盒和尺寸梯度下界一次性预留足够的分辨率。场值逐帧变化，拓扑不变。小梯度和长行程可能显著增加预留网格量。
- 多体运动后可按 `target_size` 查看间隙附近的目标尺寸。参见[多体尺寸场示例](docs/motion-fields-3d.md)。

双翼算例的 L5–L8 更新速度、显存、首帧开销和重建一致性见[三维动态尺寸场与变形双翼验证](docs/dynamic-sizing-validation-3d.md)。刚体、持续变形和分段保持形状分别给出基线与复现方法。

## 三维逐顶点变形

三维 IBM 和 OverSet 可用 `--deform frames.txt` 直接指定非刚性运动。清单每行是时间和每个物体的坐标文件，支持绝对坐标 `.xyz`、参考位移 `.disp`、同拓扑表面 `.vtu`，或用 `-` 保持初始形状。可同时使用 `--body-motion` 叠加独立姿态，时间列须一致。见[双翼弯曲、扭转与 GPU 顶点输入示例](docs/deformation-3d.md)。

长轨迹也可以在清单开头用 `@mode` 声明固定位移场，再给出每个时刻的权重。位移场常驻 GPU。运行 `python3 -B examples/flexible_wings.py flex --modes` 生成示例。见[模态输入格式](docs/deformation-3d.md#用模态和权重描述长轨迹)。

对于 OverSet，每块的物面顶点必须与输入近壁网格壁面节点在参考坐标下一一匹配。给定 Top 在物体坐标系保持固定，随刚体运动一起移动。内部节点在 GPU 上求解位移，逐帧检查单元雅可比。变形过大时程序会报告问题单元并拒绝该帧。见[近壁变形与限制](docs/deformation-3d.md#overset-近壁网格)。

## 三维多物体独立运动

使用 `--body-motion` 替代 `--motion`。文件中每行先写时间，随后按输入顺序为每个物体填写十个值 `px py pz ax ay az 角度 tx ty tz`。前三个为转心，随后是非零轴向、右手旋转角度（度）和平移。每帧使用参考坐标，所有物体共用时间列。保持一个物体静止时，重复填写它的姿态即可。不要再传全局 `--axis` 或 `--pivot`。

以下例子将两个参考位置相同的立方体分别移动至左右两侧，绕不同轴反向转动。

```bash
./build/arbormesh3d --overset-config examples/blocks.json --overset-config examples/blocks.json \
  --body-motion examples/two-bodies.txt --adaptive-motion --donors \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 4 --seed -2.8 1.8 1.8 --out pair
```

IBM 使用重复的 `--surface` 或 `--stl`，去掉 `--donors`。两种模式均可省略 `--adaptive-motion` 使用固定背景。C++ 传入多个几何或近壁块后调用 `updateBodies(poses)`。单个姿态在 API 中表示所有物体共同运动，独立姿态数量应与物体数一致。所有轨迹必须保持在域内，运动不会自动处理实体碰撞。

## 三维大规模动网格分区

只需要完整 IBM 背景和 CUT 时，C++ 调用方可设 `MotionGrid3D::classifyZones=false` 跳过连通分区。此时若未设置 `sizing`，满展向物面的包络可以接触周期轴两端，所有顶点仍须留在主域内。公开头 `ArborMesh3D.hpp` 提供当前物面、独立邻接和可跨帧持有的 GPU 快照。参见[三维接入与生命周期](docs/mesh-access-3d.md)。

只读取设备数组时使用 `deviceView()`，需要完整邻接时调用 `deviceMesh()`。参见[双翼 L5、L7、L8 耗时和显存](docs/local-partition-3d.md)。

[双翼独立运动与弯扭变形示例](docs/motion-hotspots-3d.md)提供复跑命令和分项耗时。

## 三维逐轴周期边界与新旧叶映射

三维 IBM 和 OverSet 的静态、固定背景或自适应背景均可选用 `--periodic x`、`--periodic yz`、`--periodic xyz` 等组合。两端按平移配对，跨面层级差不超过 1，粗面可对应四个细面。默认各轴均为物理边界。

```bash
python3 -B examples/flexible_wings.py periodic-wings --modes
./build/arbormesh3d --surface periodic-wings/wing.vtu --surface periodic-wings/wing.vtu \
  --body-motion periodic-wings/rigid.txt --deform periodic-wings/deform.txt --adaptive-motion \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --level 6 --seed -.9 -.9 -.9 \
  --cut-layers 2 --periodic xyz --leaf-map --export-every 8 --out periodic-wings/frames
```

- `--periodic` 生成静态 `<前缀>_periodic.csv` 或运动 `frame_N_periodic.csv`，每行表示一片真实配对区域。保留完整背景叶号、活动单元号、两侧面号、象限与周期长度。DMH 和 Foundation VTU 仍保留两侧独立边界，周期配对需读取配套表。
- `--leaf-map` 单独用于运动序列，从第二个保存帧起生成 `frame_N_map.csv`。上例中的 `frame_8_map.csv` 对应第 0 帧和第 8 帧。只需映射时可省略 `--periodic`。
- GPU 调用方设置 `MotionGrid3D::periodic` 和 `trackLeafMap`，通过 `adjacent()`、`PeriodicPairs3D` 和 `leafMap()` 读取。周期拓扑不自动复制越界物体或施加物理边界条件。详见[完整接口、编号与文件格式](docs/periodic-3d.md)及[双翼验证和性能对照](docs/periodic-validation-3d.md)。

## 三维 GPU 网格访问

在三维 IBM 或 OverSet 运动对象更新完成后调用 `deviceMesh()`。CUDA 内核可直接按组合 VTU 的单元编号读取顶点、区域、跨层邻居、几何尺寸及按接收面组织的供体连接。无需先生成 VTU 或 DMH。参见[设备视图和可编译的 CUDA 示例](docs/device-mesh-3d.md)以及[双翼独立运动算例](docs/motion-fields-3d.md#复现双翼试算)。

新增接口的耗时、显存、逐帧核对与复现命令见[三维网格接入验证](docs/mesh-access-validation-3d.md)，包括共享采样、有限线段可见性、外部加密与材料点映射。

## 多节点三维 IBM（实验）

需要 CUDA、MPI 和各节点都能访问的程序与结果目录。启用可选程序后，每个进程使用一张不同的 GPU。先通过集群调度器或节点环境分配空闲卡。每个进程单独可见一张卡时，直接使用该卡。同一台机器的进程共享一个可见列表时，按本机进程顺序选卡。

以下示例使用两台机器，每台两张已分配的卡。`nodeA` 和 `nodeB` 换成实际主机名。启动参数采用 Open MPI 的写法。

```bash
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release -DARBORMESH_ENABLE_MPI=ON
cmake --build build-mpi -j 2 --target arbormesh_mpi3d
mkdir -p results
mpirun --host nodeA:2,nodeB:2 -np 4 ./build-mpi/arbormesh_mpi3d \
  --surface examples/wall.vtu --domain -1.5 -1.5 -1.5 1.5 1.5 1.5 \
  --root-count 4 4 4 --level 6 --seed -1.4 -1.4 -.9 --periodic xz \
  --out results/distributed --inline-vtu
```

在 ParaView 打开 `results/distributed/mesh.pvtu`，保留目录中的全部 `partN.vtu`。输出目录必须尚不存在。省略 `--out` 和 `--inline-vtu` 可以只生成网格并查看计时。追加 `--repeat 5` 会先预热一次，再独立建网五次。重复计时不能同时写文件。至少提供一个流体种子，可重复使用 `--seed`。每个进程至少需要一个根单元。若各进程的 `owned` 差别大，可加 `--predict-load` 比较。该程序接收一个物面文件，可包含多个物体。尺寸场和 Full OverSet 请使用对应的单机程序。

在上面的命令中追加 `--motion poses.txt` 可整体平移和旋转，轨迹每行依次填写时间、角度、三个方向的平移量。可用 `--pivot x y z` 和 `--axis x y z` 指定转心和转轴。使用 `--deform frames.txt` 可逐点形变，格式与单机三维相同。两种输入同时使用时，时间必须一致。各帧保持输入顶点次序和三角面连接。示例输出目录必须是新目录，打开其中的 `motion.pvd` 查看运动。

`--predict-load` 只在首帧选取分区，后续保持不变。日志中 `reused_leaves` 为保留的叶数，`remote_balance` 为仅因邻区约束变化而重建的进程数，`relabeled` 为保留叶但需刷新区域的进程数。`--rebuild` 用于对照，会在每帧重新建网。

## 单机多 GPU 三维 IBM（实验）

已在 2、3、4、6、8 张实体 GPU 上核对静态 IBM 网格。显式构建独立程序。先确认可用设备，使用 `--devices` 列出参与同一网格的两张或更多可见卡。下面示例需要四张空闲卡，设备编号按实际分配修改。

```bash
cmake --build build -j 2 --target arbormesh_multi3d
./build/arbormesh_multi3d --devices 0 1 2 3 --surface examples/wall.vtu \
  --domain -2 -1.5 -1 2 1.5 1 --root-count 4 2 2 --level 5 \
  --seed -1.9 -1.4 -.97 --periodic xz --out results/parallel
```

在 ParaView 打开 `results/parallel/mesh.pvtu`，保留同目录所有 `partN.vtu`。若遇到 XML 读取问题，在生成分片时加 `--inline-vtu`。每张卡至少需要一个根单元。输出目录必须是新目录。省略 `--out` 仅打印计时。追加 `--host-staging` 可强制经主机中转。若单卡的 `owned` 远大于其他卡，可用 `--rebalance` 重试并比较每卡叶数、通信量及总时间。使用 `--device 0` 替换整段设备列表，可做单卡对照。Full OverSet 继续使用 `arbormesh3d`。详见[多卡运行检查](docs/parallel-roadmap.md#多卡静态-ibm-验收)。

多卡可额外使用下列选项。

- `--predict-load` 在初次细分前预估各区域工作量，适合物体集中在局部的算例。可与 `--rebalance` 一起使用。留意 `max_refined_before`、`max_refined_after` 和 `total_s`，小网格可能增加耗时。
- `--feature-size` 使用几何尺寸场。可同时设置 `--gradation`、`--circle-points`、`--gap-layers`、`--sharp-angle` 和 `--stable-contacts`。这些尺寸选项也可用于同一程序的单卡对照。

### 多卡刚体与变形序列

可复用现有 `--motion`、`--body-motion` 和 `--deform` 输入。每个独立物体提供一份 `--surface`，顺序与运动表一致。以下命令需要三张可见卡。

```bash
./build/arbormesh_multi3d --devices 0 1 2 \
  --surface examples/wall.vtu --surface examples/wall.vtu \
  --body-motion examples/two-bodies.txt --domain -3 -2 -2 3 2 2 \
  --root-count 6 4 4 --level 5 --seed -2.8 1.8 1.8 \
  --predict-load --rebalance --inline-vtu --out results/parallel-motion
```

在 ParaView 中打开 `results/parallel-motion/motion.pvd`。每个 `frame_N` 目录中保留 `mesh.pvtu` 和所有分片。需要减少写盘时追加 `--export-every 8`。运动时各物面必须留在域内，变形文件应保留顶点对应关系。日志中 `held=1` 表示物面未变，`changed_roots` 是需要复查的根数，`relocated` 和 `migrated` 分别对应跨帧换卡的保留叶和本帧重分区搬移的叶。

`layout_held=1` 表示沿用上帧网格。若同时出现 `held=0`，物面位置已经变化，使用物面交点或法向的程序仍需刷新相关几何数据。

### 物体只在局部运动

使用 `--window-roots auto` 自动选择运动范围。程序会预读一次完整轨迹，打印窗口数量 `window_count`、各窗口的六个下标 `window_roots` 和预读耗时 `window_scan_s`。同一物体上有多处相隔的形变时，照常传入一份 `--surface` 和对应的 `--deform` 文件，不必拆开物面。多个窗口在日志中以 `|` 分隔。使用逐帧变形文件时会读取两遍文件。可将设备列表替换为 `--device 0` 做单卡运行，单卡时去掉 `--predict-load` 和 `--rebalance`。

```bash
./build/arbormesh_multi3d --devices 2 0 1 \
  --surface examples/wall.vtu --surface examples/wall.vtu \
  --body-motion examples/two-bodies.txt --domain -5 -4 -4 5 4 4 \
  --root-count 10 8 8 --window-roots auto \
  --level 5 --seed -4.6 -3.6 -3.6 --periodic xz \
  --predict-load --rebalance --inline-vtu --out results/window
```

打开 `results/window/motion.pvd` 查看动画。日志中 `regions=2` 表示正在使用窗口，`regions=1` 表示按完整域更新。可追加 `--feature-size --stable-contacts`。此时 `restricted_contacts` 显示每张卡上能缩小接触搜索范围的采样方向数。如果物体越过窗口、边缘过密或窗口外的目标尺寸受到影响，程序会自动使用完整域。此后如需再次使用窗口，请调整范围并重新启动。省略 `--out` 可以只测更新时间。

已知范围时，可把上例中的 `--window-roots auto` 换为 `--window-roots 1 2 2 9 6 6`，省去预读。按 X、Y、Z 从 0 开始编号，包含前三个下标，排除后三个。让运动物体和种子点分别留在窗口内外，窗口边缘与物体、计算域边界之间都留出空白。使用尺寸场时建议留出更宽的余量。

显式窗口很大、物体只在其中一小块运动时，可再加 `--local-updates`。程序会先读取轨迹，保留窗口内无需改动的部分。此选项不能与 `--window-roots auto` 同时使用。示例中的轨迹见[测试输入](docs/root-motion.md#可复现轨迹)。

```bash
./build/arbormesh_multi3d --devices 0 1 2 --surface examples/wall.vtu \
  --motion local-sweep.txt --domain -24 -24 -24 24 24 24 --root-count 64 64 64 \
  --window-roots 8 8 8 56 56 56 --local-updates --periodic xz --level 6 \
  --seed -23.25 -23.25 -23.25 --changes --inline-vtu --out results/local-window
```

打开 `results/local-window/motion.pvd`。日志中的 `regions=3` 表示只更新窗口内的一部分，2 表示更新整个窗口，1 表示更新全域。比较 `window_leaves` 和 `update_leaves` 可查看窗口大小和当前更新区大小。窗口太窄、多个运动范围分离或保护检查未通过时，程序自动选用原窗口或全域。

对只在局部形变的连续物体，例如仅摆尾的鱼，IBM 允许静止部分穿过窗口边界。请将所有发生变化的三角面留在窗口内。门板开合时，如果两侧都需要保留流体，请在两侧分别放置 `--seed`。只在一侧播种时，隔开的另一侧会随通道开闭改变区域。分界网格无法匹配时，程序会切回完整域。使用 `--feature-size` 时建议先选 `--window-roots auto`。查看日志中的 `regions`，2 表示分区更新，1 表示当前使用完整域。

在窗口命令中追加 `--changes` 可统计每步新增叶 `added`、删除叶 `removed` 和保留叶中的标记或区域变化 `relabeled`。其中 `outside_relabeled` 只统计窗口外的变化。`moved_triangles` 是坐标发生变化的输入三角面数。`full_change=1` 表示本帧需要读取完整布局，不能把该行的增删零值理解为没有变化。统计会计入更新时间，需要单独测建网速度时请省略此选项。

多个物体中只有一部分运动时，在 `--deform` 清单里给静止物体的每一行填 `-`。若还使用 `--body-motion`，让它在各帧保持相同姿态。标准 IBM 窗口会自动跳过静止物体的重复输入，`input_vertices` 显示本帧提交的顶点数。首帧需要完整输入。使用 `--feature-size` 或已切回完整域时仍会提交完整坐标。

单个物体只在局部形变时，可在 `@mode` 位移文件中把静止顶点的位移填成 `0 0 0`。保留原始顶点顺序和全部行。物体的刚体姿态固定时，标准 IBM 窗口会自动减少后续帧的顶点输入。恒定权重的非零位移仍会作用于物体。

若出现 `IBM seed intersects surface`，请检查 `--seed` 指定的位置是否在某一帧落入物面切过的单元。窗口内部的辅助点被物面穿过时，程序会自动切回完整域并使用原来的 `--seed`。

## 三维近壁体网格预检

可单独检查 HEX8、HEX27、TET4 和 TET10。只读取文件，无需 GPU。第二条命令另外要求最小归一化 Jacobian 达到 0.1，阈值按项目要求选择。

```bash
./build/arbormesh3d --check-volume examples/near-wall.vtu
./build/arbormesh3d --check-volume examples/near-wall.vtu --min-scaled-jacobian 0.1
```

发现负体积、方向翻转、局部折叠、退化、未能确认有效的 HEX8，或低于指定阈值时，命令返回非零。用 `first_bad` 定位首个问题单元，`worst_scaled` 定位归一化 Jacobian 最小的单元，编号从 0 开始。查看 `max_stretch` 判断薄层拉伸程度。`sampled_high_order` 是仅做采样检查的高阶单元数。这项检查不能排除不同单元相互穿透。详见[质量指标和检查范围](docs/volume-quality.md)。

还可以检查共形面及 HEX8 一对四连接。

```bash
./build/arbormesh3d --check-volume examples/near-wall.vtu --check-interfaces
```

示例应显示 `conformal_pairs=48`、`unpaired_faces=60` 和 `invalid_interfaces=0`。未配对面包含正常外露面，仍需结合物面和 Top 确认范围。若报告无效连接，请检查 `first_interface_cell` 及其面号 `first_interface_side`。

## 三维静态 OverSet

每个物体都需要三份输入。示例的 [wall.vtu](examples/wall.vtu) 是真实物面，[near-wall.vtu](examples/near-wall.vtu) 包含 26 个近壁六面体，[top.vtu](examples/top.vtu) 是近壁层的外壳。Top 必须显式提供。物面和 Top 可用 STL 或表面 VTU，近壁体网格支持 VTU 的 HEX8、HEX27、TET4 和 TET10。三份文件均支持[三维 IBM](#三维-ibm)列出的 VTU 输入格式。

```bash
./build/arbormesh3d --surface examples/wall.vtu \
  --near-wall examples/near-wall.vtu --near-wall-top examples/top.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8 \
  --parts --wall-distance --out results/overset
```

在 ParaView 打开 `results/overset.vtu`，选择 **Slice** 观察内外网格。按 `overset_state` 着色时，1 为外部背景，2 为与 Top 相交的背景，3 为近壁体网格。示例共 1,418 个流体单元。`block_id=0` 表示公共背景，物体从 1 开始按输入顺序编号。近壁单元的 `level=0`。

| 选项 | 用法 |
|---|---|
| `--near-wall 体网格 --near-wall-top 外壳` | 配合 `--surface` 或 `--stl` 运行单物体 Full OverSet。 |
| `--donors` | 为普通 VTU 附加 `前缀_donors.csv`。列为 `receiver,side,donor`，单元从 0 开始按组合 VTU 顺序编号。面编号沿用 Foundation 局部顺序，六面体依次为 z−、y−、x+、y+、x−、z+。每条记录为一个供体候选，同一接收面可有多个供体。无需 SDK，不受 DMH 的 128 关联上限约束。 |
| `--overset-block 物面 体网格 外壳` | 每个物体写一次，替代单物体输入。多个物体共用背景树。 |
| `--overset-config blocks.json` | 从 JSON 读取物体列表，需要编译时有 Boost.PropertyTree 头文件。路径相对于 JSON 所在目录。 |
| `--seed x y z` | 选在需要保留的背景流体中，可重复指定以保留多个连通域。 |
| `--co-resident-extra-level N` | 默认 0。同一物体的壁面和 Top 同格，或壁面进入 Top 接收面的供体采样范围时，允许在全局层级之上额外细分 N 级。仍无法分离同格壁面和 Top 时会报告错误。 |
| `--seam-extra-level N` | 默认 4，控制跨几何分区接缝的额外细分层级。 |
| `--parts` | 分开写出 `_background.vtu` 和 `_near_wall.vtu`。用 `--no-full` 跳过组合文件。 |
| `--wall-distance`、`--dat` | 前者输出真实壁距，后者按块和单元类型输出 Tecplot 数据。高阶单元在 Tecplot 中只保留角点，VTU 保留全部节点。 |
| `--repair-overlap` | 仅用于 OverSet 的 `--dmh` 导出，触发条件与代价见下文。 |

[blocks.json](examples/blocks.json) 提供了一个可运行的配置。向 `blocks` 数组追加其他物体即可生成多物体网格。每项都须使用 `full_overset`。当前 IBM 与 OverSet 分开运行。

```json
{
  "blocks": [
    {"type": "full_overset", "geometry": "wall.vtu", "near_wall": "near-wall.vtu", "top": "top.vtu"}
  ]
}
```

```bash
./build/arbormesh3d --overset-config examples/blocks.json \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8 \
  --feature-size --out results/blocks
```

也可读取 Foundation JSON 的 `final_mesh_info.block_mesh_list` 或顶层 `block_mesh_list`。要求每块 `block_mesh_type=2`，`surface_mesh_list`、`volume_mesh_list`、`top_face_mesh_list` 各含一条带 `file_path` 的记录。计算域、网格参数、种子点和输出路径由命令行提供。

背景加密会比较背景单元最短边与相交近壁单元包围盒最短边的一半。重叠区额外挖洞时，只有确认整个背景单元都被有效 HEX8 或 TET4 的并集覆盖才移除。证据不足时保留。粗细网格的挖洞边界错位时，局部修复可能沿 Top 向外扩展。组合网格的切片和等值面请用 ParaView 处理。

## 三维 OverSet 动网格

沿用显式物面、近壁体网格和 Top。下例准备一套封闭有限翼测试输入，绕展向轴俯仰，按空间位置局部拆分和合并背景网格。省略 `--adaptive-motion` 即为固定背景。

```bash
python3 examples/overset_pitch3d.py wing
./build/arbormesh3d --overset-block wing/wall.vtu wing/volume.vtu wing/top.vtu \
  --motion wing/poses.txt --pivot .25 0 0 --axis 0 0 1 \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --seed -.9 -.9 -.9 \
  --level 6 --cut-layers 2 --adaptive-motion --export-every 8 \
  --donors --out wing/frames
```

- **仅生成网格**时去掉 `--donors`，省去供体搜索和表格输出。打开 `wing/frames/motion.pvd`，按 `overset_state` 着色。
- **需要连接**时保留 `--donors`，每步计算并验证双向供体，只在保存帧写出 `frame_N_donors.csv`。编号对应本帧组合 VTU。每帧的活动单元数都可能变化。
- **额外写 DMH**时追加 `--dmh-out wing/native`。DMH 独立组装，按所选帧导出。若某帧因供体超限而无法导出，程序停止追加 DMH，继续写完原生 VTU 序列并在最后报告失败。
- 近壁块支持线性 HEX8 和 TET4，可共用姿态或独立运动。文件格式、角度、旋转中心和采样间隔同三维 IBM。需要一个始终处于公共外流场的种子点。动网格以 `--level` 为壁面与 Top 的目标层级，暂不叠加静态额外层级、局部区域或壁距。壁面与 Top 仍同格时需提高层级。

参见[设备接口、缓存校验与翼型对照](docs/overset-motion-3d.md)。

## 提取等值面

先运行上面的三维 IBM 示例生成含 `wall_distance` 的 `results/cube.dat`。以下命令分别提取零等值面和距离为 0.1 的偏移面。

```bash
./build/arbormesh_iso results/cube.dat results/zero.stl --iso 0
./build/arbormesh_iso results/cube.dat results/offset.vtu --variable wall_distance --iso 0.1
```

`arbormesh_iso 输入.dat 输出.stl或.vtu [--iso 数值] [--variable 点变量名]` 在 GPU 上从 Tecplot ASCII 文件的首个三维 `FEBRICK` 区域提取三角面。默认变量为 `wall_distance`，默认等值为 0。多区数据只读取一个区域。输出格式由扩展名决定。若等值面为空，请检查点变量名称和取值范围。

## Foundation 导出

网格生成、GPU 访问和默认的高速二进制 VTU 输出均不依赖 DMH。仅需要这些功能时，直接使用 `arbormesh3d` 即可。配置时加 `-DARBORMESH_ENABLE_DMH=OFF` 可明确禁用 SDK 检测。

在普通三维命令上追加 `--dmh-out results/native` 和种子点，可复用同一次网格生成，额外写入 `results/native/mesh.dmh`，跳过 Foundation ASCII 文件。动网格只在选定的导出帧额外写入 `results/native/frame_N/mesh.dmh`。请使用独立的新目录或空目录。OverSet 的 `--repair-overlap` 只修改 DMH 输出副本，不改变普通 VTU。

### 构建 SDK 版本

Foundation SDK 单独提供。将 `dmx_mesh_api.h` 和 `libDmxMeshAPI.so` 放入同一目录，运行以下命令时，将 `/path/to/sdk` 替换为该目录的绝对路径。CMake 也会自动检测 `third_party/dmxMeshAPI/`。导出使用 API 版本 9356。

```bash
cmake -S . -B build-sdk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDMX_MESH_API_DIR=/path/to/sdk
cmake --build build-sdk -j 4
./build-sdk/arbormesh3d --help
./build-sdk/arbormesh_dmh_dat --help
```

部署 DMH 功能时将同一构建的 `libarbormesh_foundation.so` 放在程序旁，并确保可找到 `libDmxMeshAPI.so`。主程序仅在显式请求 Foundation 输出时加载此模块。独立的 `arbormesh_dmh_dat` 工具仍需要这些库。

### 生成 DMH

三维 IBM 和 OverSet 共用 `arbormesh3d --dmh`。每次指定新的或空的输出目录。只需要 ASCII VTU 文件时，将 `--dmh` 替换成 `--foundation-vtu`。两种模式都要求 `--seed`，与 `--parts`、`--slice`、`--wall-distance`、`--dat`、`--iso` 互斥。中轴点 VTP 需保存到输出目录之外。

**IBM**

```bash
./build-sdk/arbormesh3d --surface examples/wall.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8 \
  --dmh --out results/ibm-dmh
```

**Full OverSet**

```bash
./build-sdk/arbormesh3d --surface examples/wall.vtu \
  --near-wall examples/near-wall.vtu --near-wall-top examples/top.vtu \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8 \
  --co-resident-extra-level 2 --dmh --out results/overset-dmh
```

输出包括 `mesh.dmh`、`FluidZone.vtu`、计算域六个边界和物面。IBM 另有 `CutZone.vtu`、`SolidZone.vtu`。OverSet 另有 Top。OverSet 的流体区域编号为 1，外边界编号为 1–6，物面编号从 7 开始。近壁体网格的外露面角点需与输入物面或 Top 匹配。

Full OverSet 自动处理混合面。查看 `--dmh` 日志的 `mixed faces` 了解数量。若出现 `missing near-wall donor for mixed quadrant`，请检查该处 Top 和近壁网格的覆盖范围。

对于翘曲的 VTU Top 四边形，请保留原始 `VTK_QUAD`。详见[车身算例与适用范围](docs/overset-clearance.md)。

**重叠连接超限时**，程序报告关联超过 128 个接收面的供体数量和峰值，并停止发布。若超限来自纯 HEX8 近壁块，可在上述 OverSet 命令追加 `--repair-overlap`。每一轮对受影响的整块做 2×2×2 细分，块内单元数增至 8 倍，随后重建连接并复查。修复只作用于输出副本。若峰值停止下降、超限块含其他单元类型或背景供体超限，请调整对应的输入网格或背景分辨率。

**局部修复**适用于少量 HEX8 供体超限、下游支持近壁六面体非共形连接的情况。使用 `--repair-overlap-local` 只细分一次。它与 `--repair-overlap` 互斥。若一次仍不足以消除超限，会停止发布本次 DMH。示例会把 26 个近壁单元中的 1 个拆成 8 个，结果共 33 个近壁单元。

```bash
./build-sdk/arbormesh3d --overset-config examples/blocks.json \
  --domain -3 -2 -2 3 2 2 --root 1 1 1 --level 5 --seed -2.8 1.8 1.8 \
  --box .8 -.35 -.35 .9 .35 .35 5 surface \
  --dmh --repair-overlap-local --out results/overset-local
```

`--dmh` 输出目录内的 `FluidZone.vtu` 对应修复后的网格。使用 `--dmh-out` 时，普通 VTU 和 `--donors` 的 CSV 仍对应原始网格，不能与修复后的 DMH 混用编号。请配套更新 `arbormesh3d` 和 `libarbormesh_foundation.so`。[验证范围和限制](docs/overset-clearance.md#局部-hex8-修复)

### 写出求解点壁距

```bash
./build-sdk/arbormesh_dmh_dat results/overset-dmh/mesh.dmh \
  examples/wall.vtu results/overset.dmh.dat --order 3
```

`arbormesh_dmh_dat` 按 DMH 中的单元顺序在求解点计算绝对壁距，写入原生数据的 `WALL_DISTANCE` 字段，六个主变量初始化为零。第二个位置参数接受 STL 或 VTU 物面，输出路径须为新文件。

| DMH 单元 | `--order` 支持值 |
|---|---|
| 背景长方体、HEX8、HEX27 | 1、3、4、7 |
| 含 TET4 的 OverSet 网格 | 1 |
| 含 TET10 的网格 | SDK 9356 的原生壁距导出暂不支持 |

原生 `.dmh.dat` 供 Foundation 使用。要运行 `arbormesh_iso`，请用 `arbormesh3d --dat --wall-distance` 生成 Tecplot ASCII 文件。

## 运行测试

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

将上面的 `build` 换成已配置 SDK 的 `build-sdk`，即可同时检查 DMH 拓扑、供体上限及原生 DAT 回读。
