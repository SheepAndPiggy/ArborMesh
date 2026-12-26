# 三维逐顶点运动

使用 `--deform frames.txt` 给每个物体指定任意采样时刻的壁面形状。可以只用顶点轨迹，也可以叠加 `--motion` 或 `--body-motion`。每一帧先在物体参考坐标系设置顶点，再应用本帧转动和平移。仅用 `--deform` 时坐标就是世界坐标。保持原始顶点次序和面连接，不改变几何拓扑。

## 清单和数据

每行按输入物体次序填写时间和文件名。时间为严格递增的有限实数，不要求等间距。路径相对清单文件，空格路径可用双引号。支持空行和 `#` 注释。叠加刚体运动文件时两个时间列必须逐行相同。

```text
# time     body1             body2
0          -                 -
0.08       left_1.disp       "right 1.xyz"
0.19       left_2.vtu        right_2.disp
0.50       -                 -
```

- `-` 使用原始物面。
- `.xyz` 每行一个顶点的绝对坐标 `x y z`，不含行号或表头。
- `.disp` 每行写 `dx dy dz`，均相对初始形状。不能把前后帧的差值直接作为位移。
- `.vtu` 为当前物面，程序会检查顶点数和读取后的三角面连接及顺序。

命令行先扫描各帧确定覆盖范围，然后按帧读取，不在内存中保存整段顶点序列。可用 `--export-every N` 控制保存频率。未保存的帧仍正常更新。程序拒绝越界、非有限顶点和退化三角形。调用方应保证输入物面封闭、拓扑一致、无自交并且运动时不互相穿透。程序只计算给定时刻，不保证采样点之间的连续碰撞检测。

输出索引 `motion.pvd` 在每次保存时更新。若后续某帧几何检查失败，已导出的有效帧仍可读取，失败帧不会加入索引。运行错误包含从 0 开始的帧号和轨迹时间。

## 双翼示例

```bash
python3 -B examples/flexible_wings.py flex
./build/arbormesh3d --surface flex/wing.vtu --surface flex/wing.vtu \
  --deform flex/deform.txt --body-motion flex/rigid.txt \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --seed -.9 -.9 -.9 \
  --level 5 --cut-layers 2 --adaptive-motion --feature-size --gradation 1.5 \
  --export-every 4 --out flex/frames
```

在 ParaView 中打开 `flex/frames/motion.pvd`。查看 `zone=1` 的 CUT 层和 `target_size` 尺寸场。去掉 `--adaptive-motion` 会固定背景拓扑。

## 用模态和权重描述长轨迹

如果每一帧能表示成几组固定位移的线性组合，在 `--deform` 清单的开头为每组位移写一行 `@mode`。每行仍按物体顺序提供 `.disp` 文件，用 `-` 表示当前物体不参与这个模态。随后的每一行是时间和每个模态的权重，列顺序与声明顺序一致。权重可以为负数。一个清单只使用一种格式。

```text
# first wing bends, second wing twists, both change camber
@mode bend.disp    -
@mode -            twist.disp
@mode camber.disp  camber.disp
0.00  0     0     0
0.12  0.35 -0.8   0.1
0.30  1     0.25 -0.4
0.65  0     0     0
```

每个顶点的局部位置为参考位置加上位移场的加权和。输入点数、排列和单位与参考物面一致。CPU 用相同的双精度运算计算运动包围范围。随后只上传一次参考位置和有效位移场，逐帧上传权重，在 GPU 上组合出当前顶点。每个物体只存储其实际参与的模态。每帧的权重传输量为模态总数乘 8 字节，另有刚体姿态和网格控制数据。

可直接在本页的两个示例生成命令后加 `--modes`，再使用对应的网格命令。以下命令生成三个基本位移场和两片翼的六条独立权重曲线。

```bash
python3 -B examples/flexible_wings.py flex --modes
python3 -B examples/flexible_wings.py flex-ov --overset --modes
```

如需逐点独立指定运动，使用前面的逐帧坐标或位移文件。输入相同的权重函数，但按不同顺序计算位移时，浮点舍入可能不同。对照时使用相同顺序的双精度乘加，先累加位移，再加参考位置。

## C++ 调用

`octree::VertexFrame3D` 按顶点顺序接收双精度绝对坐标、可选刚体姿态和数据位置。每个物体一项。主机输入默认 `VertexMemory::Host`，GPU 输入设置为 `VertexMemory::Device`。调用前保证输入已就绪，在调用完成前保持缓冲区有效。下例直接以设备指针更新一个物面。

```cpp
#include "DeviceMesh3D.hpp"

void step(octree::IbmMotion3D& motion, const mesh::Vec3d* points, std::size_t count) {
    const octree::VertexFrame3D frame{{points,count},{},octree::VertexMemory::Device};
    motion.updateVertices({&frame,1});
    const auto view = motion.deviceMesh();
    // Launch a CUDA consumer on the default stream before the next update.
}
```

每帧在 GPU 上更新原有 LBVH，并按当前形状计算局部分区窗口。启用尺寸场后，逐物体检查形状是否变化，仅为发生变化的物面重新计算曲率与边邻接。变形可改变自身中轴，不能固定自身切点。上一帧候选需要在当前三角面上重新验证，再用其半径限制搜索范围。

同一条轨迹可以包含变形段和保持形状的区间。对至多 16 个物体，连续两次更新的局部顶点完全未变时，为该物体单独建立自身切点缓存。即使局部形状保持不变，刚体姿态仍可独立变化，其他物体仍参与窄隙竞争。任一顶点改变即释放该物体的缓存。不超过一次的重复帧不会触发建缓存。超过 16 个物体的变形序列继续使用逐帧候选复核。对较短的停留区间，建缓存的开销可能超过后续节省的时间。

每次调用更新后重新取得视图。刚体姿态在参数校验阶段被拒绝时，原有完整网格仍可读取。逐顶点更新改写几何后发生的错误会令当前视图失效，下一次成功更新后可以继续读取。不要保留跨帧设备指针。

## OverSet 近壁网格

```bash
python3 -B examples/flexible_wings.py flex-ov --overset
./build/arbormesh3d \
  --overset-block flex-ov/wall.vtu flex-ov/volume.vtu flex-ov/top.vtu \
  --overset-block flex-ov/wall.vtu flex-ov/volume.vtu flex-ov/top.vtu \
  --deform flex-ov/deform.txt --body-motion flex-ov/rigid.txt \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --seed -.9 -.9 -.9 \
  --level 5 --cut-layers 2 --adaptive-motion --feature-size --gradation 1.5 \
  --donors --export-every 4 --out flex-ov/frames
```

C++ 调用 `overset::Motion3D::updateVertices(frames,connect)`。输入与 IBM 相同，只指定物面顶点。每块仍须提供原始物面、线性 HEX8 或 TET4 体网格、显式 Top。参考物面被引用的顶点和体网格的壁面节点必须具有相同的坐标，编号可以不同。重复的节点在块内焊接，变形后仍须重合。不同块之间不会焊接。依赖不同采样位置的壁面与体网格仍可走原先的刚体路径。Top 在物体局部坐标系固定，可以叠加刚体运动。若要平移整个近壁块，请用刚体姿态，避免单独推动壁面越过 Top。

程序只在首次变形时建立参考边图。壁面为给定位移，Top 位移为零，内部点 i 的三分量位移满足 `sum_j w_ij (u_i - u_j) = 0`，权重为参考边长平方的倒数。一条边只计一次。GPU 使用对角预条件共轭梯度，结束时从最终坐标增量重新计算残差。相对残差采用对角逆加权的二范数，允许上限为 1e-9。若迭代超过 8192 次、系统退化或无法确认单元有效，会报告错误。可读取 `MotionView::displacementIterations` 和 `displacementResidual`。该过程仅传播网格位移。

参考边图固定时，方程的系数矩阵不随姿态改变。程序在 GPU 上最多保留四组独立的右端项与位移解，额外存储上限为 64 MiB。每帧对右端项做两次加权正交投影，只迭代求剩余分量。即使预测完全命中，仍会重新代入原方程验收。投影失败时清空历史并从零重算。历史空间不足时仍可处理任意新位移，只是需要更多迭代。投影方法参考 [Austin、Chalmers 与 Warburton 对重复求解的研究](https://faculty.nps.edu/aaustin/pubs/ACW2021.pdf)。

每步重新生成近壁体的包围盒，验证单元并更新 LBVH。四面体验证有向体积。六面体先用三组有向边的行列式给出充分条件，无法确定时在参考立方体上计算三元二次张量积 Bernstein 系数界，即行列式在三个方向上的次数分别不超过 2。使用 27 点采样和张量换基，最多细分三层。位置不确定或接近奇异时保守拒绝。即便不请求供体或 DMH，这些检查也会执行。正雅可比只保证局部映射，不排除互相穿透和全局自交。

对以上 OverSet 示例，可用 NumPy 独立检查保存帧的壁面位置、Top、内部点离散方程与六面体 27 点雅可比。传入 `--baseline 另一输出目录` 可同时逐帧对比顶点、单元属性和供体记录。

```bash
python3 -B tests/check_flexible_wings.py flex-ov flex-ov/frames
```

方法参考 [Johnen、Weill 与 Remacle 的 HEX8 有效性检验](https://arxiv.org/abs/1706.01613)和 [OpenFOAM 的网格位移扩散说明](https://doc.openfoam.com/2312/tools/pre-processing/mesh/generation/snappyhexmesh/layers/)。本实现使用参考边图和直接的 27 点换基。
