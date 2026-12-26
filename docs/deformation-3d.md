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
