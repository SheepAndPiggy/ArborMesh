# 三维 IBM 固定背景

[命令行和输入格式](../README.md#三维-ibm-固定背景动网格)适用于一个刚体或一起运动的多个闭合物面。程序读取的是离散时刻的绝对姿态。相邻帧之间不会自动补采样。旋转、平移和回到初始位置均从参考物面计算。

## GPU 接口

```cpp
#include "FixedMotion3D.hpp"
#include "OcTreeVtuWriter.hpp"

void run(const mesh::Geometry& wall, const std::vector<octree::Pose3D>& poses) {
    const octree::MotionGrid3D cfg{
        {{-1,-1,-1}, {2,1,1}}, {.5,.5,.5}, {-.9,-.9,-.9}, 7,
        octree::motionEnvelope(wall, poses), 2};
    octree::FixedMotion3D motion(cfg, wall);
    for (const auto& pose : poses) {
        const octree::OcTreeDeviceView view = motion.updateDevice(pose);
        // Consume view.codes, view.levels, view.flags and view.zones on CUDA.
    }
    octree::writeVtu("last.vtu", motion.tree());
}
```

`Pose3D` 依次为中心、轴向、弧度、平移。命令行文件使用角度。已知运动范围时可直接给出世界坐标包围盒，省去初始扫描。包围盒必须严格位于计算域内部，姿态越界、轴长为零或种子单元被切到会报错。种子应始终留在目标流体区域。

- 初始化只构建一次背景八叉树和物面 LBVH。按各轴实际步长将运动包围盒向外扩展指定的 CUT 层数再加一层，体加密至指定层级后做平衡。缓存每个叶单元六个方向的邻居索引和 LBVH 父节点。
- 每帧在 GPU 上变换原始三角形，自下而上更新包围盒，再测试背景单元与物面相交。重新检查整个背景的面连通性，以处理运动中通道开闭引起的远处分区变化。没有动态细化、粗化或流场转移。
- `view` 借用对象的显存，Morton 码、层级和编号固定。每次更新后重新取得视图。以 `flags[i] & octree::LeafSurface` 判断 CUT，`zones[i]` 为流体 0、CUT 1、封闭区域 2。更新走默认 CUDA 流，跨流访问时须同步，调用下一帧前完成当前帧的读取。
- 正常更新仅回读越界、种子和连通收敛检查所需标量。调用 `motion.tree().download()` 或导出时才回读网格。预留的细网格覆盖整个包围盒，长距离平移、旋翼大范围扫掠可能占用较多显存。

## 俯仰对照

启用 BUILD_TESTING 后可从仓库根目录运行以下命令。最后两个参数分别为最大层级和重复次数。

```bash
python3 examples/pitch3d.py pitch3d
cmake --build build --target pitch3d
./build/pitch3d pitch3d/wing.vtu pitch3d/poses.txt 6 3 > pitch3d/L6.csv
./build/pitch3d pitch3d/wing.vtu pitch3d/poses.txt 7 3 > pitch3d/L7.csv
```

测试机为 RTX 5070 Ti，CUDA 13.4，Release。有限翼弦长 1、展长 0.8、4,352 个三角面，含翼尖端盖。绕四分之一弦长俯仰 ±10°，一个周期含首尾共 65 帧。根步长 0.5，CUT 邻域两层。每个层级预热后测 3 个周期。表中耗时为每帧同步墙钟的中位数及 P95，加速比按中位数计算。

|层级|固定更新 ms|逐帧重建 ms|加速比|固定叶单元|重建叶单元范围|CUT 范围|
|---|---:|---:|---:|---:|---:|---:|
|L6|0.663 / 0.770|5.135 / 7.861|7.75×|114,280|46,072–48,452|7,746–8,378|
|L7|1.495 / 1.648|9.287 / 10.847|6.21×|644,656|196,656–201,976|31,718–33,896|

固定更新包含变换、包围盒更新、相交判定和分区。重建从内存中的参考物面出发，逐帧变换顶点、重建 LBVH 和基础网格，运行静态表面加密、平衡、CUT 层加密和含统计的分区。两者均不计文件读写和验证下载。预热环境下固定背景一次性准备耗时约 2.83 / 4.05 ms，已含姿态范围扫描。L7 每周期平均更新 96.7 ms，重建 609.5 ms。另一次命令行运行的 L7 更新用时 97.1 ms，写出 9 帧 VTU 用时 5.02 s，输出频率显著影响端到端时间。

逐帧比较两套八叉树相交的 Morton 区间，要求每个重叠区间的分区和 CUT 标志一致，每个 CUT 叶的 Morton 码、层级也一致。390 次对照均通过，固定布局保持不变，周期首尾分区一致。另用 VTK 读取 9 帧 L7 结果，核对了坐标、连接和 CUT 统计。两种方法在非 CUT 区域的网格密度不同，L7 固定叶数约为重建中位数的 3.23 倍。这些数据只衡量网格更新。
