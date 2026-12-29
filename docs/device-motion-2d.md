# 二维动网格的 GPU 原生访问

可选的 [FlowField2D](flow-field-2d.md) 可用于跨步保存和转移单元平均值。以下原有网格基准未启用该模块。

[DeviceMesh2D](../include/DeviceMesh2D.hpp) 是借用的只读 CUDA 视图，适用于 [AdaptiveMotion2D](../include/AdaptiveMotion2D.hpp) 和 [FixedMotion2D](../include/FixedMotion2D.hpp)。两者都支持 IBM 和显式 Top 的 OverSet。当前接口面向单 GPU、二维刚体运动，多块共享姿态。

## 从 CUDA 核函数消费当帧网格

```cpp
#include "AdaptiveMotion2D.hpp"

__global__ void sample(mesh2d::DeviceMesh2D frame, double* values) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frame.linkCount) return;
    const auto s = frame.links[i];
    const auto donor = frame.quad(s.donor);
    double value = 0;
    for (unsigned k=0; k<4; ++k) {
        // 用线性场演示插值。实际接入时改为读取求解器中的节点值。
        value += s.weight(k) * (donor[k].x + 2 * donor[k].y);
    }
    values[i] = value;
}

void advance(mesh2d::AdaptiveMotion2D& motion, const mesh2d::Pose2D& pose,
             gpu::DeviceArray<double>& values, bool save) {
    auto view = motion.updateDevice(pose);
    if (view.linkCount) {
        values.resizeDiscard(view.linkCount);
        sample<<<(view.linkCount+127)/128,128>>>(view,values.data());
        gpu::check(cudaGetLastError(),"sample donor field");
        gpu::check(cudaStreamSynchronize(nullptr),"finish example consumer");
    }
    if (save) {
        const auto& host = motion.download();
        host.mesh.writeVtu("snapshot.vtu");
        if (view.linkCount) host.writeLinks("snapshot_links.csv");
    }
}
```

- 通过 `updateDevice(pose)` 推进一步，返回时网格已可读。后续可以用 `deviceView()` 取同一帧。仅可在主机读取视图中的计数和其他标量，含设备指针的数组及访问函数须在 CUDA 设备上使用。不要释放视图指针。下一次更新、对象移动或销毁前，调用方须保证消费任务已结束，特别是使用其他流时。
- `download()` 只展开当前帧，同一帧重复调用直接返回缓存。没有成功的设备更新或更新失败后不能下载。跳帧后恢复的前帧编号、变化统计均相对紧邻的上一次成功更新。主机 `layout()`、`stats()` 等不会随未下载的设备帧刷新。只用原有 `update()` 时仍每帧取回主机结果。固定背景保留原先的纯主机调用入口，须先调用 `updateDevice` 才能取得设备视图。
- 自适应更新仅回读容量、计数与验证状态。参考几何与近壁索引在首次使用时上传，位姿通过核函数参数传入。固定背景保留一次性初始化主机布局。分区、面邻接、前帧映射、近壁角点和插值关系均由设备缓冲区持有。接口仍有主机调度与同步，不能将设备驻留解读为完全无 CPU 开销。

## 索引与拓扑

- `leaves.count` 是未挖洞的背景叶数。`leaves.codes`、`leaves.levels`、`leaves.flags`、`zones`、`previous` 都按完整叶号访问。分区为 0 外流、1 CUT 或 Top、2 几何或孔洞。`previous[i]` 是上一帧同位置同层级的完整叶号；首帧或没有匹配时为 UINT32_MAX。
- `neighbor(i,dir,high)` 返回完整叶号。方向依次为 x−、x+、y−、y+，物理域边界返回自身。相邻侧更细时分别以 false 和 true 取得低、高切向半边的邻居。[平移周期边](2d-meshing.md#平移周期边)使用 `shift(i,dir)` 区分自配对与物理边。
- `cellCount()` 是输出网格单元数。前 `backgroundCount` 个是背景，余下为近壁单元。`cellId(leaf)` 返回当前输出编号，自适应 OverSet 已挖除的叶子返回 UINT32_MAX。`leafId(background)` 做反向映射。固定 OverSet 保留隐藏单元，可用 `masked(cell)` 识别。IBM 则直接检查 `zones`。
- `quad(cell)` 依 VTU 局部顺序返回四个角点，背景由 Morton 码解析，不需要另建全域浮点顶点表。`nodeKey(cell,k)` 标识共享角点，不能作为连续点号。近壁单元按 `cell-backgroundCount` 访问，`adjacent` 为近壁数组内的局部编号，在物面及 Top 处取 UINT32_MAX。
- `links[i]` 提供接收单元、局部边、供体、物体编号、覆盖参数区间和中点的双线性坐标。接收与供体均按当前输出单元编号访问，`weight(k)` 返回对应角点权重。调用方仍需处理物理量插值、守恒要求与新生流体初始化。这里的验证只覆盖几何和网格连接。

## 按需导出

沿用 [俯仰算例](../README.md#二维固定背景动网格) 的输入文件。指定 `--export-every 8` 后，所有姿态仍完成网格更新和供体验证，只下载并写出第 0、8、16 等帧及最后一帧。输出目录需为空或不存在。去掉该选项保持原来的逐帧导出。命令行仍支持壁距与 Tecplot，二者只在需要写出时计算或生成。

```bash
python3 examples/pitch2d.py pitch --steps 64
./build/arbormesh2d --overset-block pitch/layers.xy \
  --domain -1.5 -1.5 2.5 1.5 --root .25 .25 --level 7 --seed -1 1 \
  --motion pitch/poses.txt --pivot .25 0 --cut-layers 2 --adaptive-motion \
  --export-every 8 --out pitch/sparse
```

打开 `pitch/sparse/motion.pvd` 即可查看原始时刻的 9 帧。使用 `--geometry pitch/wall.xy` 替代近壁块可切换至 IBM，去掉 `--adaptive-motion` 可切换至固定背景。`steps.csv` 只记录导出帧，其中的变化量以真实前一步为基准，不能按导出行求整个周期的耗时。非导出帧仍保留连通域复核与缓存更新。

## 测量口径

基线为 `7685c60`。对照使用单张 RTX 5070 Ti、CUDA 13.4、Release。单位弦长闭尾缘 NACA 0012 绕四分之一弦长做 ±10° 正弦俯仰，256 个物面点，OverSet 近壁块有 7 层。根宽 0.25，CUT 层数 2，种子 (-1,1)，域 [-1.5,2.5] × [-1.5,1.5]，公共包络 [-0.15,1.15] × [-0.34,0.34]。固定背景预加密按此包络进行，实际命令行会按输入轨迹收紧包络。

每次先预热一周期。L7 测量 5 周期，L8 测量 3 周期，每周期 65 帧。单步中位数及 P95 不含首帧。周期时间含构造、初始化和首帧，取多轮中位数。接口返回前完成设备更新。旧版 update 返回主机网格，设备路径返回 CUDA 视图。每 8 步下载的测试也含首尾帧的主机组装。所有计时均不含磁盘读写、壁距、流场计算及独立验证。性能提升反映了省去下载和主机组装的收益。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j 8
ctest --test-dir build --output-on-failure
python3 examples/pitch2d.py pitch --steps 64
./build/device_motion2d_test pitch 7
./build/adaptive_motion_profile ibm 7 5 device
./build/adaptive_motion_profile ov 7 5 stride=8
./build/adaptive_motion_profile ov 7 5 fixed device
nsys profile --export=sqlite --sample=none --cpuctxsw=none --trace=cuda \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o native-ov \
  ./build/adaptive_motion_profile ov 7 1 device trace
```

[测试入口](../tests/AdaptiveMotionProfile.cpp) 不加 fixed 时运行局部自适应；不加 device 和 stride 时使用每帧返回主机网格的兼容接口。Nsight Systems 单独采集 64 个非初始步，按 SQLite 表 CUPTI_ACTIVITY_KIND_MEMCPY 中 copyKind 1、2 分别汇总字节数与次数再除以 64。此口径排除内核参数、设备内拷贝和初始化，不表示物理总线零流量。
## 结果

GPU 版本 [86d18ed](https://github.com/SheepAndPiggy/ArborMesh/commit/86d18ed)。未改动调用方式时，原有 update 仍每步返回主机网格。以下将三种新版用法分别与基线对比。速度以单步中位数计算。

|布局与方法|层级|旧版 (ms)|每帧下载 (ms)|仅设备更新 (ms)|设备更新加速比|
|---|---|---:|---:|---:|---:|
|自适应 IBM|L7|0.2403|0.2394|0.1069|2.25×|
|自适应 OverSet|L7|0.4439|0.4498|0.2781|1.60×|
|自适应 IBM|L8|0.4444|0.4371|0.1247|3.56×|
|自适应 OverSet|L8|0.6767|0.6749|0.3517|1.92×|
|固定 IBM|L7|0.1173|0.1210|0.0750|1.56×|
|固定 OverSet|L7|0.6344|0.6348|0.2672|2.37×|
|固定 IBM|L8|0.3852|0.3907|0.2349|1.64×|
|固定 OverSet|L8|1.4318|1.4232|0.4514|3.17×|

L7 非初始步每步平均显式传输量如下。固定背景基线中每步上传了 24,576 B 界面线段，其余均为回传。所有设备更新和按需导出组在采集期间均未发生显式 H2D 拷贝。表内设备更新仍有少量 D2H 控制信息，包含叶数、容量和验证状态。自适应 IBM 每步读 1 次，OverSet 每步读 4 次。实际次数可能随容量重试或 CUT 层数变化。

|方法|旧版 (B)|每 8 步下载 (B)|仅设备更新 (B)|旧版周期 (ms)|每 8 步下载周期 (ms)|仅设备更新周期 (ms)|
|---|---:|---:|---:|---:|---:|---:|
|自适应 IBM|4,684.4|1,178.8|8|15.73|8.32|7.04|
|自适应 OverSet|65,264.2|9,000.6|64|29.16|20.17|18.55|
|固定 IBM|88,992|16,108|4|13.13|11.08|10.34|
|固定 OverSet|88,992|23,535|60|46.87|24.49|23.20|

L7 自适应 IBM 和 OverSet 平均分别输出 4,676 和 5,542 个单元。每种模式的逐帧数量和连接数均与基线一致。L7 全帧对照中，399 个静态与动态结果文件逐字节一致，54 个按需导出的 VTU 和插值 CSV 与旧版对应帧逐字节一致。按需生成的 PVD 另核对了帧号与时间。文件比较不含计时日志。

[CUDA 消费端测试](../tests/DeviceMotion2DTest.cu) 在主机导出前读取设备数据，检查四种组合的单元几何、邻接、分区、前帧索引、双向插值与跳帧下载。L7 和 L8 完整周期通过。L6 短周期的 Compute Sanitizer memcheck、initcheck、synccheck 均为零错误。测量反映网格接口性能，未测试 CFD 求解器耦合后的通量守恒及整步耗时。
