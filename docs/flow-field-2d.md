# 二维动网格的 GPU 流场转移

[FlowField2D](../include/FlowField2D.hpp) 适用于固定或自适应 IBM 与 OverSet。输入为任意分量数的双精度有限体积单元平均量。压缩流建议存储密度、两个方向的动量密度和总能量密度，速度和压力应由求解器根据守恒量恢复。

## 接入现有 CUDA 时间步

```cpp
#include "AdaptiveMotion2D.hpp"
#include "FlowField2D.hpp"

void march(mesh2d::AdaptiveMotion2D& grid,
           const std::vector<mesh2d::Pose2D>& poses) {
    mesh2d::FlowField2D field({1.0,0.3,0.0,3.0});
    for (std::size_t i=0; i<poses.size(); ++i) {
        const auto mesh = grid.updateDevice(poses[i]);
        auto flow = i ? field.transfer(mesh) : field.initialize(mesh);
        // 在默认流启动求解器核函数，将 mesh 和 flow 按值传入。
        // 例如在设备端通过 flow(0,cell) 读写密度。
        if (i%8==0) {
            const auto& snapshot = grid.download();
            const auto values = field.download();
            // snapshot.mesh 和 values 采用同帧的输出单元顺序。
        }
    }
}
```

- 固定背景直接将参数类型改为 `FixedMotion2D`。每个运动实例配一个字段对象。首次 initialize 将活动单元写为给定远场值，失活槽位清零。求解器可在显存中写入任意初场，下一次 transfer 使用最近一次写入的状态。
- 同一对象按时间顺序逐帧调用 transfer，允许跳过导出。背景根布局、块数量、近壁连接和块内编号必须保持不变。接口拒绝根布局、压缩方式或近壁数量改变，但不会判断相同数量的单元是否被外部重新排序。更换模型须重新初始化。
- `field.view()` 返回可写设备视图，`flow(k,i)` 对应 `values[k*cells+i]`。新一帧切换显存缓冲区，必须重新取视图。内核异步使用默认 CUDA 流；在其他流中读写须自行用事件或同步建立依赖，在更新网格前完成所有旧视图的访问。
- `flowActive(mesh,i)` 接受输出单元编号。IBM 中 FLUID 和 CUT 为活动单元。固定 OverSet 的隐藏孔洞不参与计算，自适应 OverSet 已压缩掉这些单元。近壁单元按刚体块内编号携带原有分量，不旋转动量；假定分量按惯性坐标存储。
- `flow.changes[leaf]` 和 `flow.integralChange(k,leaf)` 使用**挖洞前完整叶号**。前者包含新露出和被覆盖的面积分数，以及来源位标志。Kept、Prolonged、Restricted 对应 1、2、4，旧背景、旧近壁和远场初始化分别为 8、16、32。部分重叠的粗单元可同时有多种来源。后者是有符号的新增或移除积分，已乘面积。初始化帧两者均清零。

## 映射与守恒范围

[GPU 内核](../src/2D/FlowField2D.cu) 保留上帧的 Morton 码、层级、邻居、有效单元编号和近壁几何快照。前帧指针失效后也能在显存内完成转移。空间位置和层级相同的活动单元直接复制。其他单元利用同一根布局的四叉树嵌套性，定位所有重叠子区域，支持一次跨越多个层级。

设旧单元的平均量为 $q_i$、面积质心为 $c_i$，交叠区的质心为 $c_{ij}$。新单元的平均量按各交叠区面积累加：

$$
q'_j = \frac{1}{A'_j}\left[\sum_{i\;\mathrm{active}} A_{ij}
(q_i+g_i\cdot(c_{ij}-c_i))+\sum_{i\;\mathrm{inactive}}A_{ij}q^{\mathrm{fresh}}_{ij}\right].
$$

粗化时完整旧叶的梯度项为零，得到面积加权限制。细分时所有子单元共享同一父梯度，因此各子单元梯度项的面积积分之和为零。可在构造字段时指定重构方式。

|重构|行为|
|---|---|
|`Reconstruction::Constant`|分片常量，便于对照|
|`Reconstruction::Linear`|按面邻居做带距离权重的最小二乘线性重构，秩不足降为常量|
|`Reconstruction::LimitedLinear`|默认。对每个分量用统一的父单元限幅因子，避免独立裁切子单元引起积分漂移。新露出位置也限制在供体与邻居的取值范围内|

新露出区域先检查上一步近壁凸四边形对该区域质心的包含关系，再检查距离不超过八个局部单元对角线的旧活动 CUT 或 Top。没有局部支持时采用用户给定远场值。该半径是工程选择；大位移、薄缝或多个相邻物体应监视来源和外推误差。此步骤使用旧单元平均值，区别于当前网格接收边上的节点插值。

对每个守恒分量检查 $I_{new}-I_{old}-I_{fresh}+I_{covered}$。纯细分和合并没有源项。运动改变活动区域时原始积分允许变化，程序不做全域均摊补偿。IBM 对 CUT 使用整单元面积，OverSet 分别统计保留背景与近壁块，重叠处可能重复计量。这里验证离散场量的转移收支，尚未处理真实切割体积分数、重叠区域物理积分去重、扫掠通量、Euler 方程正性或求解器时间推进。

## 复现实验

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j 8
ctest --test-dir build --output-on-failure
python3 examples/pitch2d.py pitch --steps 64
./build/pitch_flow2d pitch 7 5 samples
./build/pitch_flow2d pitch 7 5 fixed
python3 tests/flow2d.py pitch/samples
python3 examples/pitch2d.py high --steps 64
./build/pitch_flow2d high 8 3
./build/pitch_flow2d high 8 3 fixed
```

[测试程序](../tests/PitchFlow2D.cu) 使用闭尾缘 NACA 0012，弦长 1，四分之一弦长处俯仰 ±10°，每周期 64 步。根步长 0.25，CUT 层数 2。每个目录下的 flow_times.csv、flow_errors.csv 为局部自适应数据，fixed_times.csv、fixed_errors.csv 为固定背景。重新运行相同模式会覆盖测试 CSV。可在 ParaView 打开 samples 下的 *_flow.vtu，按 fresh 查看新露出面积分数，按 source_mask 检查来源。查看 energy_error 前先提取 error_valid=1 的背景活动区。文件中是制造场经连续转移后的值，未求解气动力。

### 精度和收支

采用 $\rho=1$、$\rho u=0.3+0.1x-0.12y$、$\rho v=0.7-0.15x+0.05y$、$\rho E=3+0.15(x^2+y^2)+0.025xy$。GPU 用三角形中点求积设置初值，CPU 用矩形解析面积矩复核活动背景。每步重置解析场以分离单步误差，另用 chain 模式仅初始化一次。近壁块按物质编号逐值比对。非活动槽位刻意写入 NaN 以检查无效来源泄漏。

|L7 自适应误差|IBM|OverSet|
|---|---:|---:|
|线性模式，仿射分量单步最大绝对误差|4.44e-16|2.89e-16|
|限幅模式，仿射分量单步最大绝对误差|1.72e-3|1.67e-3|
|常量重构，二次能量场单步平均 L1|2.38e-5|1.40e-5|
|线性重构，同一指标|2.70e-7|1.18e-7|
|默认限幅，同一指标|3.06e-7|1.80e-7|
|默认限幅，新露出区域按面积加权平均绝对误差|1.00e-4|1.73e-4|
|连续转移 64 步后的背景能量 L1|1.57e-5|2.23e-5|

单步 L1 先按活动背景面积归一化，再对 64 步取平均。单周期分别累计 13,040 和 18,222 个新露出单元事件，均未使用远场兜底。无梯度限制时仿射场能精确复现；限幅在极值与单侧外推处会降低精度。L8 的默认限幅能量误差为 3.02e-7 和 2.06e-7，未观察到两者都随最高层级单调下降。最高层级只约束局部网格，不能据此推断全局收敛阶。

所有 L7、L8 的固定及自适应测试中，常量密度最大误差为 0。用 CPU 长双精度按新旧 Morton 公共父单元分组，局部积分收支残差除以该组新旧活动面积的较大值后，最大为 1.34e-15 以内。全域收支残差除以旧场绝对值积分，最大为 1.37e-17 以内。L7 自适应连续转移一周后的原始总能量积分变化分别为 −2.01e-6 与 +9.55e-5，来自活动区域的增减与初始化。另有[独立合成测试](../tests/FlowField2DTest.cu)覆盖跨三级细分、回程合并、间断限幅、部分露出及无可用供体时的回退。

### 速度

RTX 5070 Ti，CUDA 13.4，Release。预热一个周期，L7 取 5 个周期的 320 个更新步，L8 取 3 个周期的 192 个更新步。默认限幅，四个双精度分量，计时包含设备缓冲区切换、旧网格快照、新单元初始化和默认流同步。验证回读、文件输出、首帧和求解器耗时均排除。各列独立取分位数。

|网格|布局|转移中位数 / P95 (ms)|网格加转移中位数 (ms)|
|---|---|---:|---:|
|IBM L7|自适应|0.074 / 0.091|0.181|
|OverSet L7|自适应|0.116 / 0.118|0.389|
|IBM L8|自适应|0.176 / 0.246|0.308|
|OverSet L8|自适应|0.237 / 0.337|0.582|
|IBM L7|固定|0.052 / 0.068|0.127|
|OverSet L7|固定|0.091 / 0.095|0.345|
|IBM L8|固定|0.133 / 0.159|0.357|
|OverSet L8|固定|0.200 / 0.260|0.662|

使用 Nsight Systems 分别采集 L7 自适应网格与网格加流场的 64 个非初始步。IBM 与 OverSet 的每步显式设备到主机拷贝仍为 8 B 和 64 B，主机到设备拷贝均为 0。新增设备内部快照拷贝平均约 117 KB、357 KB。此结论仅针对稳态，排除初始化、核函数参数和显式 download。可用 `trace-ibm` 或 `trace-ov` 作为测试程序第四个参数，配合 Nsight Systems 的 cudaProfilerApi 采集范围复查。
