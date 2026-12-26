# 三维 OverSet 刚体动网格

[命令行示例](../README.md#三维-overset-动网格)提供一套可复现的有限翼输入。一般算例需要分别提供壁面、近壁体网格和 Top。所有块随同一个绝对姿态运动。线性 HEX8 与 TET4 可在不同块混用。静态入口继续支持高阶单元。

## GPU 调用

```cpp
#include "OversetMotion3D.hpp"

void run(const octree::MotionGrid3D& cfg, std::vector<overset::Block> blocks,
         const std::vector<octree::Pose3D>& poses) {
    overset::Motion3D motion(cfg, std::move(blocks), true); // adaptive
    for (const auto& pose : poses) {
        const auto frame = motion.updateDevice(pose, true); // with links
        // Consume frame.active, frame.topBlock, frame.nearCells and frame.links on CUDA.
    }
    overset::writeVtu("last.vtu",motion.downloadBackground(),motion.downloadBlocks());
    overset::writeConnections("last_donors.csv",motion.downloadConnections());
}
```

- `cfg.envelope` 是所有姿态下物面和 Top 的总包围盒，必须严格落在域内。`Pose3D` 使用弧度。用构造函数最后一个参数切换固定背景和局部更新。在 GPU 上保留参考几何、变换结果、空间索引、树和分区工作区。
- `frame.tree` 为挖洞前的完整八叉树。`active[i]` 是第 i 个活动背景单元在树里的叶索引。`topBlock[i]` 为 0 表示外流场，其他取值为从 1 开始的 Top 所属块。近壁体单元排在 `backgroundCount` 之后，按输入块和块内单元顺序编号。`nearCells[j]` 的块索引从 0 开始，六面体节点为 x 方向最快的张量顺序。
- `frame.links` 为长度 `linkCount` 的设备数组。每个条目保存一个接收单元、局部面号和一个供体单元。供体可能有多个。所有指针仅借用到下一次更新或销毁，使用默认 CUDA 流，跨流使用需显式同步。
- 只需要网格时传 `updateDevice(pose,false)`，不分配新的供体表或搜索供体。CLI 使用这个模式作为默认值。开启供体时每帧重查有效性，不受输出间隔影响。选择性回读通过三个 download 方法完成。设备更新仍有标量计数、错误状态与收敛检查回传。
- 两种背景会按当前几何重新检查相交、面连通和覆盖。固定背景预先细化运动包围盒并缓存邻居。局部模式按当前壁面和 Top 要求拆分、合并，更新邻居。静态额外加密、不同物体各自的姿态及形变未接入。

## 供体复核

一次性识别近壁边界和 Top 的面编号，逐帧在 GPU 上重建活动背景接收面。粗细交界的混合面保留双向背景连接，每个被挖除的象限必须独立找到近壁供体。

Top 到背景的采样先尝试上一帧的叶位置，局部模式使用合并和拆分时计算的输出起点映射。只有新采样的 Morton 码仍在候选叶区间内、该叶仍处于活动集合时才接受，否则重新定位。背景到近壁的采样按 Morton 码、层级和局部面号匹配。当上次搜索只有一个候选，且其他已排除子树的距离下界大于包围盒移动上界时，才跳过遍历。此时仍检查包围盒和逆映射。其余情况重新搜索。

所有连接在设备上检查严格与宽松命中条件、去重、排序并压缩。没有直接沿用未经验证的上一步整张连接表。需要缓存每个采样点的候选和临时结果，因此大模型有额外显存开销。DMH 适配器单独进行拓扑组装和容量检查，显式修复只作用于该输出副本。

## 闭合有限翼对照

```bash
python3 examples/overset_pitch3d.py wing
cmake --build build --target pitch_overset3d
./build/pitch_overset3d wing 5 3 > wing/L5.csv
./build/pitch_overset3d wing 6 3 > wing/L6.csv
```

算例截取 NACA 0012 的弦向 0.004 至 0.98 区间并封闭两端，展长 0.8，显式 7,560 个近壁 HEX8。绕四分之一弦长位置俯仰 ±10°，每周期含首尾 65 帧。使用两层 CUT。硬件为 RTX 5070 Ti，CUDA 13.4，Release。每个层级三轮，表中时间为包含供体连接的每帧同步墙钟中位数，不计磁盘 I/O 或独立检查。

|层级|固定 ms|局部 ms|逐帧静态重建 ms|固定活动总单元中位数|局部及重建中位数|局部相对重建|
|---|---:|---:|---:|---:|---:|---:|
|L5|4.608|4.808|18.609|57,698|29,590|3.87×|
|L6|11.111|11.044|31.971|274,650|88,828|2.89×|

静态基准逐帧从参考坐标变换几何、重建空间索引、按覆盖全域的 surface 区域将壁面和 Top 加密至同层级、挖洞、生成主机背景网格并全量计算连接。运动路径计时止于 GPU 结果可用。这个比值包括常驻显存带来的收益，不能单独归因于缓存。

- 两层级共 390 个姿态对照。把活动区合并成带 Top 归属的 Morton 区间，与重建结果逐帧比较。局部模式活动总单元数也与重建逐帧相同。每个姿态对固定和局部各做一次独立的现有全量搜索，逐条比较接收单元、面号及供体 ID，均一致。
- 排除各周期的首帧后，L5、L6 分别有 38.07% 和 14.13% 的有效采样尝试通过缓存复核。复用比例随位移、网格大小和几何而变。
- 单独关闭供体搜索和 DMH，每组运行 3 次 CLI，取一次完整周期的总更新耗时中位数除以 65。L5 固定和局部分别为 2.33、2.55 ms，L6 为 4.87、5.00 ms。另行导出 9 帧 L6 局部背景和原生供体表，VTU 及 CSV 写出和主机准备共 0.75 s。两套背景的单步耗时相近，局部模式主要减少活动单元数量。

## 双输出复核

L6 同一个 65 帧序列每 8 步保存一次，额外开启 `--dmh-out`。9 帧 VTU、PVD 和原生供体 CSV 与仅请求普通输出的文件逐字节相同。使用 API 9356 回读 9 个 DMH，将 SDK 单元 ID 映射到组合 VTU 顺序，逐条检查 656,980 条接收单元、面号和供体关系，全部一致。此例没有触发近壁修复。开启显式修复并实际发生细分时，两份输出的近壁网格和单元编号会不同。
