# 双翼动网格的局部分区与显存

普通 `--motion` 和 `--body-motion` 自动使用此路径，不需要新参数。完整输出、供体表和附加 DMH 保留原有编号约定。每次成功更新后，IBM 的 `partitionLeafCount()` 和 OverSet 的 `MotionView::partitionLeaves` 表示这一步参与连通分区的真实叶单元数。

## 如何避免重复分区

每个刚体使用随绝对姿态变换的包围盒，按目标网格对齐，覆盖与物面和显式 Top 接触的所有闭单元。相交或接触的窗口反复合并。只有窗口严格位于域内、种子位于窗口外且窗口通过检查时，才将窗口外部收缩为一个连通节点。超过 16 个物体、种子位于窗口内、碰到域边界、固定窗口未完全预加密或自适应屏障超出窗口时，回退到完整分区。16 是局部优化上限，不限制可输入块数。

互不接触的内部长方体的外部在三维盒形域中连通。自适应模式只将完全落入窗口的叶单元作为局部节点，跨界的叶有一部分处于连通外部。保留跨界面到外部节点的边。固定背景使用规则窗口步长和边界掩码，自适应背景复用加密队列和连通标签缓冲区建立稀疏索引。先把开放节点连接到更小编号的开放邻居，随后合并连通分量并复核跨面标签。窗口内每步重新求连通性，因此盖板开闭导致的远处区域变化也能传播。

OverSet 中，独立窗口之间的任何路径都要通过外流区，因此可以共用一次剩余区域判定。窗口合并时仍逐块处理屏障。若挖除位置触及窗口边缘，接收面搜索会恢复全域检查。对于细背景与较少近壁单元的组合，先用向外舍入的支撑平面排除明显无法完整覆盖的盒子，剩余候选仍须通过原覆盖证明。每批最多处理 16,384 个接收面，临时供体池不足时按实测容量扩展并重试，输出顺序由原接收面前缀和确定。

### 大量采样点共享同一供体

分区完成后，供体搜索借用原来的壁面和 Top 归属工作区。若工作区与原采样批次的合计空间足够，每个 HEX8 只计算一次牛顿迭代起点的映射和雅可比余子式。TET4 仍按原算法逐点求解，保持共享边上的供体选择。内存预算不足时跳过缓存，保留完整搜索。

一个背景接收面必须整面朝向挖空区域，覆盖全部探针的薄盒只能与一个供体包围盒相交，才可能整面确定供体。记三线性映射为 F，中心雅可比的逆为 B。在参考立方体上，`B(F(q)-F(0)) = q + R(q)`。三线性余项 R 在八个角点的最大无穷范数 e 同样约束内部，导数的无穷范数不超过 3e。程序只接受尺度良好、e 小于 0.03 的单元，且薄盒内第一次迭代的所有参考坐标到立方体边界的距离都须超过 `2e + 1e-5`。下一次修正不超过 `e/(1-3e)`，后续修正二次收敛。该判定每帧重做，不沿用上帧的直接命中结果。

`MotionView::interiorFaces` 记录整面通过检查的数量。多个包围盒相交、混合面、边界附近及无法确认的情况都继续逐样本查找。验证时可将 `downloadConnections()` 与相同背景和近壁块的 `overset::connectivity` 逐行比较。

固定网格预加密后释放拆分工作区。两种模式仅在主动调用 `deviceMesh()` 或完整分区需要时才准备全域面邻接缓存。局部化针对连通性和相关几何检查，未取消自适应布局更新、活动单元压缩、输出索引和必要的全长数组初始化。最细网格高度集中于物面时，局部窗口内仍可能有大部分叶单元。

## 对照结果

基线为 `a958e4d`，在 node051 的 RTX 4090 D 上使用 CUDA 12.2、GCC 12、Release、sm_89。L8 使用 GPU 5，L7 和 L5 使用 GPU 6，每组前后版本在同一 GPU 串行运行。使用 [双翼独立运动](motion-fields-3d.md#复现双翼试算)的相同输入、域、根步长与两层 CUT。L7、L8 使用统一界面层级，L5 开启几何尺寸场和 1.5 过渡参数。OverSet 全部开启供体更新。

每个进程预热一个 65 帧周期，再运行三个周期，表中时间为 195 个单步的同步墙钟中位数。计入姿态更新、拓扑、分区和可选供体，不计建模、下载验证、VTU 或 DMH。叶数为挖洞前的完整背景叶数中位数。分区比例为逐帧局部节点数除以完整叶数的中位数，不表示所有内核的遍历比例。

| 模式 | 层级 | 叶单元数 | 分区比例 | 单步 ms，前 → 后 | 倍速 | 峰值 MiB，前 → 后 |
|---|---|---:|---:|---:|---:|---:|
| IBM 固定 | L8 | 18,182,792 | 33.7% | 15.020 → 4.474 | 3.36× | 1,146.69 → 643.00 |
| IBM 自适应 | L8 | 1,646,846 | 94.6% | 3.718 → 3.419 | 1.09× | 132.03 → 117.15 |
| OverSet 固定 | L8 | 40,559,636 | 59.9% | 167.200 → 86.511 | 1.93× | 4,112.61 → 1,677.29 |
| OverSet 自适应 | L8 | 5,758,044 | 92.1% | 103.477 → 77.191 | 1.34× | 992.55 → 707.78 |
| IBM 固定 | L7 | 2,616,052 | 31.6% | 3.000 → 1.372 | 2.19× | 166.88 → 93.43 |
| IBM 自适应 | L7 | 399,404 | 92.6% | 1.446 → 1.319 | 1.10× | 34.10 → 30.17 |
| OverSet 固定 | L7 | 5,497,112 | 58.0% | 39.424 → 25.901 | 1.52× | 607.62 → 260.76 |
| OverSet 自适应 | L7 | 1,414,936 | 90.4% | 33.583 → 25.461 | 1.32× | 258.31 → 191.09 |
| IBM 固定 | L5 尺寸场 | 67,632 | 29.0% | 36.090 → 36.210 | 1.00× | 9.70 → 6.98 |
| IBM 自适应 | L5 尺寸场 | 23,868 | 68.4% | 40.297 → 40.218 | 1.00× | 7.64 → 7.48 |
| OverSet 固定 | L5 尺寸场 | 131,248 | 47.3% | 31.172 → 30.614 | 1.02× | 35.73 → 29.51 |
| OverSet 自适应 | L5 尺寸场 | 71,706 | 79.3% | 31.022 → 30.752 | 1.01× | 33.85 → 31.73 |

显存以 2²⁰ 字节为 1 MiB。Linux 测试程序链接时包装 cudaMalloc 和 cudaFree，累计同时存活的显式申请字节数。峰值从构造开始，包括预热和初始化临时空间。稳态指标取计时帧结束时的最大存活量。L8 固定 IBM 的稳态值从 1,146.69 降至 282.49 MiB，初始化阶段仍有 643.00 MiB 峰值。统计不包含驱动、CUDA 上下文、外部消费者主动请求的额外邻接表或其他进程。若分区回退、几何密度或显存分配策略改变，数值也会变化。

验证另起进程。对每帧 Morton 码、层级、标志、IBM 区域、OverSet 活动叶映射、Top 归属及有序供体连接的原始字节计算 SHA-256。12 组共 780 帧的摘要均与基线相同。此检查不比较内部标签编号或浮点尺寸场数组。另用盖板开闭、种子位于内部、双块分离和交叠、靠近域边界、重新分离等回归检查局部与全域路径切换。

## 复现方法

从仓库根目录运行，使用新建的工作目录。需要 Linux、支持 --wrap 的链接器和启用 BUILD_TESTING 的构建，无需 SDK。

```bash
root=$(mktemp -d)
mkdir -p "$root/old" "$root/input"
git archive a958e4d | tar xf - -C "$root/old"
python3 examples/pitch3d.py "$root/input/ibm"
python3 examples/overset_pitch3d.py "$root/input/overset"
cp examples/two-wings.txt "$root/input/poses.txt"
cmake -S . -B "$root/new-build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build "$root/new-build" --target twin_motion3d -j 8
cmake -S "$root/old" -B "$root/old-build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$root/old-build" --target arbormesh -j 8
cuda=${CUDA_HOME:-/usr/local/cuda}
g++ -std=c++20 -O3 -DTWIN_BASELINE -I"$root/old/include" -I"$cuda/include" \
  tests/TwinMotion3D.cpp "$root/old-build/libarbormesh.a" \
  -Wl,--wrap=cudaMalloc,--wrap=cudaFree -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" \
  -lcudart -o "$root/before"
for version in before after; do
  binary="$root/before"
  if [ "$version" = after ]; then binary="$root/new-build/twin_motion3d"; fi
  python3 tests/twin_motion3d.py "$binary" "$root/input" "$root/$version-data" --levels 7 8
  python3 tests/twin_motion3d.py "$binary" "$root/input" "$root/$version-data" --levels 5 --sized
done
for f in "$root/before-data/"*.sha256; do
  cmp "$f" "$root/after-data/$(basename "$f")" || exit 1
done
```

可以加 `--mode fixed`、`--mode adaptive`、`--kind ibm` 或 `--kind overset` 选择子集。`--only time` 只测性能，`--only verify` 只校验。每次比较请使用相同硬件、输入、编译选项和输出范围。
