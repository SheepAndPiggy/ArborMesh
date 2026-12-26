# 运动物面的几何尺寸

`MotionGrid3D::sizing` 默认为空。赋值为 `feature::SizeFieldOptions` 后，通过 IBM 和 OverSet 运动对象的 `sizeField()` 获取当前设备视图。在 GPU 上调用 `at(p)` 查询世界坐标点。导出时 VTU 的 `target_size` 为背景单元中心或近壁角点平均位置的查询结果。CUT 加密还会检查裁剪面的最小尺寸与各角点，因此单元边长与中心目标值可能不同。视图只在本帧有效。

自适应 IBM 在 GPU 上识别当前物面穿过的根单元。这些根单元按层重新展开，确保粗层 CUT 父单元施加的共边平衡条件不会因为保留上一帧的深层子树而丢失。其余根单元在已有树上按 Morton 顺序检查父单元，压缩可回收的子树。层数修复复用本帧已确认的 CUT 标记，只对新增子单元补查尺寸。若物面穿过大部分根单元，可保留的子树会相应减少。

OverSet 先按当前物面和 Top 做局部拆并，再按物面尺寸场补充加密，恢复真实界面的相交标记。固定模式用各层级的边长、最小尺寸和梯度估计包围盒外的预加密宽度。该上界偏保守，适用于包围盒不大的运动。

只需判断是否拆分时，三角面上的任意可行点都能给出尺寸上界。取查询点与最近点的连线为投影方向，用有向投影代替距离可以得到下界。只有上下界能明确判定时才提前停止。处于阈值附近时仍用与 `at(p)` 相同的双精度求值函数。严格小于单元最长边才触发尺寸加密。

独立运动按物体编号为表面和近壁体的 Morton 键分组，避免相同参考模型在空间树中交错。整体刚体固定各三角形的内禀尺寸，随姿态更新三角形与包围盒。各物体独立运动时，分别缓存自身约束，重新检查其他物体是否更早与球相切。尺寸场仅对真实物面计算，Top 不产生额外的窄隙。

## 独立刚体的增量更新

每个物体单独焊接参考坐标下的顶点，计算曲率、锐边和面邻接。在按物体分组的 LBVH 中，先分别求各物体自身的双向收缩球。每个锚点每个方向保留最多四个半径接近最小值的自身切点候选（相对窗口 1e-8）。实际更新时复核当前切点，遇到候选溢出、病态锚点、接触丢失或半径相对变化超过 1e-9 时回退到完整搜索。不设半径截断，避免漏掉半径大而接触弦短的情况。

对其他物体，先用上一步的见证三角形在当前姿态下重算相切半径。只有实际相切才能给出搜索上界。沿同一射线膨胀的相切球相互包含，可以排除与当前球分离的包围盒。三角形预筛只用投影点选择分离方向，三个角点都通过带裕量的分离测试才可排除。存在等距竞争的切点仍按 Morton 面序比较。每步清空旧的窄隙贡献，再将本步有效弦长写入两侧，避免物体分离后仍保持过细网格。只有小接触角可能为局部光滑伪分支，保留邻接和竞争切点判定。

不超过 16 个物体时，先按每个物体当前的双精度边界筛选。近共面接触的半径可能比几何范围大很多，此时保留原候选并用锚点平面高度界继续筛选，避免球心距离相减失去分辨率。物体更多时直接遍历组合树。变形输入的自身切点随形状变化，必须重新验证。

`contactStats()` 可选回读设备统计，常规更新不下载切点列表。独立刚体的 `rays` 是双向采样数，`reusedSelf` 是通过自身约束复核的方向数，`previousBounds` 是经复核的上一步候选成为上界的方向数，`searched` 是预筛之后仍需额外执行三角形切触计算的方向数。各项并非互斥。包围盒访问不计作三角形求交。整体刚体使用原先的单一参考场，统计返回零。

使用 [双翼基准工具](local-partition-3d.md#复现方法) 准备输入并启用 BUILD_TESTING 后，可独立核对每帧的三角面窄隙尺寸和三个曲率角点尺寸。最后一个参数替换为正整数则运行计时，替换为 0 将输出供校验的二进制数据流。

```bash
./build/twin_motion3d "$root/input" ibm adaptive 6 1 --audit > ibm-audit.csv
./build/twin_motion3d "$root/input" overset adaptive 6 1 --audit > overset-audit.csv
```

## 稳定切点归属

三维 IBM 和 OverSet都可以在 `--feature-size` 后追加 `--stable-contacts`。两个面共享同一条边时，可能同时给出最小相切半径。默认沿用 Morton 顺序中较早的三角面。若每步重新排序，可能把同一条弦长的尺寸约束写入另一个面，影响阈值附近的单元。启用本选项后以原始输入三角面编号打破完全相等的半径并列。半径严格更小的候选始终优先。多物体按命令行物体次序拼接编号，Top 不参与。

比较两次运行时请在两边同时使用此选项，并保持物体及三角面输入顺序一致。该选项无法消除坐标舍入、近似相切或重新三角剖分导致的差异。对于整体刚体，参考场仍按初始几何构建。

C++ 设置 `feature::SizeFieldOptions::stableContacts=true`。通过 `SurfaceData` 构造会自动借用其面编号数组。直接用 `LbvhView` 构造时最后一个参数需传入同一顺序的设备索引数组，生命周期须覆盖尺寸场。可从已启用稳定模式的 `SizeFieldView::tieOrder` 取得。

在 `twin_motion3d` 的第 5 个参数中，`0` 关闭尺寸场，`1` 使用默认顺序，`2` 启用稳定归属。自适应 IBM 的 `--audit` 会重新计算所有收缩球，从根网格复核原排序的布局，还会对同一坐标按当前空间位置重排并独立执行静态生成。检查 `resorted_equal` 和 `changed_witnesses` 可分别确认网格一致性和切点归属。可在最后追加 `--flex` 检验变形输入。

## 数值检查

```bash
python3 examples/pitch3d.py pitch3d
./build/motion_field3d_test pitch3d/wing.vtu 5 64
./build/motion_field3d_test pitch3d/wing.vtu 6 64
```

双精度。两片平行面间距依次为 0.8、0.2、0.8，四层窄隙目标依次为 0.2、0.05、0.2，绝对误差要求小于 1e-10。另用有限翼绕四分之一弦长俯仰 ±10°，两层 CUT，梯度参数 1.5。L5 和 L6 共 130 帧，逐帧比较静态加密重建的全部 Morton 码、层级和分区，均相同。把每个中心逆变换到原始翼型后独立查询，最大绝对误差 1.67e-16。

重新从转动后的顶点搜索中轴会在共边三角形间改变等距接触归属。L6 首个非零姿态下，同一层次结构中有 1,559 个接触改变了见证三角形，而半径与弦长之差均小于 1e-11。与完全重建的场相比，L5 中心值一致，L6 最大差值 0.000559026（单位弦长），此次未改变树布局。其他几何或临界分辨率下，单元数量仍可能不同。

双翼各自旋转和平移的补充试算使用同一个参考网格两次。L5 共 65 帧、保存 17 帧，RTX 5070 Ti、CUDA 13.4、Release。分组前后同一轨迹的单次 GPU 更新总耗时 IBM 7.86 → 3.18 s，OverSet 含供体 5.92 → 2.90 s，未计初始化及文件输出。所有保存帧的顶点、连接、分区和目标值一致，OverSet 的 993,630 条连接逐条相同。以上试算不代表所有物体布置的性能。

## 复现双翼试算

从仓库根目录运行。两个算例分别使用各自的闭合物面。IBM 使用完整翼型，OverSet 使用带端面的截短翼型。两套几何不用于彼此比较绝对单元数或速度。

```bash
python3 examples/pitch3d.py wing-ibm
python3 examples/overset_pitch3d.py wing-over
./build/arbormesh3d --surface wing-ibm/wing.vtu --surface wing-ibm/wing.vtu \
  --body-motion examples/two-wings.txt --adaptive-motion --feature-size --gradation 1.5 \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --level 5 --cut-layers 2 --seed -.9 -.9 -.9 \
  --export-every 4 --out pair-ibm
./build/arbormesh3d \
  --overset-block wing-over/wall.vtu wing-over/volume.vtu wing-over/top.vtu \
  --overset-block wing-over/wall.vtu wing-over/volume.vtu wing-over/top.vtu \
  --body-motion examples/two-wings.txt --adaptive-motion --feature-size --gradation 1.5 \
  --domain -1 -1 -1 2 1 1 --root .5 .5 .5 --level 5 --cut-layers 2 --seed -.9 -.9 -.9 \
  --export-every 4 --donors --out pair-over
```
