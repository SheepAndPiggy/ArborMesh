# 运动物面的几何尺寸

`MotionGrid3D::sizing` 默认为空。赋值为 `feature::SizeFieldOptions` 后，通过 IBM 和 OverSet 运动对象的 `sizeField()` 获取当前设备视图。在 GPU 上调用 `at(p)` 查询世界坐标点。导出时 VTU 的 `target_size` 为背景单元中心或近壁角点平均位置的查询结果。CUT 加密还会检查裁剪面的最小尺寸与各角点，因此单元边长与中心目标值可能不同。视图只在本帧有效。

自适应 IBM 每步在上一步树上检查内部节点。以 Morton 顺序的首个后代为每个父节点存储一次合并判据，压缩可回收的子树，再重用静态加密、平衡和 CUT 层处理。OverSet 先按当前物面和 Top 做局部拆并，再按物面尺寸场补充加密，恢复真实界面的相交标记。固定模式用各层级的边长、最小尺寸和梯度估计包围盒外的预加密宽度。该上界偏保守，适用于包围盒不大的运动。

独立运动按物体编号为表面和近壁体的 Morton 键分组，避免相同参考模型在空间树中交错。整体刚体固定各三角形的内禀尺寸，随姿态更新三角形与包围盒。各物体相对运动时，重新计算当前物面的曲率与中轴接触。没有使用 Top 生成壁面几何约束，也没有改变输入体网格。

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
