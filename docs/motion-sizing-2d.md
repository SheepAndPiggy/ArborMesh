# 二维运动中的尺寸场

`mesh2d::MotionGrid::sizing` 接收可选 `SizeFieldOptions`。对共用刚体姿态的轮廓只在初始化时构建一次参考段层次、曲率、锐角、两侧中轴接触和尺寸梯度约束。各帧从参考坐标变换线段和层次盒，保留段号、尺寸和父子关系，避免累计旋转误差。OverSet 的物面提供尺寸，显式 Top 提供挖洞与接收界面。

- 在 `updateDevice` 后检查 `grid.hasSizing()`。包含 `SurfaceQueries2D.cuh` 后可在 CUDA 核函数调用 `mesh2d::fieldAt(grid.sizing,p)`。借用期到下次更新尝试之前，消费者须先结束访问。
- 明确调用 `download()` 或导出 VTU 时才形成整列 `Mesh::targetSize`。值为每个输出四边形四角平均位置的目标长度，顺序与实际输出单元一致。固定背景包含隐藏单元，自适应 OverSet 使用压缩后的编号。
- 固定背景按运动包围盒外的尺寸下界预留分辨率，运动中只改变查询结果、区域和关联。自适应模式按物面尺寸选取层级，随后再应用 Top 和 CUT 层约束。这里限定共用刚体运动，不能把相同的内禀尺寸直接应用到各自独立变形的物体。

## 验证方法

`motion_sizing2d_test` 使用方形 IBM、分层 OverSet 和光滑圆轮廓，比较各姿态独立重建、L5、各向异性根、双向周期、两层 CUT、往返及跳帧。另按反变换后的点到正方形边界的解析距离检查目标值。`device_motion2d_test` 检查设备视图、上一帧索引、非法姿态后的恢复与跳帧下载。

```bash
python3 examples/pitch2d.py pitch --steps 32
./build/adaptive_motion_profile ibm 8 3 device sizing
./build/adaptive_motion_profile ov 8 3 device sizing
./build/adaptive_motion_profile ibm 8 3 device sizing hold
./build/adaptive_motion_profile ibm 8 3 device sizing fixed
```

同一设备预热一周期，重复三周期。用每周期 1–32 帧同步 updateDevice 墙钟的中位数，不计初始化、主机下载及文件写出。独立记录保持姿态的对照，不与运动结果混合。

## 尺寸判定的增量范围

同一帧内，首次处理根，之后由拆分写出过程产生有序的新子单元索引。已测试且没有拆分的叶无需在下一轮重新查尺寸。平衡新增的子单元仍会进入待检查列表。父单元未触及物面时，其子单元也不需要做相交搜索。

相邻帧按 Morton 码和层级寻找同一中心点的判定。刚体运动中，线段参数位置的尺寸不变。所有物面点位移上界为 D 时，固定中心点的尺寸最多变化 (gradation − 1)D。线段上各候选值都满足此界，取最小值和限制最大尺寸后仍成立。刚体位移是参考位置的仿射函数，包围盒四角位移范数的最大值给出上界。只在剩余余量严格大于上界和数值容差时复用细分判定，每次使用后扣减余量。当前 CUT 重新检查裁剪和角点。导出时总是使用当前坐标下的真实场值。

`AdaptiveMotion2D::sizeWork()` 按需回读每步计数。启用尺寸场时，steps.csv 附加 size_queries、certified、outside 三列，分别为实际计算、跨帧复用和按距离下界排除的细分判定数。单次 CUT 判定可包含若干几何查询。相同姿态的成功帧直接返回已有设备数组及恒等旧叶索引。完整导出、稠密 Morton 排布、平衡扫描和连通分区仍可能与总叶数有关，不能据此把整个运动步称为 O(新增叶数)。
