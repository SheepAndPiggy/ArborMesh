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
