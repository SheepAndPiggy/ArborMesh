# 静止物面细分与间隙查询

## 试验边界

在两个物体中只移动第一个方块，12 个三角面运动。第二个方块的位置和外形不变，每条棱分成 n 段，产生 12n² 个三角面。固定根宽 1、L7、XZ 周期和一个 4 × 4 × 4 的活动窗口。改变表面采样密度会影响尺寸场，必须在同一个 n 之内核对旧、新版本。记录初始构建和后续 32 帧，跳过第一个周期，取后 24 帧的中位数和 P95。关闭网格导出，开启变化报告。

```sh
python3 tests/locality_3d.py facet-sweep --subdivide 1 8 32 128
mkdir facet-logs
for n in 1 8 32 128; do
  ./build/arbormesh_multi3d --devices 0 1 2 3 --predict-load \
    --domain -4 -4 -4 12 8 8 --root-count 16 12 12 --level 7 \
    --seed -3.5 -3.5 -3.5 --periodic xz --window-roots 2 2 2 6 6 6 --changes \
    --surface facet-sweep/moving.vtu --surface "facet-sweep/far-$n.vtu" \
    --deform facet-sweep/move.txt --feature-size --stable-contacts --gradation 2.5 \
    >"facet-logs/variant-$n-7.log" || exit 1
done
python3 tests/tail_locality_3d.py facet-logs --summary > facet.csv
```

## 分区 IBM 所需的几何数据

分区几何在背景建网后释放。几何相交只使用三角形和包围盒。曲率计算按三角形建立自身的法向及局部坐标系，切球和接触判定也从原始三角形计算。这样可以跳过带符号距离所需的两套法向数据及其主机计算、上传和重排。其他 SurfaceData 的使用者不变。

[实测数据](sizing-normal-memory.csv)采用四张 RTX PRO 6000 Blackwell，0 至 3 号卡，驱动 590.48.01，CUDA 12.9 静态运行库。contacts-sm120 为 fe31eb9，no-normal-sm120 为省去法向数组的版本。前两轮对 n 为 1、8、32 的输入反转执行顺序，dense 为 n 等于 128 的单轮对照。tail 为[连续物面](connected-window.md#尺寸场跨越分界时的逐轮复核)的单独回归，不能与方块样例混算。CSV 的 length 在方块试验中为 n。

- 12,300 个三角面时，显式分配的每卡最大峰值从 14.28 降至 12.22 MB，几何与尺寸场阶段两轮分别从 45.32、45.33 降至 44.08、44.04 ms。
- 196,620 个三角面时，显式峰值从 160.45 降至 127.42 MB，主机 RSS 峰值从 725,752 降至 511,048 KiB。整步中位数从 2.563 降至 2.495 秒。这一档只有一次对照，仍由几何处理主导。
- 9,719 万叶的摆尾回归，单步从 28.81 变为 29.43 ms，显式峰值相同。保留此改动主要是为了降低几何密集型算例的内存占用。
- 在 `size_field_test` 中让增量计算使用无可选法向数组的输入，全量对照保留完整属性。检查原始球与各组尺寸约束。四卡、六卡另有整网格与独立单卡参考对照。
