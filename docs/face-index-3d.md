# 三维六向邻接构建验证

范围包括完整面锚点、局部分区中的稀疏边和唯一面片表的计数阶段。每个方向仍取该面最小切向角对应的对侧叶。物理边界与周期自配对分别处理。只查一个方向的调用方仍可直接用 `faceNeighbor`。

## 对照

基线 f2ad558，GeForce RTX 5070 Ti、CUDA 13.4、GCC 13、Release、SM 120。每个测试先取回两份长度为 6N 的完整索引并逐项比较。下表对照 [原六次独立查询与当前库实现](../tests/FaceIndexBench3D.cu)。同一进程内交替顺序，4 批预热、21 批测量，3 次进程运行共 63 个批均值的中位数。小于十万叶每批 32 次，其他每批 8 次。CUDA 事件计时，不含建树、首次分配、向主机复制和导出。

| 网格 | 叶数 | 逐向查询 ms | 六向并行 ms | 倍数 |
|---|---:|---:|---:|---:|
| 均匀根 | 8,000 | 0.007795 | 0.004238 | 1.84 |
| 整层加密 | 19,200 | 0.009094 | 0.004792 | 1.90 |
| 均匀根 | 262,144 | 0.029860 | 0.018068 | 1.65 |
| 整层加密 | 376,832 | 0.043968 | 0.025776 | 1.71 |
| 均匀根 | 884,736 | 0.095940 | 0.057028 | 1.68 |
| 整层加密 | 1,142,784 | 0.127132 | 0.075168 | 1.69 |
| 演示机翼 L6 | 47,966 | 0.011535 | 0.006022 | 1.92 |
| 演示机翼 L8 | 809,244 | 0.093676 | 0.053672 | 1.75 |
| 演示鱼体 L6 | 22,584 | 0.009787 | 0.004931 | 1.98 |
| 演示鱼体 L8 | 326,811 | 0.041428 | 0.023728 | 1.75 |
| 示例有限翼 L6 | 28,324 | 0.010617 | 0.005042 | 2.11 |
| 示例有限翼 L8 | 429,060 | 0.051592 | 0.029120 | 1.77 |

核对范围包括非二次幂叶数、物理边界与周期缝。按 Morton 差值预测索引的候选在规则根格上更快，在非均匀鱼体及翼型上收益不稳定，未采用。六个方向在同一步长下推进，公用数组长度，无需增加全局缓冲区。

## 组合使用

- 同样的 GPU，完整面片表含反查、同步和主机读回计数，预热 4 次后 21 次计时，旧新程序交替顺序运行 3 组。1,013,760 叶时中位数 0.5361 → 0.4855 ms。三组各自的中位数为 0.5138 → 0.5840、0.6304 → 0.4653、0.5361 → 0.4853 ms，第一组有回退，不能将独立索引加速比套用到构表。
- 双翼 L7、IBM、自适应、无尺寸场、三轴周期并跟踪新旧叶映射。每次先跑一遍 65 帧，再测三遍，旧新各启动三次。去掉各遍第一帧，每版 576 帧的更新和设备同步中位数 1.7737 → 1.7525 ms。独立构造周期表与写文件不计入。非计时字段一致，记录的峰值分配均为 31,642,999 字节。只观察到约 1.2% 的整步差异，不能据此判断 CFD 求解速度。
- 双翼 L6、无尺寸场、三轴周期，IBM 和 OverSet 分别运行固定背景和自适应背景，四组 65 帧原始拓扑及连接输出在旧新版本间逐组 SHA-256 一致。另有一组计时与其他 GPU 测试重叠，剔除该组。

## 复现

```bash
cmake --build build --target face_index_bench face_patches3d_test twin_motion3d -j 4
mkdir -p results/rigid
python3 -B examples/pitch3d.py results/rigid/ibm
python3 -B examples/overset_pitch3d.py results/rigid/overset
cp examples/two-wings.txt results/rigid/poses.txt
./build/face_index_bench results/rigid/ibm/wing.vtu > results/face-index.csv
./build/face_patches3d_test --bench
./build/twin_motion3d results/rigid ibm adaptive 7 0 3 --periodic --track-map
./build/twin_motion3d results/rigid overset adaptive 6 0 0 --periodic | sha256sum
```

构建时启用 BUILD_TESTING。第一条基准还可追加其他表面 VTU，表中两套演示几何取自 motion_demos 的 01_wing/body.vtu 和 02_fish/body.vtu。使用形变前的参考几何，域、层级和邻层见程序。组合基准对照时分别使用基线和当前版的独立构建目录，并检查 GPU 占用。

## 短前缀和与工具链对照

`face_patch_scan_test` 在非阻塞流内多次使用同一个面表。先建 500 × 1 × 1 的非周期根条带，再缩小并跨过 256、512 等分块界点，最后达到 262,145 个叶。长度 N 的条带有 N−1 个内部面和 4N+2 个外边界面。逐个检查所有六向表项、相邻叶、方向和边界类型。起始用例的 500 个叶对应两个工作块和一个累计总数，前缀和输入只有三项。

可按常规方式构建 `face_patch_scan_test`，也可在空目录中分别调用相应工具链的编译器，仅编译面表和独立输入。下例从项目根目录执行，适用于目标为 SM 120，且已选定一张空闲可见卡的环境。

```sh
nvcc -O3 -DNDEBUG -std=c++20 -arch=sm_120 -lineinfo -Xcompiler=-fPIC \
  --cudart=static -Iinclude src/3D/FacePatches3D.cu tests/FacePatchScan3D.cpp -o face_input
./face_input
for tool in memcheck initcheck synccheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 39 ./face_input || exit 1
done
```

实测采用分开编译和链接的等价设置，GCC 12，RTX PRO 6000 Blackwell Server Edition，驱动 590.48.01。CUDA 12.9 构建配节点 13.1 中的 Compute Sanitizer 2025.4.1，CUDA 13.4.59 构建配 2026.3.0。两版 12 档全部通过，三项检查均为零，输出一致。最小条带为 1 个叶，500 叶对应 2,501 个面，最后一档为 1,310,726 个面。

[NVIDIA CCCL 议题 8288](https://github.com/NVIDIA/cccl/issues/8288)记录了 Blackwell 上旧检查器对部分 DeviceScanKernel 的共享内存读报告。应同时记录编译器、运行库、驱动和检查器版本。本测试没有复现 13.4 编译配较旧检查器的组合，也不据此忽略其它内存报错。
