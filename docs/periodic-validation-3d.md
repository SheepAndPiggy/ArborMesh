# 三维周期边界和叶映射验证

使用方式、数据寿命与编号约定见[周期面和动态叶映射](periodic-3d.md)。本次验证覆盖静态、固定背景和自适应背景。范围限于网格拓扑、几何查询和供体关系。没有计算流场，也未验证守恒量或载荷。

## 双翼整帧对照

在 node051 的 RTX 4090 D 上以 CUDA 12.2、GCC 12、Release、sm_89 编译。每行的三个版本使用同一张卡。其他卡上有并行负载。每组先走 65 帧预热，再测三个周期，共 195 帧。表中时间、叶数和单元数取中位数。通过 Linux 链接器包装 cudaMalloc 和 cudaFree 记录每个进程的峰值申请量，包含初始化，未计驱动上下文、未经过包装的分配和其他进程。

- 旧版为 `03dc170`，新版为 `ad25083`。新版默认不开周期与映射。全开启用三轴周期、自动双向叶映射及独立周期面表。固定背景仅首帧建表，后续复用，映射为恒等。表中算例均启用几何尺寸场、两层 CUT 邻层，采用 L8 和原始双翼位置。
- 计时从提交当前帧运动到设备同步结束，包括变形、分区、启用的尺寸场和 OverSet 供体计算。全开还计入生成索引和面表的时间。文件读取、初始化、校验回读和导出均在计时外。
- 背景叶数包含 OverSet 挖孔。活动总单元数含保留的背景及近壁体单元。IBM 保留全部背景叶。下表三种设置逐帧单元数和供体连接数相同。靠近周期面时平衡可以改变网格数量。

| 背景 | 方法 | 运动 | 背景叶数 | 活动总单元 | 旧版 ms | 新版默认 ms | 新版全开 ms | 旧版峰值 MiB | 新版全开峰值 MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 自适应 | IBM | 独立刚体 | 1,830,778 | 1,830,778 | 19.48 | 19.37 | 19.38 | 110.43 | 124.56 |
| 自适应 | IBM | 弯扭 | 1,812,081 | 1,812,081 | 30.41 | 30.27 | 30.34 | 111.80 | 125.99 |
| 自适应 | OverSet | 独立刚体 | 5,764,708 | 2,545,408 | 26.48 | 26.50 | 26.87 | 661.13 | 661.32 |
| 自适应 | OverSet | 弯扭 | 5,785,435 | 2,545,408 | 35.67 | 35.63 | 35.90 | 667.49 | 667.67 |
| 固定 | IBM | 独立刚体 | 18,419,308 | 18,419,308 | 5.32 | 5.39 | 5.39 | 345.20 | 345.20 |
| 固定 | IBM | 弯扭 | 19,374,052 | 19,374,052 | 16.64 | 18.49 | 18.60 | 363.01 | 363.01 |
| 固定 | OverSet | 独立刚体 | 40,719,586 | 24,027,666 | 33.50 | 33.58 | 33.31 | 1616.66 | 1617.89 |
| 固定 | OverSet | 弯扭 | 40,719,586 | 24,027,666 | 42.71 | 42.86 | 42.13 | 1621.37 | 1622.60 |

自适应弯扭 OverSet 的全开峰值比旧版多约 0.19 MiB。自动映射复用分区工作数组，多轮细分还交换旧键与偏移数组。在独立的逐项对照中，相同配置保留整份旧键时峰值为 713.65 MiB，交换后为 667.67 MiB。带尺寸场的自适应 IBM 没有等量闲置偏移空间，弯扭时仍多用约 14.18 MiB。

固定背景 IBM 弯扭在首轮偏慢。交换顺序后再测两轮，旧版、默认、全开分别得到 16.54 / 16.63 / 16.12 ms 和 16.58 / 16.69 / 16.24 ms。表中保留首次读数，未将后两轮的波动解读为稳定的加速。

关闭尺寸场时，自适应弯扭 IBM 的旧版、默认、全开分别为 3.56 / 3.64 / 3.71 ms，OverSet 为 24.65 / 24.76 / 25.00 ms。显存峰值从 118.54 到 118.60 MiB 和从 646.68 到 646.87 MiB。小网格中同步和建表成本占比更大，已有六面邻接时可直接使用 `adjacent()`。

## 周期附近和索引成本

以下为开发过程的独立分项对照，不能与整帧数据直接相加。

- 将翼尖或 Top 放到距离 z 上界 0.01 的位置。L7 弯扭、关闭尺寸场，保持周期、配对和映射不变，对比 `1913406` 和 `1ee029d`。当只占据周期轴的一端且另一端留有连通的外部条带时，允许使用局部分区。固定 IBM 从 2.88 到 1.28 ms，峰值从 105.59 到 75.62 MiB。固定 OverSet 从 17.74 到 9.19 ms，峰值从 379.20 到 246.13 MiB。两端都被占据时仍回退全域分区。
- 两版自适应 OverSet 分别为 10.67 和 8.85 ms，峰值从 187.10 到 187.56 MiB。此处速度改善伴随少量额外显存。
- 用 CUDA 事件单独测量已有两份 Morton 起始码时的 GPU 双向索引。L8 刚体 IBM 从逐叶二分的 49.15 μs 降到分块定位的 34.82 μs。L6 均为 7.17 μs。两种算法逐项比较，未发现差异。

## 正确性与故障复核

1. 小网格逐像素枚举六个面，覆盖 8 种周期轴组合、单根自配对、双侧粗细交换、非均匀边根、跨面种子连通和 0–3 层 CUT。独立检查拒绝未平衡的输入。新旧网格用世界坐标全对全求交检查双向区间和体积。
2. 两种方法、两类背景、两种运动、尺寸场关闭或稳定接触、居中或靠近周期面，分别测试 L5–L8。128 组共 8,320 帧。CPU 逐帧检查 117,381,013 个周期面片，其中 23,245,580 个为粗细交界。两侧切向区间、象限、层级差、无重复及整面面积均通过。新旧叶用独立线性扫描核对，固定背景不得产生加密或粗化。
3. 独立冷启动对照使用稳定接触，L7、L8 各种姿态共 520 帧 IBM 和 520 帧 OverSet。IBM 改变面排序后重新建网结果相同。OverSet 重新构造供体并逐条比对接收单元、面号和供体。窄隙尺寸最大差为 0，曲率尺寸最大绝对差小于 9.15×10⁻¹⁴。
4. 弯扭序列额外用 VTK 读回两组各 9 个保存帧，解码跨 8 步的映射。三个方向的物理配对面积分别为 4、6、6。首尾网格及配对表逐字节相同。OverSet 复核了孔洞与活动编号的变化和供体下标。
5. 压测曾在旧版和开发版的首帧搜索中复现局部栈越界。CUDA 调试器定位至 `boxIntersectsSurface` 的子节点入栈。修复后只保存待访问的兄弟节点，隔离精确三角形判定，限制栈深和访问次数，必要时精确扫描所请求子树的连续叶区间。额外构造超过栈容量的深树，检查命中、未命中和子树隔离。在触发故障的 L8 弯扭 OverSet 首帧上，重复局部搜索 75,000 轮，各轮得到相同的 208,452 个候选。这项压力测试只重复故障所在的搜索阶段。未确定原异常的底层编译或硬件原因。
6. 修复后在 L8 自适应背景开启自动映射、关闭周期，检查两种方法、两种运动及尺寸场开关。520 帧的 Morton 码、层级、标志及适用的分区、活动叶、Top 归属和有序供体连接的快照摘要与 `03dc170` 逐帧一致。本地启用 DMH 的 Release 通过 44 项测试，关闭 DMH 的 Debug 和 node051 Release 各通过 43 项。两种模式的三帧命令行导出均通过 Compute Sanitizer 的内存、初始化、同步与竞争检查。

## 复现

从仓库根目录运行，使用已开启 BUILD_TESTING 的 Linux CUDA Release 构建。以下命令选取两组代表性配置。将 `adaptive` 换成 `fixed` 可测试固定背景。删除 `--near-seam` 恢复原位置。第五个位置参数 0、1、2 分别关闭尺寸场、使用默认尺寸场、使用稳定接触尺寸场。

```bash
cmake --build build --target twin_motion3d arbormesh3d periodic3d_test leaf_map3d_test surface_data_test -j 8
ctest --test-dir build --output-on-failure -R 'periodic|leaf_map3d|surface_data'
mkdir -p results/rigid results/flex
python3 -B examples/pitch3d.py results/rigid/ibm
python3 -B examples/overset_pitch3d.py results/rigid/overset
cp examples/two-wings.txt results/rigid/poses.txt
python3 -B examples/flexible_wings.py results/flex/ibm
python3 -B examples/flexible_wings.py results/flex/overset --overset
cp results/flex/ibm/rigid.txt results/flex/poses.txt

./build/twin_motion3d results/rigid ibm adaptive 8 1 3 --periodic --track-map > results/ibm.csv
./build/twin_motion3d results/flex overset adaptive 8 1 3 --flex --periodic --track-map > results/overset.csv
./build/twin_motion3d results/flex overset adaptive 8 2 --check-topology \
    --flex --periodic --track-map --near-seam > results/check.csv
./build/twin_motion3d results/flex overset adaptive 8 2 --audit \
    --flex --periodic --near-seam > results/audit.csv
```

去掉 `--periodic --track-map` 测默认路径。测手动捕获和独立构表时用 `--indices` 代替 `--track-map`。`ms` 包含自动映射，`pair_ms` 为独立构表，`total_ms` 为包含索引与配对的总计。请将 `--audit`、`--check-topology` 与计时分开运行。
