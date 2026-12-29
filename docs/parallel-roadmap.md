# 三维网格的分区与验证路线

## 单卡基线

ArborMesh 按 Morton 编码排列树的叶单元，在 GPU 上通过线性包围盒层次结构（LBVH）查询物面相交和距离。网格按几何、尺寸场和局部区域要求细分，再执行相邻单元 2:1 平衡。IBM 保留完整的相交单元，以这些 CUT 单元为屏障，从种子点识别流体连通域。层级交界处允许悬挂点。

OverSet 使用物面与近壁外壳 Top 分别确定流体和背景网格的保留范围，逐块挖洞并复核近壁覆盖。请求原生供体表或 DMH 时，通过面采样和体单元逆映射搜索供体，建立重叠连接。

## 当前约束与取舍

- `OcTreeData.cu` 的加密前沿、子树顺序和三角面盒相交可以在单卡所有的根子树上独立执行。`OctreeNeighbors.cuh` 的前驱搜索要求目标位置有覆盖，跨区查询必须先判所有权。平衡除六个面外还需满足 IBM 的 CUT 棱约束。单纯复制多个算例无法验证这些条件。
- `LocalPartition.cu` 合并运动包围盒以减少连通分区工作量。已有[双翼数据](local-partition-3d.md)表明某些自适应构型仍触及大部分叶。将静态分布正确性和跨帧增量复用分开验证。固定拓扑应复用面表，运动只在必要时重算标签和供体。
- `DeviceArray` 的扩容会重新分配，`splitMarked` 需要回读前缀和末项。先记录每卡分配次数、同步点、跨区叶数和通信字节数，再比较工作区复用、批处理与重叠的收益。输出与建网分开计时。大数组流式解析并核对回读值，不能只比较文件大小。
- `BackgroundQuality` 覆盖完整笛卡尔背景。`VolumeValidity.cuh` 用于形变路径。独立检查外部输入的局部 Jacobian、体积、扭曲和面配对，报告单元编号。有限采样不能证明全域正定。保留已有严格检查。
- 当前尺寸场已有曲率、锐边、近接和梯度约束。参数自动选择先比较指定薄隙层数、叶数预算与实际最小边长。对同一几何做尺度、平移、薄片和多体窄隙回归。默认参数改变前要求重复测量。

## 设计依据和阶段

1. 参考 [p4est 森林分区](https://doi.org/10.1137/100791634)、[分布式幽灵层](https://doi.org/10.1137/140970963)、[p8est 交换接口](https://raw.githubusercontent.com/cburstedde/p4est/master/src/p8est_ghost.h) 与 [AMReX 的 DistributionMapping 和 FillBoundary](https://amrex-codes.github.io/amrex/docs_html/Basics.html)。首版将排好序的完整根子树分配给各设备，复制输入几何和局部构建 LBVH。只交换相邻边界，迭代修复跨区粗细差。每卡先标记局部连通分量，全局只合并跨区分量与种子。根数不足或单根极热时，后续再细分分区粒度。
2. 依据 [CUDA 多设备传输](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#multi-device-system) 和 [访问能力查询](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html) 做双向连通性实测。保留主机中转。记录实际 API 和流同步，禁止仅凭设备型号宣称走了直连。按根统计负载，先对比等根和带权分区。大规模交换再评估 [NCCL 点对点](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html) 及 [CUDA-aware MPI](https://docs.open-mpi.org/en/main/tuning-apps/accelerators/cuda.html)。
3. 拓扑版本随重新分区或叶集合改变。空间键为固定根晶格内的 Morton 码和层级，本帧全局序号为分区叶数前缀加本地序号。等层面用正向侧标识，粗细面用细叶和其面向标识，保留周期方向与平移。先实现固定区间跨界运动和旧新映射，再验证迁移及变形。多体及 Full OverSet 单独比对供体，求解器维护场和物理通信。
4. 单机验证稳定后再扩展到分布式几何、MPI 和分片文件。此时才评估节点间弱扩展，不将多作业吞吐作为单网格加速比。

## 测量协议

- 每次记录版本、构建类型、CUDA、驱动、设备 UUID、互联、空闲内存及其他作业状态。先检查资源，再逐级尝试约 100 万、1000 万、5000 万、1 亿叶。每档先估算峰值和预留空间，资源不足时记录未测原因。
- 同几何、域、层级、周期和种子，逐叶比对空间键、物理盒、CUT、区域、外边界、六向邻接、子面、周期反查和跨卡连通。对照运行单独进行，避免完整单卡参考污染分区峰值。小例穷举，规模例分段核对。OverSet 另验供体、重叠和非共形面。
- 分开记录读取、LBVH、加密、粗化、平衡、分类、挖洞、邻接、供体、交换和迁移、文件输出、整次时间、各卡同时存活的峰值分配以及进程峰值 RSS。没有执行的阶段标为未涉及。并行阶段用墙钟，重叠区间不能相加。先预热，正式运行至少三次保留原始观测和中位数。运动按首帧和稳态分列。
- 强扩展用相同问题的单卡耗时除以多卡耗时，效率再除以卡数。弱扩展保持每卡工作量相当，列出实际最大与平均负载、交换占比和耗时。没有同条件单卡基线时不报加速比。

## 多卡静态 IBM 验收

**已在单机 2、3、4、6、8 卡验证同一静态网格。** 只支持一份静态三维物面、指定层级、一个或多个流体种子、平移周期。每台设备构建自己的几何 LBVH。分区粒度为完整根单元，按根数量划分为与设备列表等长的连续区间，不能拆分单个热根。各设备只持有本区叶，跨界一层叶另存。支持物面尺寸场和预估分区，尚未接入 CUT 附加层、跨帧局部迁移或 OverSet。

先在各候选计算节点运行只读资源检查，记录 UUID、型号、显存、进程、驱动、编译器和互联矩阵。仅使用与编译架构匹配的空闲设备。示例的设备号是占位示例，须换成已协调的空闲卡。脚本默认只打印状态，显式指定设备才启动测试。它不覆盖已有的受限 CUDA 掩码，检查无法替代调度器预留。

```bash
python3 tests/multi_gpu_check.py
cmake -S . -B build -G Ninja -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2 --target partition3d_test multi_ibm_test arbormesh_multi3d
./build/partition3d_test
python3 tests/multi_gpu_check.py --devices 0 1 2 --bin build
```

`multi_ibm_test` 使用全部可见卡，要求至少两张。先在设备 0 生成一次原始单卡参考，释放该网格后再用指定设备共同生成同一网格。检查全部叶键、晶格、标志、区域、幽灵副本、两侧寻址与面片集合。预定 8 种周期组合各做两种位置和传输策略，再反转设备顺序，对三轴周期增加内外双种子，最后增加两个加密后重分区算例，再加三个先验分区与尺寸场组合，总计 22 次。只以最后的通过行和退出码 0 判定成功。这个对照会保存小网格的完整主机参考，不用于测量容量。

链接独立目标 `arbormesh_multigpu` 并包含 `MultiGpuIbm3D.hpp`。构造时传入至少两个互异的可见设备号。每个分区至少需要一个完整根，设备数没有固定为 2、4 或 8。根区间的面邻和棱邻决定可能的通信对象。平衡时只从已压缩的跨区叶列表提取每条通道的数据。最终按接收区去重面邻幽灵叶，跨棱平衡的临时副本会释放。每条有向通道分别查询 peer 能力。交换汇总报告 peer API 和主机中转的字节数，混合时显示 `transport=mixed`。

### 读取分区和反向表

- `MultiGpuIbm3D::view(r)` 只在该实例存活时有效。先选择 `device(r)`，结束访问后再销毁实例。单个分区不能交给要求完整背景的例程。旧的两卡构造入口转发到同一实现。
- `rank`、`f.peer` 是设备列表内从 0 起的分区号。用 `device(f.peer)` 取得对应的 CUDA 逻辑设备号。设备号可以不连续、非升序。各表指针只在所属设备上借用，跨卡访问须通过显式通信。
- 对 `interface(i,d)` 范围内每个面，`f.reverse` 指向对侧整张跨区面表的行号。面表按本区叶、方向、象限排序。方向 0–5 为 −X、+X、−Y、+Y、−Z、+Z。等层整面象限为 4，粗细子面为 0–3。
- `f.ghost` 索引本卡紧凑幽灵表，`ghosts[f.ghost].local` 是远端局部号。`remoteId(f)` 返回 `offsets[f.peer] + ghosts[f.ghost].local`。本区叶号加 `base` 是当前布局的全局序号。旧 `peerBase` 仅两区有意义。静态对象不原位变更，重建后须重新获取视图。
- 两侧 `key(f)` 相同，`rectangle(f)` 在当前侧坐标中，邻侧需加 `f.shift(grid)`。周期自配对若未越过分区，不占跨区面表。分区所有权随重分区改变，键依赖晶格与当前叶划分。

计时用同一进程的同一组可见设备，每次执行一个命令。先分别预热，再轮换顺序运行。通过调度器限定实际可用的卡，以下编号为限定后的逻辑编号。省略输出目录时只测建网。若测文件写入，各次指定不同的新目录。

```bash
args=(--surface examples/wall.vtu --domain -2 -1.5 -1 2 1.5 1 --root-count 4 2 2 --level 5 --seed -1.9 -1.4 -.97 --periodic xz)
./build/arbormesh_multi3d --device 0 "${args[@]}"
./build/arbormesh_multi3d --devices 0 1 "${args[@]}"
./build/arbormesh_multi3d --devices 0 1 2 --host-staging "${args[@]}" --out example-multi
```

- `roots_s` 含设备选择和根网格准备。`balance_s` 含边界筛选与标记。`exchange_s` 是平衡轮次的传输墙钟，`halo_bytes` 是所有通道的逻辑有效载荷，主机中转需两段传输。`transport=peer-api` 只说明调用 peer API，驱动可能中转。代码不改全局 peer 开关。
- `adjacency_s` 为多卡局部面缓存构造，单卡沿用分类内查找。`classification_s` 包括边界标号、主机合并、上传最终幽灵叶与面表。`interface_host_bytes` 仅统计此步骤中主机边界数组数据量，不含种子和运行库开销。`build_s` 为建网，`total_s` 含读文件、可选写出和析构。
- Linux GNU/Clang 测试构建报告 `explicit_peak_bytes` 和 `allocation_calls`，只覆盖链接器可见的 cudaMalloc/cudaFree。该值不含驱动、上下文和库内部隐式申请。进程峰值 RSS 单位为 KiB。单卡结果不额外构造跨卡表，多卡额外成本保留在时间内。

### 加密后的可选重分区

`--rebalance` 在几何加密之后、跨区平衡之前读取各根子树叶数。参考 [p8est 的加权分区入口](https://raw.githubusercontent.com/cburstedde/p4est/master/src/p8est_extended.h) 和 [AMReX 的 SFC 映射](https://raw.githubusercontent.com/AMReX-Codes/amrex/development/Src/Base/AMReX_DistributionMapping.cpp)。目前假定卡能力相同，在保持根子树完整和 Morton 顺序的约束下最小化最重分区。二分容量上界，每轮贪心覆盖最长可行前缀，再回推切点，尽量保留旧分界。不能降低峰值时不移动叶。重新分配种子并发现通信邻居。

按连续区间搬运 Morton 码、层级和标志，所有目的卡接收完成后才交换数组。未变区间保留原数组。主机回退每个接收分区复用 1 MiB 传输区。统计输出 `max_refined_before` 和 `max_refined_after` 只表示平衡前的负载。`migrated_leaves` 及 `migration_peer_bytes`、`migration_staged_bytes` 只计跨卡迁移。`repartition_s` 包含计数、切点规划、迁移与同步。大子树仍可能限制平衡，初次加密可达到的规模也受原分区峰值限制。尚未按异构卡速度、可用内存或运动历史加权。

```bash
args=(--devices 0 1 2 3 --surface examples/wall.vtu --domain -1.2 -1.2 -1.2 2.8 2.8 2.8 --root-count 4 4 4 --seed 2.75 2.72 2.7 --periodic xz --level 10)
./build/arbormesh_multi3d "${args[@]}"
./build/arbormesh_multi3d "${args[@]}" --rebalance
```

四张 RTX 4090 D，一次冷启动对照，两例均生成 3,865,506 叶。平衡前的每卡峰值从 1,798,624 变为 557,764。最终分区从 3,865,206 / 121 / 149 / 30 变为 1,163,180 / 843,621 / 607,328 / 1,251,377。迁移 1,240,892 叶，耗时 7.17 ms。平衡阶段的逻辑交换量从 36,432 字节变为 3,389,808 字节。建网 341.3 和 348.6 ms，单次冷启动不证明有加速。保留为显式选项。

## 重复测试与规模回归

`multi_ibm_test --scale 12 1.5` 使用中心立方体、64 个根、X/Z 周期和立方域半宽 1.5，另三个规模的参数为 `9 2`、`11 2`、`12 2`。大规模验证在单卡参考中额外构造完整面表，需为此单独预留内存。验证进程的耗时和内存不能当作正常建网开销。所有例子均须先预留合适设备。

运行 `python3 tests/scaling_3d.py results/scaling --devices 0 1 2 3 4 5 6 7` 可依次生成 1、2、4、8 卡规模日志，传入实际已分配的卡号，至少两张。使用 `--app` 指向已编译的 arbormesh_multi3d。使用 `python3 tests/scaling_3d.py results/scaling --summary >results/measurements.csv` 汇总已完成的日志。该脚本只在明确指定设备时建网，默认使用 4 个规模，包括亿级大算例。

每组用一个进程，先预热一次，再 `--repeat 3`，每次均重新读取网格、构建树、执行平衡和分类并释放对象。未计磁盘导出。total_s 包含释放开销，build_s 不含读取和析构。weak 用一件连续长方体，x 轴长度随设备数增加，横截面固定，层级 10，根数为 4N × 4 × 4。每卡实际 882 万至 934 万叶。同一时刻的所有设备处理同一物体。CSV 列 owned、peak、calls 按分区号或逻辑设备号排列，以竖线分隔。

[首轮原始记录](multi-gpu-baseline.csv)为同一台 8 × RTX 4090 D、驱动 570.169、CUDA 12.9 构建、运行库 12.8、主机中转。每组取三次完整生成时间的中位数。第一版跟踪器在释放时持有跨设备互斥锁，可能高估多卡耗时。保留该组作为工程基线，后续比较需给出修正后口径。所有结论仅限该静态表面与验收程序。

## 初次加密前预测

`--predict-load` 在几何和可选的尺寸场准备好后，以等根划分分摊一次粗采样。每根最多 64 个虚拟小盒。计入相交、盒内物面尺寸与中心场值。按表面每层约四倍、体内每层至多八倍给后续最多三级赋权。主机仅收取根权重，再选择连续分区。该近似只决定所有者，分区内实际切分和补平衡后的子单元调用与原单卡相同的几何尺寸判定。预测量无量纲，不能当成叶数。

[四卡实测原始值](predicted-root-load.csv)沿用上面的偏置立方体命令，将层级改为表内值。sized 追加 `--feature-size --stable-contacts --gradation 1.4`。四组分别为无选项、仅预估、仅事后重分区和两者同时使用。每组追加 `--repeat 3`，下表为预热后完整生成墙钟中位数，单位 ms，未写盘。GPU 为同机四张 RTX 4090 D。

| 输入 | 总叶数 | 等根 | 仅预测 | 仅事后 | 组合 |
|---|---:|---:|---:|---:|---:|
| standard L10 | 3,865,506 | 29.04 | 43.03 | 43.90 | 45.14 |
| standard L12 | 62,053,629 | 262.43 | 171.49 | 193.62 | 191.99 |
| sized L8 | 316,681 | 8.86 | 18.05 | 18.11 | 18.23 |
| sized L10 | 5,061,526 | 22.48 | 41.67 | 50.46 | 45.50 |

standard L12 仅预测将初次细分最大单卡叶数从 28,773,278 降至 10,735,520，显式申请峰值从 2,358,031,354 降至 860,216,870 字节。sized L10 从 5,060,463 降至 1,691,706 叶，峰值从 192,306,190 降至 64,681,024 字节，但边界增加后更慢。现阶段保留显式开关。对运动算例应分别估计旧分界增量负载、跨区面数量和迁移成本。
