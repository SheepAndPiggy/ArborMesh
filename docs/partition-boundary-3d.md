# 三维分区边界压缩与跨卡复核

## 复现输入

启用 BUILD_TESTING 并构建 arbormesh_multi3d、multi_ibm_test、window_ibm_test。仅在分配好的两张空闲 GPU 上执行。以下两个运行分别使用 CUDA peer 复制接口与强制主机中转。设备序号按已分配的可见列表解释。

```bash
args=(--devices 1 0 --surface examples/wall.vtu --domain -2 -2 -2 2 2 2
      --root-count 4 4 4 --seed -1.8 -1.8 -1.8 --level 9 --periodic xz --repeat 2)
compute-sanitizer --tool memcheck --error-exitcode 45 ./build/arbormesh_multi3d "${args[@]}"
compute-sanitizer --tool memcheck --error-exitcode 45 ./build/arbormesh_multi3d "${args[@]}" --host-staging
./build/multi_ibm_test
./build/multi_ibm_test --scale 9 2
python3 tests/locality_3d.py fixed
./build/window_ibm_test fixed
```

## 定位

5486910 在两张 RTX PRO 6000 Blackwell Server Edition、驱动 590.48.01、CUDA 12.9 静态运行库、sm_120 的环境中出现非法访问。最初出现在跨 NUMA 的物理卡 2 和 5 上。在 0 和 5 上重现，强制主机中转也失败。两方向传输的拆分键分别为 14,208 字节，逐字节回读与发送端一致。不同流、显式开启 peer 访问和同步复制的独立数据往返也一致。单卡分区内的拆分、排序、合并和排放均通过内存检查。

Compute Sanitizer 的第一处错误是在使用 Export 谓词的 DeviceSelectSweepKernel 内越界写共享内存，随后出现读取错误。仅从 cudaFree 报告的错误无法定位到这一操作。该现象限于这组编译和输入，不能据此判断所有 CUB 或同类设备存在问题。

## 修复和结果

每线程计算一个边界条件，每束用 ballot 写一个 32 位掩码和一个计数。对计数做前缀和，按位内序号直接写出有序边界叶。末尾不足 32 个叶时无效线程仍参加 ballot，不读取输入。对各目标只过滤首次得到的紧凑表。逐轮尺寸平衡和直接平衡共用这条路径。

修复后的两卡程序通过两种传输方式的百万叶 memcheck，对应 1,017,920 叶和合计 28,416 字节拆分要求。完整分区的 34 项对照、窗口序列及带尺寸场序列都通过。更大一级以 `multi_ibm_test --scale 12 1.5` 逐叶核对 105,506,864 个单元和 51,476 个跨卡子面。

同一双卡环境，把上面的域半宽改为 1.5，种子改为 (-1.4, -1.4, -0.9)，层级为 12，去掉检查器并预热后测五次。逻辑传输量均为 274,240 字节。peer API 和主机中转的中位数分别为 0.228 与 0.227 ms，完整静态建网为 93.06 与 92.65 ms。数据量小，未见明确的传输加速。peer API 统计不证明实际物理链路或带宽。

另一台四张 RTX 4090 D 的机器使用 1m 运动输入和窗口，L9、L11、L12 三组更新中位数由 6.91、12.14、20.97 ms 变为 6.80、12.45、21.04 ms。保留改动的依据是修复可复现的越界问题。

## 动态分区的跨设备生命周期

在带迁移报告的四卡变形试验中，memcheck 将 28 处潜在释放后访问指向旧叶的 Morton 码、层级、标记和区域四列的跨卡复制。旧实现只在比较工作线程之间会合。补齐接收流同步后，此类报告消失。另一方面，initcheck 在私有池指针参与跨设备复制时仍报硬件异常。仅一端换成普通显存也未通过，双方均使用普通显存或强制主机中转时通过。此现象在 RTX PRO 6000 Blackwell、590.48.01、CUDA 12.9 静态运行库和 Compute Sanitizer 2025.4.1 上观察到。仅凭这些复现不能断定是驱动还是检查工具自身的问题。

动态工作区继续利用本地私有池。每个接收分区在本卡和每个实际通信的源卡上各保留一个 1 MiB 普通显存块。发送流打包后记录就绪事件，接收流等待、复制、记录读完事件，再写入自己的目标数组。下一次覆盖发送块必须等待读完。每个阶段包括变化报告都在各设备的流完成后才允许销毁旧布局。跨卡缓冲在本地池之外，计入显式分配。四卡全互连时每卡最多增加 4 MiB，随通信伙伴数增长。静态路径继续直接复制。未启用跨卡访问或指定主机中转时不分配这些块。参考 [NVIDIA 设备可见范围与流顺序分配](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#device-accessibility-for-multi-gpu-support)和[跨设备事件等待](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__STREAM.html)。

用前文生成的 fixed 目录，四张已分配的可见卡执行以下命令。检查进程返回值和末尾报告。对支持 peer 的首尾两卡，multi_ibm_test 额外覆盖非对齐起点、两个完整块、短尾和立即复用。窗口测试同时验证强制中转和设备自动选择时的分区迁移。

```bash
for test in multi_ibm_test window_ibm_test; do
  input=()
  if [ "$test" = window_ibm_test ]; then input=(fixed); fi
  for tool in memcheck initcheck; do
    compute-sanitizer --error-exitcode 33 --tool "$tool" "./build/$test" "${input[@]}" || exit 1
  done
done
for level in 9 11; do
  ./build/arbormesh_multi3d --devices 0 1 2 3 --predict-load --changes --window-roots auto \
    --domain -4 -4 -4 12 8 8 --root-count 16 12 12 --seed -3.5 -3.5 -3.5 \
    --level "$level" --periodic xz --surface fixed/moving.vtu --surface fixed/1m.vtu \
    --deform fixed/move.txt || exit 1
done
```

独立构建的修复版在上述四卡上通过 34 项同网格对照、分块回读、窗口更新和两项内存检查，窗口另通过 synccheck。[两轮计时](peer-fixed.csv)以 5c123a4 为 peer-original，修复版为 peer-stage-run。物理卡为 0、1、2、3。第二轮反转版本和层级顺序。每档构造和 32 次更新的网格规模、增删、分类变化、比较量、界面和通信字节均一致。跳过首个周期后的 24 步分别取中位数，文件输出关闭，时间单位为秒。peak_bytes 为每卡显式分配峰值，rss_kib 为主机常驻内存峰值。

L9 约 105 万叶，两轮整步从 3.91、3.75 ms 变为 4.03、4.50 ms。L11 约 1,691 万叶，从 7.37、7.19 ms 变为 7.90、7.82 ms。平衡交换约从 0.11 增至 0.32 ms。采用这一版本的依据是明确的数据生命周期和跨设备检查结果。后续应利用已有阶段同步批量交换小包，减少每包切换设备和记录事件的代价。

## 同一轮的边界数据与拆分请求

以上可靠性修复让每个跨卡包都需要切换设备和记录事件。[CUDA 批量传输建议](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device)提供了减少小包开销的思路。ArborMesh 仍按有向伙伴区分数据，利用已有阶段结束条件交接缓冲。

1. 每个发送端用一个额外的 1 MiB 普通显存区依次准备放得下的包。写入与当前轮生成边界或拆分请求在同一流进行。所有生产者完成后才进入接收阶段。
2. 只在接收端这一轮的输入都已准备、且合计不超过接收缓冲容量时，直接在缓冲中标记平衡或合并请求。其他情况先汇入独立数组，避免分块传输覆盖已收到的数据。大包继续按事件交接。下一次写入必须等本轮使用者完成。
3. `balance_peer_bytes` 与 `balance_host_bytes` 加起来等于 `halo_bytes`，分别按 CUDA peer 复制接口和显式主机中转统计。`posted_peer_bytes` 为前者中已提前准备的部分。`migration_peer_bytes` 与 `migration_staged_bytes` 只计重平衡时跨卡迁移的三列数据，共 10 字节每叶。报告比较和运动前的主子树复用另计。准备开销计入 balance_s，比较时对每帧的 balance_s 与 exchange_s 先求和再取中位数。

### 容量边界和复核

用两张、四张已分配的卡分别执行 `./build/multi_ibm_test --wide-halo`，另用主机中转硬件验证。间隔 0.002 的两平板靠近分区分界，XY 周期、L9。079 四卡运动帧为 1,018,788 叶，逐个核对 221,526 对跨卡子面。其中 2,913,536 字节使用已备好的包，20,940,480 字节分批传输。052 六卡同一物理帧为 223,132 对跨卡子面，显式中转 24,128,416 字节。两台的叶与区域都与完整单卡参考相同。常规多卡测试还覆盖填满后拒绝新包、空间不足时拒绝大包后继续接收小包、反序读取、混入分批传输和一字节尾部复用。079 的大平板、标准和尺寸场窗口、常规分区测试分别通过 memcheck、initcheck、synccheck。

### 计时与实际传输路径

[计时表](moving-peer-exchange.csv)沿用[相连物面的摆尾输入](connected-window.md#尺寸场跨越分界时的逐轮复核)。bounds 为 c18d8cf 的网格代码，mixed 为新版本。direct-inbox 组未启用尺寸场，inbox 为仅改逐轮边界接收的中间版本。051 三卡与 052 六卡均显式中转，079 四卡使用 CUDA peer 接口。L9 长度 192 的 079 测试，包含尺寸场和变化报告。

| 顺序 | 平衡加交换，旧 → 新 ms | 整步，旧 → 新 ms |
|---|---:|---:|
| 先旧后新 | 14.94 → 11.34 | 26.77 → 22.25 |
| 先新后旧 | 13.07 → 11.64 | 23.83 → 22.76 |

未启用尺寸场时，079 同一长度的平衡加交换从 1.10、1.13 降到 0.98、0.95 ms。整步一轮从 6.57 增至 6.75 ms，另一轮从 6.90 降至 6.56 ms。主机中转硬件没有稳定收益。

将生成命令改为 `python3 tests/tail_locality_3d.py steady --lengths 4 --cycles 63`，固定 L8、四卡、XZ 周期、稳定接触、增长率 2.5，在预测与报告之外增加 `--rebalance`。分别执行默认路径及 `--host-staging`。构造和 512 次更新逐帧网格与报告统计相同。首次运动只有 52 个采样方向复用静止候选，后续固定为 68。第 16 步之后四卡逐相位显式存活字节和内存池保留量不再增长。单卡保留池均为 32 MiB。默认路径中位数 18.01 ms，强制主机中转 16.53 ms。

对上述 L8 参数用 33 帧短轨迹进行额外 Nsight Systems 跟踪，未并入正式计时。079 的 0 至 3 号设备相互查询均支持读写，但 6,030 次 cudaMemcpyPeerAsync 的调用关联到 6,030 次 D2H 和 6,030 次 H2D，两方向各 111,286,310 字节。该环境的 peer 接口调用没有提供直接链路传输证据。程序未改动进程全局的 peer 开关。

## 验证实际的设备间传输

在可用的构建和驱动环境中，按 [NVIDIA 的虚拟内存管理说明](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)单独映射每张卡的发送缓冲。源卡可以读写，选定列表中有互访能力的接收卡只能读。映射由缓冲所有者持有，最后一次使用后解除。既不切换进程全局互访状态，也不把整个网格分配池暴露给其他设备。

找不到 CUDA 驱动开发库、设备或驱动不支持映射、分配或设置访问失败时，保留普通显存缓冲和原有跨卡传输。没有互访能力时仍显式走主机中转。`--host-staging` 可以强制使用主机。平衡的 `balance_peer_bytes` 包括映射和普通 peer API 路径，`mapped_peer_bytes` 是通过映射读取的准备包字节数。`mapped_reserved_bytes` 是每设备由驱动单独保留的映射容量，不在运行时分配跟踪器的 explicit_peak_bytes 和私有池中。逻辑有效上限为 1 MiB，079 按 2 MiB 的最小粒度分配。

### 复现

在空闲的四卡节点，沿用上节的输入生成器，默认生成 33 帧。跟踪和正式计时单独运行。以下脚本使用 Nsight Systems 2025.5.2 的 SQLite 表。

```sh
python3 tests/tail_locality_3d.py tail --lengths 4
nsys profile --trace=cuda --sample=none --cpuctxsw=none -o peer \
  ./build/arbormesh_multi3d --devices 0 1 2 3 --level 8 --periodic xz \
  --domain -8 -4 -4 6 4 4 --root-count 14 8 8 --seed 3.4 3.4 -3.4 \
  --surface tail/4/body.vtu --deform tail/4/motion.txt --window-roots auto \
  --predict-load --changes --rebalance --feature-size --gradation 2.5 --stable-contacts >peer.log
nsys stats --report cuda_gpu_mem_time_sum --format csv peer.nsys-rep
python3 tests/peer_trace_3d.py peer.sqlite peer.log
```

079 的四卡组为 0 至 3，拓扑标为 NODE，双向读写能力查询均为 OK。a590ac7 的 6,030 次 peer 接口调用均记录为主机中转。新版本的 5,484 次映射传输由工具记录为 Peer-to-Peer，共有 12 个有向设备对，每对 457 次，合计 81,950,352 字节，等于程序报告的映射量。另有 546 次普通跨卡复制，两段分别为 29,335,958 字节。这个阶段的静态背景、过大报文、迁移和变化比较仍可能中转。脚本只检查直接传输总量下界，不能仅凭总量把任意一条传输归属到某个阶段。旧跟踪与新日志交叉输入会被拒绝。

### 前后对照

[计时与显存](mapped-peer-balance.csv)中 mixed 为 a590ac7，mapped 为启用映射的实现。079 的四卡 L9 长度 192、带尺寸场摆尾，按先旧后新和反序两轮进行。交换中位数分别从 2.16 到 0.56 ms、2.18 到 0.57 ms。整步从 22.44 到 21.09 ms、21.13 到 20.23 ms。标准 IBM 同档交换从 0.153 到 0.024 ms，整步 6.57 与 6.59 ms，未见明确的整步收益。

同一 L8 的 512 次带重平衡更新，启用映射及强制主机中转分别为 15.89、17.50 ms。网格与报告逐帧对照相同，去掉首次建立静止候选的采样方向差异后，同一相位的工作量稳定。前两周期后四张卡的存活显存、池保留量与映射容量逐周期一致。独立编译无 VMM 的后端后在 079 验证窗口与 34 组同网格对照，映射量为零。052 六卡使用主机中转，079 四卡的窗口、百万叶平板、混合大包及分区回归通过 Compute Sanitizer 2026.3.0 的 memcheck、initcheck 和 synccheck。

## 映射区间传输与首次分区

在上述每卡映射内，前 1 MiB 用于同轮准备包，后面的空间按接收分区等分并对齐。每张接收卡只使用发送端分配给自己的区间。分区迁移、旧布局对照、子树复用和大包传输都按该区间切块，沿用发送就绪与接收完成事件。每卡请求 2 MiB 并按硬件粒度取整，079 的实际映射仍为 2 MiB。没有可用映射时保留上一版的普通显存及主机路径。动态区域建立前先构造静止背景，随后把通信缓冲交给活动区复用。

`mapped_peer_bytes` 表示提前准备的映射流量。`mapped_range_bytes` 是额外映射的分块流量，可能包含迁移、复用和报告对照，不能全部归入平衡。按上一节的 L8 命令在 079 做 33 帧对照，查询结果如下。所有卡的驱动、可见列表和时序输入相同。只统计卡间复制，主机侧合并、报告下载和文件输入仍有主机传输。

| 实现 | 直接传输次数 | 直接字节 | 仍由驱动中转的逻辑字节 |
|---|---:|---:|---:|
| a590ac7 | 0 | 0 | 111,286,310 |
| fa55447 | 5,484 | 81,950,352 | 29,335,958 |
| 试验版，仅动态区分块 | 5,869 | 109,583,494 | 1,702,816 |
| 复用背景映射的版本 | 6,035 | 111,286,310 | 0 |

最后一行的映射量包括平衡 82,996,848、迁移 17,144,570、比较 11,144,892 字节。12 个有向卡对都有实际记录。另测两片平板的混合传输，四卡移动帧的提前准备量为 2,913,536 字节，分块映射为 20,940,480 字节。无驱动后端构建、三卡和六卡主机中转、四卡三项 CUDA 检查、两档大规模九帧参考均通过。

[动态计时](peer-window-traffic.csv)的 all-dynamic 为保留版本，mapped 为 fa55447。079 四卡重复 512 次更新，对照强制主机中转。前两周期后，四卡存活字节、池保留量、映射量和显式峰值按同相位复查不再增长。更新中位数分别为 17.94 和 19.92 ms。L9、长度 192、开启重平衡的摆尾两轮，旧版为 20.63、21.31 ms，新版为 21.74、21.38 ms。该输入中改善的是路径和缓冲复用，整步没有稳定加速。

### 一次性静态建网

不为只用一次的静态网格新建映射。测试时固定四卡及以下参数，分别用 L6、L9、L12。每个进程预热一次，再测五次新建网格。带尺寸场的额外一轮使用 L6、L9，追加 `--feature-size --stable-contacts --gradation 2.5 --rebalance`。

```sh
./build/arbormesh_multi3d --devices 0 1 2 3 --surface examples/wall.vtu \
  --domain -1.5 -1.5 -1.5 1.5 1.5 1.5 --root-count 4 4 4 --seed -1.4 -1.4 -.9 \
  --level 12 --periodic xz --repeat 5
```

[静态对照](peer-static-cost.csv)中 arena 为一次性也申请映射的试验版本。105,506,864 叶时 build_s 中位数由 68.47 增至 82.72 ms，反序由 67.94 增至 83.69 ms。24,592 叶时由 3.64 增至 20.34 ms。取消这一配置后，大档复测为 67.51 ms，同轮旧版 66.24 ms。独立静态建网仍支持多卡，不能将上表动态路径的直接字节比例用于它。

## 分区工作线程的临时显存

线性树数组已使用每卡的私有池，但默认执行策略下，筛选、前缀和、归约、排序及去重仍能反复申请临时分配。参考 [NVIDIA 的 Thrust 临时分配器示例](https://github.com/NVIDIA/cccl/blob/main/thrust/examples/cuda/custom_temporary_allocation.cu)、[流顺序分配](https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-1/)和 [par_nosync 的同步约定](https://github.com/NVIDIA/cccl/blob/main/thrust/thrust/system/cuda/detail/par.h)。同一设备上每个分区的工作线程通过同一条默认流提交操作。操作在主机端释放临时指针之后，下一个使用者也在同一条流上排队。读取计数和跨卡交换的必要等待仍然保留。未进入分区工作区或设备不支持内存池时，继续使用原执行策略。

仅改用池分配后，四卡 L9 标准网格的短测从 5.01 到 4.93 ms，反序从 4.39 到 5.75 ms。追踪中 767 和 1,279 字节的分配分别有 1,488 和 1,400 次。进一步让每个分区复用一块按需求增长、最多 256 KiB 的临时空间。超过上限的请求和嵌套请求单独向池申请。大排序的临时空间用完即还给池。测试专门核对嵌套请求不覆盖外层内容、释放顺序、超过上限后再次复用和写入结果。

用[分离物体](separate-windows.md)的 1m、L9、四卡、33 帧标准命令，在 node079 单独用 `nsys profile --trace=cuda --cpuctxsw=none --sample=none` 前置运行，随后用 `nsys stats --report cuda_api_sum` 比较次数。加 `--cuda-memory-usage=true` 可另查分配大小。采集追踪时的耗时不参与性能比较。

| 实现 | 普通申请 | 池申请 | 两类申请合计 | 流同步 | 内核提交 |
|---|---:|---:|---:|---:|---:|
| 9541215 | 4,072 | 12,942 | 17,014 | 7,987 | 14,495 |
| 仅使用池 | 652 | 16,362 | 17,014 | 5,887 | 14,495 |
| 复用临时空间 | 652 | 12,970 | 13,622 | 5,887 | 14,495 |

三次追踪均含 448 次设备间直接复制，共 2,259,248 字节，与程序报告一致。新路径保留的四个缓冲在工作区销毁时释放。普通和异步释放合计与申请数相等。

[更新分项与内存](worker-scratch.csv)沿用分离物体的输入与硬件。islands 为 9541215，cache 为复用临时空间的程序。a 为先旧后新，b 为先新后旧。051 选卡 0、1、2、4，079 选卡 0 至 3。field 和 sz 对照启用尺寸场。长测把输入生成参数换为 `--cycles 63`，舍弃构建和首个周期后共 504 步。以下为四卡更新中位数，单位 ms。

| 节点、模式、层级 | 步数 | 旧 → 新 | 反序旧 → 新 |
|---|---:|---:|---:|
| 051 标准 L9 | 24 | 6.24 → 5.44 | 7.23 → 5.11 |
| 051 标准 L12 | 24 | 22.47 → 22.16 | 21.47 → 20.30 |
| 051 尺寸场 L9 | 24 | 15.34 → 13.39 | 15.72 → 13.60 |
| 051 尺寸场 L11 | 24 | 24.17 → 22.37 | 23.95 → 21.48 |
| 079 标准 L9 | 24 | 4.28 → 4.93 | 4.33 → 3.98 |
| 079 标准 L12 | 24 | 15.86 → 15.03 | 15.73 → 15.89 |
| 079 尺寸场 L11 | 24 | 19.37 → 16.57 | 19.25 → 17.14 |
| 079 标准 L9 | 504 | 4.87 → 4.26 | 4.42 → 3.76 |
| 079 尺寸场 L9 | 504 | 13.29 → 10.47 | 13.32 → 12.33 |

079 标准短测存在退化。长测逐帧核对两版的叶数、变化量、分类量、迁移和通信量。两周期后同相位的显式存活字节、池保留量及显式峰值均无增长。另以相连的 4 段摆尾尺寸场算例对照 512 次更新，使用映射与强制主机中转的四卡计数一致，更新中位数分别为 14.67 和 14.70 ms。按[收缩测试](locality-3d.md)运行两次大幅缩小的 11 帧输入，051 的四张卡池保留量从峰值 448 回落到最终 32 MiB，079 从 448 回落到 64 MiB。

两台四卡上的常规分区、窗口、错误回退和显存检查通过。079 另核对分离物体 1m 和 100m 两种模式各九帧，及百万叶大包的 memcheck、initcheck、synccheck。实测使用 CUDA 12.9。CUDA 13.4 交叉编译了所改 CUDA 单元，仍有既有的 double4 弃用提示。
