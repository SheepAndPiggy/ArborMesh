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
