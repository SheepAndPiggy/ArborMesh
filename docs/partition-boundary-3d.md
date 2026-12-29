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
