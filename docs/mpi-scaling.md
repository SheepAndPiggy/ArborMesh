# 跨节点静态 IBM 的测试

## 复现条件

每项由同一个 MPI 通信器生成一张三维网格。单秩使用相同 MPI 程序。两节点同为 RTX 4090 D，驱动为 550.67 和 570.169。构建使用 CUDA 12.9、GCC 12、Release、sm_89、`BUILD_TESTING=ON` 和 `ARBORMESH_ENABLE_MPI=ON`。Open MPI 4.0.3 使用主机中转和 TCP。单秩在第一台运行，多秩在两台均分。启动时检查可见卡的显存、利用率和进程，同一节点可能有其他作业。

沿用[启动与分配方式](mpi-ibm-3d.md#验收)。以下命令假设已经分配设备，共享相同工作目录，运行前替换主机名和进程数。尽量让每个进程只看到一张不同的 GPU。`--repeat 5` 每次在同一组进程内先预热一次，之后五次各自重读物面、重新构建并释放网格。计时不建完整单卡参考。

```bash
cmake --build build-mpi -j 2 --target arbormesh_mpi3d mpi_ibm_test
export TMPDIR=/tmp
run=(mpirun --bind-to none --mca pml ob1 --mca btl self,vader,tcp --host nodeA:2,nodeB:2 --map-by slot -np 4)
app=./build-mpi/arbormesh_mpi3d
for spec in '9 2' '11 2' '12 2' '12 1.5'; do
  read -r level h <<< "$spec"
  "${run[@]}" "$app" --surface examples/wall.vtu --domain -"$h" -"$h" -"$h" "$h" "$h" "$h" \
    --root-count 4 4 4 --level "$level" --seed -1.4 -1.4 -.9 --periodic xz --repeat 5 > "L${level}-${h}.log"
  "${run[@]}" ./build-mpi/mpi_ibm_test --scale "$level" "$h"
done
n=4
python3 -B tests/scaling_mpi_3d.py --plate "$n" > "plate-$n.vtu"
"${run[@]}" "$app" --surface "plate-$n.vtu" --domain 0 -2 -2 "$((4*n))" 2 2 \
  --root-count "$((4*n))" 4 4 --level 10 --seed .05 -1.8 -1.8 --periodic xz --repeat 5 > weak.log
python3 -B tests/scaling_mpi_3d.py --repeat 5 L9-2.log L11-2.log L12-2.log L12-1.5.log weak.log > times.csv
```

`mpi_ibm_test --scale` 的参考进程另外需要容纳完整树、全量面表和下载的所有列。选择空闲且有足够容量的卡，先核对小档。四卡参考检测的叶数依次为 1,017,920、16,124,088、59,187,304 和 105,506,864。对应跨区面为 10,740、42,876、77,244 和 102,924 对。四档逐叶和逐面通过。居中立方体在这四个分区上的跨区面均为等层，悬挂面由[偏置长方体及非均匀分区验收](mpi-ibm-3d.md#验收)覆盖。

## 集中合并的基线

[逐次记录](mpi-central.csv)来自 `191dbae` 加入重复计时和分配跟踪后的程序。强扩展后缀 m、t、f、h 依次对应上面的层级和域半宽组合。w 表示弱扩展，随秩数沿 X 加长同一个物体。中间两位数字为各节点秩数，首段标识分批测量。每组取五次 `build_s` 的中位数，包含设备选择和 MPI 构建阶段，不含文件读取、导出、析构和启动器。各阶段取最慢进程，不能相加。`total_s` 另含读取和本机设备定位。静态 IBM 没有运动粗化、迁移或供体搜索。RSS 为单进程累计高水位，`explicit_peak_bytes` 只包含链接器拦截到的申请，不含驱动及未拦截的运行库显存。各秩数据以竖线分隔。

| 网格 | 1 秩 ms | 2 秩 ms | 4 秩 ms | 6 秩 ms |
|---|---:|---:|---:|---:|
| 1,017,920 叶 | 4.132 | 11.312 | 13.805 | 17.762 |
| 16,124,088 叶 | 32.748 | 32.888 | 43.198 | 57.496 |
| 59,187,304 叶 | 105.147 | 79.525 | 85.232 | 108.106 |
| 105,506,864 叶 | 217.808 | 124.937 | 121.342 | 150.023 |
| 长板，每秩平均 882 万至 932 万叶 | 18.529 | 24.659 | 35.654 | 47.217 |

亿级静态网格从单秩到 2、4、6 秩的加速比分别为 1.74、1.79、1.45，效率约 87%、45%、24%。各秩中的最大显式峰值为 2,743,178,484、1,372,618,756、686,822,500、687,334,106 字节。六秩的最大分区仍有 26,376,697 叶。集中合并从双秩 32.09 增至四秩 64.64 和六秩 94.67 ms，包含边界传输、主机建表和同步。投入更多设备没有持续提高性能。弱扩展效率按单秩时间除以各档时间，2、4、6 秩约为 75%、52%、39%。
