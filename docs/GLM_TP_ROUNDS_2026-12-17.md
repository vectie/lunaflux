# GLM 5.3 Flash 双机解码与通信复核 · 2026-12-17

## 四题日志解释了什么

同一对 Spark，TensorFold 1.2.2 的两个旧可执行文件 SHA-256 均为
`57894967f6466b83928ffcb675ac679c4cca2155506b986b13e41e2bf903e79d`。
这与 LunaNexa 的 GLM_LUNAFLUX_CUTOVER 记录一致。部署基于
[TensorFold 00e7dddb](https://github.com/ashhart/TensorFold/tree/00e7dddbdb2dd0c481f3d7e8d850fa3e1f2e80b7)，含本地 dense BF16 兼容补丁。
代码按 .178 保留的构建目录阅读。两端均未重新启动旧引擎。旧服务日志明确报告
temperature 1、top_p 0.95、MTP + copies、524288 上下文和单 HCA RoCE。
以下摘录按题序、输入长度、输出长度和耗时匹配
[MoonTown 当时的原始响应](https://github.com/vectie/moontown/blob/68311da0/docs/project/spark-pilot/glm-results.json)
中的 tf 组。四次均未命中提示缓存，思考强度均为 low。

| 任务 | 输入 | 生成 | 验证轮 | 接受 / 候选 | 首 Token 秒 | 解码秒 |
|---|---:|---:|---:|---:|---:|---:|
| 严格过半 | 61 | 153 | 63 | 90 / 137 | 0.687 | 5.440 |
| 闭区间相交 | 62 | 40 | 10 | 30 / 35 | 0.357 | 0.916 |
| 保证比例 | 84 | 252 | 122 | 130 / 198 | 0.406 | 9.325 |
| 真实临界 | 94 | 325 | 159 | 165 / 262 | 0.371 | 12.340 |
| 合计 | 301 | 770 | 354 | 415 / 632 | 1.821 | 28.021 |

接受率 65.66%。每轮生成量按全部生成量除以轮数为 2.18，扣除四个首 Token 为 2.16。
28.021 秒除以 354 约为 79.2 ms/轮，包含起草、验证及调度。历史 LunaFlux final 是
65.251 秒 / 771 ≈ 84.6 ms/Token，包含预填充。统计边界不同，不能用两数之差标注网络开销。
即使剔除正文为空的闭区间题，仍是 730 / 344 ≈ 2.12。旧四题并未按相同随机种子做双后端消融。
另一条旧记录对同一 157 Token 贪心输出关闭和打开草稿分别耗时 9.143 秒和 5.581 秒，
输出摘要相同。它证明该例有收益，不能预测每道题加速 2.18 倍。

## 从源码追到运行路径

- TensorFold 的 zig/src/families/glm/cuda_lanes.zig 中 model 配置、verify、keep 和 draft
  把候选、主模型验证和状态提交分开。cuda_engine.zig 的 draft 路径调用 MTP 头。
  core/lanes/engine.zig 的 conclude 用 accept.zig 中的 acceptPath 沿目标模型实际选中的
  Token 匹配，保留连续命中的路径。计数先于思考预算、循环和停止截断。server/chat.zig
  在完成时输出收集的生成量。首 Token 和截断使生成量不必等于轮数加接受量。
  日志没有把 415 个已接受候选按预测头和历史复制分开。
- [LunaFlux 的 GLM 服务](../cmd/glm_service/worker.mbt)按帧提交并等待双端完成。
  [当前 GLM 计划](../cmd/glm_service/plan.mbt)只实例化主干范围。已有
  [贪心前缀验证](../engine/greedy_verification/prefix.mbt)和串行状态恢复逻辑，
  该路径没有接入在线 GLM 随机采样。多请求批处理与单条序列验证多个候选是两件事。
- TensorFold 的 cuda_moe.zig 中 fill 在本地把路由和共享专家输出合并成一行 F32，
  cuda_forward.zig 的 whole 每层在注意力和 FFN 后各做一次 gather，再进行后处理。
  cuda/tp_group.zig 的 allGather 在双方建立快速通道且满足尺寸时走 cuda/roce.zig，
  超出条件仍可走 NCCL。日志报告最大 4096 KiB 分片，不能由初始化日志断言每次都命中。
  在一行、4096 隐藏维度下，单个 FFN 局部结果为 16384 字节。多行验证会改变每次的大小。
- LunaFlux 的 [GLM MoE 构造](../integration/glm53_packed_expert_upload/moe_block.mbt)
  在双机上已将两个归约合并成一次。[拼接布局](../integration/packed_expert_mlp/program.mbt)
  保留八个路由专家和一个共享专家的 F32 部分结果，每行 147456 字节。两种方案的加法顺序和舍入位置不同。
  [输出端](../compiler/parallel_ir/vocabulary_publication.mbt)按四槽完整交换，单请求也发
  4 × 77440 × 4 字节。直接缩小通信计数还会改变接收缓冲区的 rank 步长。

## 实际计划的通信量

使用独立诊断二进制 `4aae17cd5547ab3eaeeb8970756612b7fd9b4b65f4796006d63c9f9ce0b7fa6b`
读取两台机器的部署配置和模型文件。只在临时副本中改变选项，未替换服务或热切换精度。
[两端实测计划输出](GLM_TP_PLANS_2026-12-17.txt)。数字为**每个 rank 每个单行步骤的集合操作输入字节**，
不含协议、接收、底层算法额外传输和控制消息。不得当作实际链路流量或耗时。

| 计划 | 注意力 | FFN | 固定词表 | 合计 | 降幅 |
|---|---:|---:|---:|---:|---:|
| 现网 F32 | 737280 | 6242304 | 1239040 | 8218624 | — |
| 仅本地 BF16 合并 | 737280 | 393216 | 1239040 | 2369536 | 71.17% |
| 同时使用 BF16 投影 | 368640 | 368640 | 1239040 | 1976320 | 75.95% |

三者均有 90 次归约和一次词表收集。TensorFold 的本地 F32 合并与表内 BF16 候选不等价。
若只仿照 TensorFold 将每层九路结果先在本机相加并保留 F32，其余布局不变，
理论输入为 737280 × 2 + 1239040 = 2713600 字节。这个估算没有对应的实测计划，
且加法顺序变化仍需数值验证。
按 200 Gb/s 理想线速单纯换算这些输入，首尾两行只差约 0.25 ms，不是实测节省。
[前次约 2.12 Gb/s 的窗口平均值](https://github.com/vectie/moontown/blob/68311da0/docs/project/spark-pilot/glm-cdf.md)
无法判断小消息延迟、两端到达时间差或等待。应记录两端同一步的就绪、提交和完成时间。
不要以提高带宽占用率作为目标。

```sh
# 使用自有模型目录与匹配的清单。分开核对计算计划和内存计划。
glm_service traffic "$KERNEL_ROOT" resident.json
glm_service plan "$KERNEL_ROOT" resident.json
```

仅本地合并候选在副本中设置 `moe_reduction=local-combined-bf16`，第二个候选另设
`projection_reduction=bf16-after-round`。所有运行测试均需该方案专门导出的两端 AOT。
不得把这些临时配置用于现网旧模块。

## 建议的验证顺序

1. 先按固定长度、固定种子对比两端基线与本地合并。保留 F32 的本地合并值得单独开发。
   BF16 候选要分别验收答案、分布与延迟。更少字节并不能保证更快。
2. 同时准备同序列多行验证，先用历史后缀提供候选，目标模型按各个真实位置独立采样。
   首个不匹配即停止，跨两端只提交接受的缓存与递归状态。验证拒绝、部分命中、全中、
   停止词、取消、重启和多请求并发。每轮报告接受量、回滚成本和每个已交付 Token 的时间。
3. 再装 MTP。原模型索引中第 45 层有 3481 个条目，读取 103–106 和输入尺度文件的
   safetensors 头得到 4446541184 字节，约 4.14 GiB。现网 100 GiB 每端计划余量约
   344.54 MiB。存储大小不等于显存大小，仅等分也超出当前两端合计预算余量。
   先规划权重分片、复用工作区和回滚空间。保持 524288 上下文与 32768 输出上限。
4. 只有时间线证明通信是主要瓶颈后，再评估小消息直写。单独对比 NCCL 和直接写入，
   不与草稿机制或舍入策略同时切换。思考预算也独立评测，不能仅用截断代替完整回答。
