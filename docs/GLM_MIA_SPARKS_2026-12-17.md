# GLM 5.3 Flash 双 Spark 对照 · 2026-12-17

**先量清楚无草稿的单步耗时，再看一轮能多交付多少 Token。** 上次记录的 2.18 Token/轮不能当作 2.18 倍加速。增加验证行会增加专家计算和交换，起草和回滚也要时间。本文对照公开源码、作者实验和本地历史数据，未在生产机器上安装第三方软件或切换权重。

## 把版本、负载和时间口径分开

[MiaAI-Lab 的 main 快照][repo] 为 6c55c20d。README 开头仍写 1.1.9 和 121 个补丁。[脚本][cfg] 锁定 TensorFold 1.3.0 的 81de26f6，当前 [补丁目录][patch] 有 16 个补丁。11 月 20 日更新引擎后追加的 0014–0016 涉及候选索引、FP8 页和分片 KV，作者说明这三项当时只在另一种 GPU 上验证。11 月 21 日修正了关闭 L2 预取的开关。没有找到该最终组合重跑全部测试的记录。[变更日志][change]

| 记录 | 条件 | 单路 Token/s | 多路总 Token/s |
|---|---|---:|---:|
| [本地 LunaFlux][local] | NVFP4，四题串行，771 Token / 65.251 s | 11.82 | 未测此组 |
| [本地 TensorFold 1.2.2][local] | 同一 NVFP4，MTP 加历史复制，770 / 29.845 s，含一次空答 | 25.80 | 未测此组 |
| [Mia 11 月 4 日 sparkDash][bench] | EXL3 4 bpw，散文，T=0.7，开启思考，解码 | 47.8 | 四路 87.3 |
| [Mia 同日自测][bench] | 相同旧镜像，固定散文，贪心，关闭思考，解码 | 38.4 | 四路 79–81，八路 105–106 |

另据 [Mia 11 月 20 日 1.3.0 记录][change]，贪心、DFlash2、八槽服务测得 39.5 Token/s、3.0 Token/轮。未列活跃流数，不能据槽数推算八路吞吐。本地两行是端到端总生成量，含预填充和隐藏推理。近期 [LunaFlux 完整 brief 重放][brief] 的四题中位数为 35.413 秒，累计 11.41 Token/s，提示和输出长度已变。单纯缩短回答就能改变四题耗时。

[本地部署][pair]为四槽、524288 上下文、32768 输出，latent BF16。Mia 的 11 月 4 日镜像为八槽、1048576 上限、FP8 分页 KV、Q8 稠密层和输出头、4 位 DFlash2。[当前默认参数][cfg]为四槽、BF16 输出头、关闭思考、KV 分片关闭。不要把旧镜像和当前脚本当成同一个基线。

## 最有价值的同组对照

[11 月 3 日草稿实验][draft]，同一套旧版测试，非 1.3.0 新成绩。四路列是总吞吐。

| 起草方式 | 单路 Token/s | 四路 Token/s | 单路 ms/轮 | Token/轮 |
|---|---:|---:|---:|---:|
| 关闭 | 26.57 | 26.40 | 36.46 | 1.004 |
| MTP | 37.47 | 57.60 | 47.37 | 1.866 |
| DFlash2 4 位 | 37.73 | 69.79 | 52.64 | 2.083 |
| DFlash2 BF16 | 36.18 | 67.60 | 56.71 | 2.155 |

- 单路 4 位 DFlash2 比关闭草稿快 42.0%，比 MTP 快 0.7%。四路比 MTP 快 21.2%。BF16 草稿接受更多，单路却更慢。对九个居民，应按同时在生成的序列数评测共享验证。
- 我们的 [NVFP4 贪心单题][old] 输出 157 Token 且哈希相同，打开 MTP 后 9.143 → 5.581 秒，约 1.64 倍。这是保留现有权重优先试 MTP 的依据。它不能代替四题和多路实验。
- [文件改写实验][copy]把可复制窗口扩大后，单路 151 → 203 Token/s，普通散文几乎不变。改名重写、从零编码和开放分析必须分开打分。

## 双机真正值得学的地方

1. **先合并再交换。** [MoE][moe] 把本机部分相加，[层间交换][boundary] 为每行每端 4096 × 4 字节，按 rank 顺序相加。对照 [LunaFlux 通信核算](GLM_TP_ROUNDS_2026-12-17.md)，单层 MoE 输入为 144 KiB 对 16 KiB。若保留现有词表和注意力布局，F32 本地合并可把单行每端总输入从 8,218,624 降到估算的 2,713,600 字节。加法顺序会变，仍需复核数值。
2. **小消息与等待分开测。** [启动器][start] 将 RoCE 阈值交给两端，[通信组][tp] 对可用且尺寸适配的 gather 使用快速路径，否则回落 NCCL。4096 KiB 是每端分片上限，不能将 AllGather 延迟直接套给 AllReduce。[旧版剖析][prof] 两行验证时 gather 共 1.85/44.50 ms，路由专家区间 17.09 ms，KDA 12.99 ms。三行时分别为 2.36、22.66、13.17 ms。[作者更正][caution]明确区间含等待和调度，不能归为纯网络或纯显存耗时。该分布也不能代替 LunaFlux 实测。
3. **在等待中预取。** [主循环][forward] 在两次交换前启动[独立流预取][l2]，读取接下来会用到的权重。旧双机单流开关实验 37.6 → 38.4，四流 72.7 → 73.1。先测专家和 KDA，再决定是否值得做。跨机没有同机 CUDA IPC，脚本默认关闭 CE_EXCHANGE。
4. **按真实收益选择验证宽度。** [深度控制][depth]区分贪心、采样和共享验证的成本。[双机测量][width]中，单流验证 1、2、3、8 行的中位耗时分别为 37.97、44.77、50.89、78.55 ms。学习测量方法，别把该表写死到 NVFP4。

## 对 LunaFlux 的实验顺序

- 基线固定 LunaCake 摘要、上下文、输出上限、提示、种子和思考设置。保留单路四题，增加四个同时到达的请求。分别报告首 Token、首个可见正文、解码、总耗时、有效答案数、单流和合计吞吐。重写文件另列。使用交错的基线、候选、基线抵消机器漂移。
- 第一轮关闭草稿，给两端同一层同一步对号，分别统计 KDA、路由专家、就绪偏差、集合通信和主机间隙。对 16 KiB、144 KiB 与词表实长测实际操作。单独试本地 F32 合并。再单独试按有效行交换词表，保持接收步长正确。不能用字节节省率充当加速率。
- 第二轮固定通信布局，分别测试历史复制、原生 MTP、共享多序列验证。记录拒绝回滚、每轮成本和交付量。单流先做原生 MTP 所需的缓存规划，四流评估 DFlash2。保留空答、截断、长上下文检索和数值边界的失败记录。以同题质量通过为前提，若仍生成 771 Token，四题 30 秒需端到端 25.7 Token/s。
- 第三轮才独立评估 RoCE 直写、L2 预取和不同权重。若引入 DFlash2，显式记录选用版本。[脚本所锁版本][hfOld] 与 [模型仓库新版本][hfNew] 的许可元数据分别为 CC BY-NC-ND 4.0、Apache-2.0。两版模型仓库列出的 safetensors LFS SHA-256 同为 b038e1d9d1e7833fa3880c2c0135ba9b673013f03da1b29fb831931584759dac，配置文件对象也相同。这是元数据比对，未下载或部署权重。

[repo]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/tree/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2
[cfg]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/scripts/config.sh
[patch]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/tree/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/patches/engine
[change]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/CHANGELOG.md#L3-L25
[local]: https://github.com/vectie/moontown/blob/68311da05323086badab006e439fd65d98c7c4c6/docs/project/spark-pilot/glm-speed.md
[brief]: https://github.com/vectie/moontown/blob/68311da05323086badab006e439fd65d98c7c4c6/docs/project/spark-pilot/glm-cdf.md
[pair]: https://github.com/vectie/moontown/blob/68311da05323086badab006e439fd65d98c7c4c6/docs/project/spark-pilot/glm-pair.md
[old]: https://github.com/vectie/lunanexa/blob/f4c7534fb62d8344e116e6de178c5f33a9673838/docs/GLM_LUNAFLUX_CUTOVER.md#L35-L45
[bench]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/README.md#L61-L88
[draft]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/docs/speed/RESULTS.md#L399-L419
[copy]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/CHANGELOG.md#L111-L132
[moe]: https://github.com/ashhart/TensorFold/blob/81de26f649677aa72ae0034d4af6e010cd947038/zig/src/families/glm/cuda_moe.zig#L74-L90
[boundary]: https://github.com/ashhart/TensorFold/blob/81de26f649677aa72ae0034d4af6e010cd947038/zig/src/families/glm/cuda_boundary.zig#L15-L35
[start]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/start.sh#L195-L215
[tp]: https://github.com/ashhart/TensorFold/blob/81de26f649677aa72ae0034d4af6e010cd947038/zig/src/cuda/tp_group.zig#L90-L95
[prof]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/docs/speed/RESULTS.md#L373-L389
[caution]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/docs/speed/RESULTS.md#L476-L492
[forward]: https://github.com/ashhart/TensorFold/blob/81de26f649677aa72ae0034d4af6e010cd947038/zig/src/families/glm/cuda_forward.zig#L390-L432
[l2]: https://github.com/ashhart/TensorFold/blob/81de26f649677aa72ae0034d4af6e010cd947038/zig/src/families/glm/cuda_l2pf.zig
[depth]: https://github.com/ashhart/TensorFold/blob/81de26f649677aa72ae0034d4af6e010cd947038/zig/src/core/lanes/depth.zig#L59-L106
[width]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104/blob/6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2/docs/speed/RESULTS.md#L94-L116
[hfOld]: https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/blob/bf582e4eacc1810f76656d1811693ff6c6737d2a/README.md
[hfNew]: https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/blob/6cc6c481eee930a5139619ed919f78726371adbc/README.md
