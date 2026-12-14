# PBlaze3 双向量与投机验证实验

## 2026-12-12 进度

双向量实板开启 `PBLAZE3_DRAFT_LOOKAHEAD=1` 后，六条短提示词汇总达到
Q4 **11.950** 和 Q8 **12.757 tokens/s**。额外草稿与 FPGA 验证并行，
只有当前两次目标输出都命中才复用下一提议。详见
[实测与完整 logits 对照](../../lunachip/docs/PBLAZE3_MATRIX_WINDOW.md)。

三位置实验使用 `SpeculativeFrontier.begin_triple(a, b)` 保留窗口。
`commit_triple(epoch, t0, t1, t2)` 先验证全部结果，再提交目标前缀。
第一个提议错误只发布 t0，第二个错误发布 t0、t1，两个都正确时还发布
t2。遇 EOS 即停止。尾部剩余一或两个位置时使用原 `begin` 与 `commit`。
拒绝后逻辑 KV 边界只推进已提交的长度，设备必须在重读之前覆盖无效后缀。
当前实板 profile 仍为双向量。

诊断命令 `triple-draft-proof TARGETS FRESH_RECEIPT` 在专用本地 CPU 草稿
服务上回放已校验的六组贪心轨迹。草稿服务只看到已提交历史和自身预测。
调用期间会清空专用服务的 0 号槽。该命令不访问 PCIe 或 JTAG。
运行方式、三位置提前预测及硬件进展见[实验记录](../../lunachip/docs/PBLAZE3_TRIPLE24.md)。

[离线 scratch 重排](../scripts/pblaze3-triple24-scratch.mbtx)将六个 Q8
案例的 108 份单位置程序从每路 32,768 字缩到 24,576 字，检查每次读到
的写入来源与旧地址一致。最大历史 22 行。实际合并、共享 LOAD、扩大
上下文或修改程序后需重新做地址审计。三路硬件尚未接入这份排布。

## 早期版本与验收记录

2026-12-12 实板验证完成：`PBLAZE3_GEMV_ROWS2=1` 在显式 SLD1 模式中启用
scratch FP32 GEMV 两行交错。启动期对输出/输入不交叠、n≥2、k≥4 的
原 flags0 指令设置 opcode5/flags4，其他指令保持原样。上传前要求 G2R1
CSR `0x2e4=0x47325231`，选项进入程序驻留身份。每行原列序乘加
与 FP32 K/V 保持不变，权重格式和草稿/KV 提交协议也不变。14 组完整 Qwen 实板
及全部数字/物理门禁通过。六提示词 Q4/Q8 为 **11.423/11.551 tokens/s**，
原为 10.848/10.722，GEMV 每输出省 4.568/4.348 ms，完整 logits 逐位
一致。Q8 同时有草稿 CPU 耗时下降，Hello/Q4 略退 0.112%，不隐藏
这些差异。完整范围和证据见 [G2R1 实验](../../lunachip/docs/PBLAZE3_GEMV_TWO_ROWS.md)。

2026-12-11 后续实验：显式 `PBLAZE3_SHARED_LOAD=1` 启用 SLD1 请求内
LOAD 共享，仅适用于 S512 双向量 profile。SLD1 CSR 0x2e0 必须为
0x534c4431，客户端在上传程序前检查。opcode14/flags3/reserved15=0
将一次 FP32 LOAD 写入两个上下文的相同 scratch 范围。程序内容与能力
选项进入程序驻留身份，模型权重身份不变。已通过整机时序、14 组实板
测试和完整 logits 校验。相同时钟下六提示词 Q4/Q8 从 10.101/10.012
升至 **10.848/10.722 tokens/s**，草稿与拒绝修正均计时，LOAD 每输出
少 6.195/5.894 ms，BRAM/DSP 不增加。Hello/Q8 的 CPU 草稿耗时增加，
墙钟退步也完整保留。该阶段尚未实施的 scratch GEMV 两行并行，已由
上面的 2026-12-12 G2R1 实验完成。

编译器在共享矩阵之间保留各上下文的指令投影顺序。双方 STORE 前缀
执行完后，只有不存在右 STORE→左后缀 LOAD 地址交叠，才交错剩余
只读 DDR 指令，合并完全相同的直接 LOAD。不共享间接 embedding、
不同地址的 RoPE 或不同因果末尾。此处没有跨请求缓存，不改变 KV 提交
和拒绝修正协议。评估与证据见
[LOAD/GEMV 吞吐实验](../../lunachip/docs/PBLAZE3_SCRATCH_THROUGHPUT.md)。

2026-12-11 更新：下文最初阶段记录保留。DUV1 已完成整机与实板验证，
最新证据见 [LunaChip 完整实验](../../lunachip/docs/PBLAZE3_SPECULATIVE_INTEGRATION.md)。
[512 行、256 KiB 长 stream](../../lunachip/docs/PBLAZE3_STREAM512.md)已完成
两仓 native 门禁、整机物理验证和 14 组完整 Qwen3-0.6B 实板实验。
六提示词 Q4/Q8 汇总 **10.101/10.012 tokens/s**（原 9.021/9.197），
含草稿、拒绝修正和全部 PCIe 启动，上传/参考校验在计时外，完整 logits
与原有目标逐位一致。调度器/MIG 仍为 133.333/200 MHz，MAC 为时序
收敛从 290.909 降到 282.353 MHz。目前仍未达到 20 tokens/s，下一步重点为
两上下文相同 LOAD 的安全复用和 scratch FP32 GEMV 独立行并行。

2026-12-10，未部署的新路线，不能作为 FPGA capability 或模型性能承诺。
硬件方案见 LunaChip 的 `docs/PBLAZE3_DUAL_VECTOR.md`。

采用同一只读权重包、两个 FP32 activation，分别保留每行每向量的原序
FP32 乘积舍入与累加。512 行权重组对应八个 64 路行上下文，每个上下文
再分两个向量，在现有 18-phase 反馈环占 16 phase。现有单向量 1024 行
布局及驻留模型身份不能直接复用为新格式。

`engine/prompt_lookup` 是新的一 token 草稿提议器，只读取已提交历史，
没有匹配时返回 None。这是通用草稿逻辑，不依赖 LunaChip、Qwen 或设备。
其草稿不得直接公开，通用 `engine/greedy_verification` 保留目标输出前缀
选择、EOS、长度及 next seed 规则。现有 `SpeculativeGreedyGeneration`
可承接已退休的提交结果，但尚未接入 FPGA 双向量链路。

后续 adapter 必须准备两个独立 activation/scratch 生命周期，同一权重
必须由两个消费者完成后释放。两位置的 causal attention 边界分别为 p
和 p+1。草稿后缀的 KV 写入保持不可见，接受前缀才推进 committed frontier。
不能直接套用非因果 committed-draft attention 的读集，也不能认为一条
更新 frontier 的软件指令自动证明物理 KV 回滚正确。

验证要求：全 logits 对串行目标逐位一致，拒绝/EOS/长度截断、取消、故障
和重启不泄漏未来 KV，实际计时包括草稿、拒绝计算、回滚和主机开销。
另测未用于调优的多 prompt 接受率与草稿覆盖率，不用已知 benchmark
答案产生候选。当前原型及预算均未改变已合格单输入的 10.826 tokens/s。

离线布局已实现于 `integration/lunachip_qwen/dual_vector_weights.mbt`：
`dual_vector_group_rows` 将每组上限限制为 512 行，
`pack_dual_vector_group` 复用原有无损槽编码，拒绝 1024 行单向量布局。
身份为 `adaptive-12-13-14-dual-vector-row512-k256-subtile64/v1`，
没有发布设备 capability，现有单向量 plan/上传路径不选择它。

`.191` 的 `pblaze3-dual-vector-20261210-a1/layout-v2` 已检查完整
checkpoint：197 矩阵、971 组、595,984,384 BF16 字全部逐位还原，
582,016 槽，物理权重载荷 899,398,656 B，与原布局相同，没有按向量复制。
这证明离线排布，尚不证明上板消费两次但只请求一次。
新 CLI `dual-vector-proof MODEL_ROOT RECEIPT` 仅作离线证据生成。

现有 Hello 实板记录六个 trial 共 24 个位置没有任何重复的已提交 seed，因此
历史后缀查找的覆盖率为 0，接受率未定义。不能用此草稿器在同一短基准上
承诺加速。查找的用途是低成本机制原型，正式启用双输入验证前须评估
实际草稿来源及未调优 prompt 上的覆盖、接受、拒绝与完整延迟。

## 阶段结束门禁（2026-12-10）

两仓库均已完成 `.191` 上的 `moon info`、`moon fmt`、native deny-warn
check及完整release回归。LunaChip：Total tests: 1515, passed: 1515, failed: 0.
LunaFlux：Total tests: 5581, passed: 5581, failed: 0.
范围为实验原型，不包含新整机部署或新Qwen logits/tokens/s。

## S512 请求几何（2026-12-11）

`AdaptiveWeightPlan::new(..., dual_vector=true, stream512=true)` 保持已有
row512 权重布局、无损编码、payload 和 metadata 内容不变，仅改变请求
几何及 `metadata_read_bytes()`：512 行完整组每 stream 为 128 slot，
其他合法尾组仍为 16 slot。每 slot 为 2 KiB 逻辑 BF16，单个 AXI burst
仍遵守设备 4 KiB 边界，256 KiB 与单个 AXI burst 长度不同。

CLI 使用 `PBLAZE3_STREAM512=1` 显式选择，且要求双向量模式。
上传前核对设备 CSR `0x2dc == 0x53353132` 与 plan 一致，缺少能力或
几何不一致必须停止。输出保留 `stream-geometry.json`，防止计数字节
与硬件实际请求不一致。S512 写入驻留程序身份，权重驻留身份不因请求
长度改变，避免重新排布或重复上传相同权重。

定向测试验证 512 行及 metadata 跨行的读取预算、128 行尾组、原始
payload/map/layout identity 逐字节相等，并拒绝非双向量 plan 启用 S512。
实板性能仍使用已提交 token 的墙钟时间，包含草稿、拒绝修正、全部
PCIe 启动和提交。完整 logits 参考校验在计时外，候选数不能计作输出数。

## 在双向量目标执行期间准备下一次提议

`lunachip_qwen speculate` 可用 `PBLAZE3_DRAFT_LOOKAHEAD=1` 启用。
当前提议 A 已就绪、还剩至少四个输出位置时，CPU 从当前前缀加 A
预测 B 和 C，与 FPGA 当前窗口的两向量验证并发。目标输出依次等于
A、B 才复用 C。遇到拒绝、第二个输出不一致、草稿提前结束或新请求时，
下一次需要的草稿从真实前缀重新取得。每次预测和 KV 修复都包含在
生成墙钟时间里。仅需已有 DUV1 硬件能力和相同的驻留程序、权重身份。

测量文件中的 `used_lookahead` 记录每个窗口是否复用了提议。
`draft_us` 是窗口开始时同步取得提议的耗时。`lookahead_request_us`
是额外 CPU 请求整段耗时，和目标执行有重叠。`lookahead_join_us` 是
读取两个目标输出后等待该请求返回的时间。总时间使用试验外层单调时钟。
