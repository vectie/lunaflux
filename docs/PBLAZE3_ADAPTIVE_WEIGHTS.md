# Adaptive lossless PBlaze3 weights (experimental)

2026-12-06. The measured accepted baseline remains E13 at 10.131 tokens/s.
The adaptive candidate has not yet passed physical timing or full-model board
validation. See the [joint experiment](../../lunachip/docs/PBLAZE3_TWENTY_TPS.md)
and [complete performance history](../../lunachip/docs/PBLAZE3_PERFORMANCE_JOURNEY.md).

`PBLAZE3_ADAPTIVE_WEIGHTS=1` selects explicit matrix flag 8 and requires device
capability `0x45313231`. It is mutually exclusive with `PBLAZE3_PAIRED_E13=1`.
It requires context16, contiguous/subtile layout, and 2 KiB matrix alignment.
The device contract remains owned by LunaChip. LunaChip does not import LunaFlux.

For each 16-row ×64-column logical 2 KiB slot, preserve the BF16 sign and all
seven mantissa bits, encode the exponent relative to an admitted base, and use
12, 13 or 14 bits per weight. Code bits 0..6 contain the original mantissa,
bit 7 the sign, and remaining bits the exponent delta. Unsupported values are
rejected, never rounded or truncated. Physical padding is canonical zero.

Reserve DDR `[0x7ff00000,0x80000000)` for metadata. Slot address `a` maps to
metadata byte `0x7ff00000+(a>>11)`. Bits 7..6 are width minus 12; bits 5..0 are
base minus 80. Valid bases are 80..128 for width12, 80..112 for width13 and
exactly80 for width14. All unused metadata is `0xff`, an invalid encoding.
The weights, workspace, KV and other reservations must end before this plane.

Preparation scans the real checkpoint once to choose metadata. Upload uses that
prepared choice, checks source compatibility and uploads the metadata once.
Residence identity includes the new layout and metadata plan as well as the
existing model identity. All these costs are outside the timed token path.
Adjacent 1024-row groups merge only within one original instruction and retain
the qualified 2048-row maximum. Scalar operations and FP32 order are unchanged.

The device first reads rounded 128-byte metadata blocks, then issues physical
12/13/14-beat payload bursts. Performance accounting separates encoded payload
from aligned metadata transactions, including repeated overfetch for short
requests. The combined field `matrix_physical_weight_bytes_per_token` includes
both. It must be reconciled independently against serialized programs and the
prepared metadata map before reporting physical DDR utilization.

All 197 matrix tensors (1,191,968,768 original bytes) passed production-packer
roundtrip verification in `pblaze3-twenty-tps-20261206-a1/model-proof-v2.json`.
The encoded payload is 899,398,656 bytes with 582,016 useful metadata bytes.
Aligned metadata reads are additional and depend on the actual request plan.
These are software correctness and traffic results, not measured acceleration.

## 驻留摘要与映射共存

现有两份 SHA-256 摘要在 `0x7fff0000..0x7fff003f`，处于新映射 plane
内部。运行期在驻留身份检查和冷上传前，必须确认对应 64 个元数据项均为
未使用的 `0xff`，不允许摘要覆盖有效权重项。邻接项仍可使用，摘要之外的
映射字节不受影响。这是主机驻留协议约束，不改变 FPGA 解码器或格式。

完整模型准备出的映射已检查，这 64 项全部未使用。针对每个项和三种合法
码宽的冲突拒绝、相邻合法项和错误长度的回归均已通过。保护发生在准备/驻留
检查与上传阶段，不加入 token 计时热路径。

## 局部写回修复与元数据请求评估

LunaChip 当前的 `...-adaptive-writeback` 候选复用已存在的累加寄存器向
scratch 写回，目标是修复 150 MHz 归约长路径，同时保持本适配器的 flag 8、
权重排布、实际指令顺序和驻留身份不变。默认硬件导出逐字节不变，候选的
transport/controller/阵列/CDC 身份不变。LunaFlux 功能源再次核对一致后，
复用已完成的 5,573 项原生阶段及全模型逆变换/程序顺序证据，无需为这次
硬件写回变化重复打包 checkpoint 或修改热路径。随后该候选通过整机时序
和实板验证，见[写回实验](../../lunachip/docs/PBLAZE3_REDUCTION_WRITEBACK.md)。

已验证的四个位置各有 301 个矩阵描述符、582,016 个权重槽。当前硬件
每 token 取 6,248 条 128 B map 行，其中唯一行 4,548 条。对实际序列的
只读 LRU 模拟表明保留上一条行就可省 1,700 次相邻重复读取，增加到
32 行也不再降低冷 token misses。该缓存尚未实现，省下的 217,600 B 读量
尚不能直接换算为显著提速，请求延迟与重叠仍需用实板计数判断。

后续若做元数据预取，LunaFlux 已知的只读权重地址可用于提前发布工作，
LunaChip 则仍需区分 AR 接受、数据写入缓冲、发布就绪和消费结束。任何缓存
必须绑定模型/元数据代际，正确响应冷上传、复位、故障及取消，且不得在
token 热路径增加文件扫描、摘要计算或主机往返。当前候选保持既定计划，
这部分仅为后续取舍依据。

## 冷装载计数修复

首轮真实自适应上传完成后被旧的固定总量断言中止。原物理权重槽合计
1,192,099,840 B，新格式另有 1,048,576 B map，正确统计为 1,193,148,416 B。
`upload_accounting` 将 map 纳入进度分母及完整上传检查，仍拒绝缺少 map、
缺少 tensor、超额和非法 map 长度，旧格式统计保持不变。FP32 norm 展开副本
仍在这个权重计数之外。此修复只影响冷启动，不改变编码、驻留摘要、
目标模型计算或 token 计时路径。失败输出和上传日志在写回实验 v2 中保留。

修复后完整 native 阶段为 5,574/5,574。新的源身份证明除 uploader 和其
计数 helper/回归外，全部功能源不变，uploader 前后的 resident 执行代码也
逐字一致。实板六轮结果 **10.528702 tokens/s**，24 份全 logits 与原始
参考逐位一致，另 12 份 MIG 诊断 logits 同样一致。实际程序摘要全部匹配
独立无重复读计划，物理读量精确为 900,198,400 B/输出。
计时内权重上传 0 B。MIG 窗口物理利用率 91.2767%，总时间口径 74.0463%，
两者分母不同。元数据提前读取/缓存仍未实现，继续作为后续评估方向。

