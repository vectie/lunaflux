<img align="right" src="assets/lunaflux.svg" width="88" height="88" alt="LunaFlux" />

# LunaFlux

[English](README.md) · [线上版本与源码](docs/PRODUCTION_SOURCE.md)

LunaFlux 是基于 MoonBit 构建的高吞吐语言模型推理引擎。它将已批准的模型制品与本地加速器封装为有界流式推理服务，核心机制涵盖前缀感知调度、确定性分页 KV 内存、连续批处理以及面向分块的精简算子层，整个主路径完全脱离 Python 运行时与历史兼容包袱。

**LunaNexa 管理集群，LunaFlux 执行推理。**

~~~mermaid
flowchart LR
    C["OpenAI 兼容或原生客户端"] --> F["LunaFlux"]
    N["LunaNexa 运行时适配器"] --> F
    F --> W["MoonBit 调度器与 Worker"]
    W --> K["AOT 算子目录"]
    K --> G["CUDA 设备"]
~~~

## 定位与产品边界

LunaFlux 专注单机或单实例层的推理执行，只承担执行引擎职责，不涉足集群控制面。运维人员可以直接启动它，也可以交由 LunaNexa 按摘要固定版本来部署。调用方既可以使用原生 LunaFlux 协议，也能经由外层 OpenAI 兼容端点接入。

LunaFlux 源码层完全独立于 LunaNexa，绝不接触节点凭据、调度落点状态、组织记录、计费数据、应用代码仓或上层业务权限。

### 内部职责

- 模型与分词器兼容性校验、不可变模型计划构建。
- safetensors 权重安全加载与面向设备的内存放置。
- 请求准入、连续批处理、分块 prefill 与确定性取消。
- 固定页 KV 分配以及基于基数树的前缀复用。
- 采样策略、流式事件输出、实例健康检查与有界遥测指标。
- 单卡单 Worker 进程隔离与 GPU 执行协议。
- 算子能力筛选、受约束的 LunaTile 算子 IR、离线特化与制品准入。

### 明确非目标

- 集群调度、节点注册、发布编排、租户治理与计费系统。
- 制品仓库、容器编排、智能体运行时或应用端界面。
- 任意 Python 模型插件、pickle 反序列化或不受信任的远程代码。
- 模型训练、微调、通用计算图执行或静默降级兼容。
- 跨节点张量并行、流水线并行以及 prefill/decode 分离架构（首版范围之外，后续需通过独立性能与硬件门禁）。

## 核心能力与设计原则

### 设计原则

1. **MoonBit 掌管服务控制面**：请求准入、状态机、批处理编排与资源账本全部落于强类型 MoonBit 代码。
2. **CUDA 细节止步于私有原生 ABI**：外部驱动库、cuBLASLt 及后续 NCCL 均隐藏在内部边界之后，原始句柄绝不外泄为公共类型。
3. **调度器独占请求与 KV 状态**：单一确定性调度器持有全部页面与队列账本，Worker 只消费不可变调度计划并返回类型化完成记录。
4. **前缀发现与物理页分配解耦**：前缀缓存键绑定模型、分词器、RoPE、布局与作用域摘要，互不信任的安全域绝不共享缓存。
5. **生产算子来自 AOT 能力清单**：生产环境禁用运行时 JIT 与任意扩展加载，所有启动期核函数必须通过清单与摘要准入。
6. **不兼容配置在启动期快速失败**：实例、模型或硬件冲突阻断启动，单个请求的非法参数在进入调度器前即被拒绝。
7. **性能以实测基准为准**：所有优化收益必须附带可复现的硬件与基线对比数据，避免停留在架构设想。

### 首版支持范围

首版面向单张 CUDA GPU 与稠密 Llama 风格自回归解码模型，核心能力包括：

- 从只读 safetensors 目录加载 BF16 权重，配套 BF16 分页 KV 缓存。
- 基于 `tokenizer.json` 的字节级 BPE 分词与增量 UTF-8 解码、跨 token 停止串拦截。
- 贪心解码、温度缩放、top-k 与 top-p 采样，支持确定性重放语义。
- 原生定长帧流式协议与外层 OpenAI 兼容文本生成接口，配套 `/healthz`、`/readyz` 和 `/metrics`。
- 连续批处理、分块 prefill、基于基数树的满页前缀复用以及无泄漏请求取消。

量化（I8/FP8 物理执行）、多卡张量并行、MoE、多模态模型、LoRA 以及推测解码均属于后续分阶段门禁能力。

### 当前验证进展

单卡 BF16 主路径已在 `sm120` 硬件上通过封版 `final30` 源码实测，覆盖已鉴权模型执行、分页 KV、必需 CUDA Graph 捕获、独立子进程 Worker、有界原生服务、并发推进、畸形帧隔离恢复、内存消毒器与 ABI 门禁以及精确资源平衡。最新源码在本地通过 2,448 项原生测试矩阵，但公网 TLS 审批、完整 vLLM/SGLang 锁定对比、最终 OCI/SBOM 溯源证明以及 LunaNexa 路由联调仍处于首版发布准入阶段。

围绕 DeepSeek、GLM、MiniMax 及 MiniCPM-V 4.7 35B-A3B 的多模型诊断与数值程序迁移处于持续演进中，其验证台账与单卡 BF16 生产证据严格区分，详情查阅 [docs/PLAN.md](docs/PLAN.md) 与 [docs/STATUS.md](docs/STATUS.md)。

## 仓库布局

仓库按垂直阶段逐步建立目录，避免空壳包，各核心模块边界清晰：

~~~text
contracts/          公共协议与生命周期词汇表
cmd/lunaflux/       命令行入口（run / doctor / plan / bench / inspect-kernels / reference）
config/             分域版本化配置记录与严格校验
tokenizer/          字节级 BPE 分词与受限 tokenizer.json 适配器
model/              模型规格、权重绑定与不可变执行计划
scheduler/          请求准入、连续批处理与确定性页面调度
kv/                 固定页分配器与请求块表存储
prefix/             压缩基数树前缀索引与淘汰策略
sampling/           设备贪心与宿主有界采样重放
engine/             参考解释器、静态设备准备、Worker 进程管理与执行清单
kernels/            AOT 算子目录、启动契约、LunaTile IR 与参考核函数
device/             安全公共设备抽象层
internal/cuda/      私有原生 CUDA 绑定与桩代码
service/            传输无关帧编解码、原生监听与 OpenAI 路由
metrics/            低基数有界运行遥测
benchmarks/         可复现性能压测负载
scripts/            本地检查、边界校验、CUDA ABI 与 OCI 打包验证脚本
docs/               产品契约、架构设计、工程决策、实验记录与阶段门禁
~~~

## 快速开始与验证命令

### 生产启动与运维预检

生产环境通过固定摘要后缀的部署根目录启动服务，该后缀对应目录内 `lunaflux.launch.json` 的独立 SHA-256 校验值。运维人员可先执行 `doctor` 或 `plan` 校验完整部署契约，这两条命令不会打开 GPU 设备、拉起子进程或绑定网络端口：

~~~sh
# 检查部署目录、模型清单与运行时契约
moon run --target native cmd/lunaflux -- doctor ABSOLUTE_DEPLOYMENT_ROOT#sha256=<64-lowercase-hex>

# 输出启动语义计划并验证完整部署关联
moon run --target native cmd/lunaflux -- plan ABSOLUTE_DEPLOYMENT_ROOT#sha256=<64-lowercase-hex>

# 启动已签核的生产推理实例
moon run --target native cmd/lunaflux -- run ABSOLUTE_DEPLOYMENT_ROOT#sha256=<64-lowercase-hex>
~~~

### 常规开发与阶段门禁校验

日常修改可按 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) 的指引运行 `scripts/check-local.sh` 针对受影响包快速迭代。提交阶段性变更或发版前，执行完整本地门禁：

~~~sh
moon info
moon fmt
moon check --target native --deny-warn
moon test --target native --deny-warn
scripts/validate-boundaries.sh
scripts/validate-cuda-abi.sh
scripts/validate-oci-packaging.sh
~~~

## 核心文档导航

- [产品契约](docs/PRODUCT_CONTRACT.md)：产品定位、信任边界、原生协议、安全约束与首版验收标准
- [系统架构](docs/ARCHITECTURE.md)：控制面、调度器、分页 KV、Worker 隔离与算子目录详细设计
- [开发指南](docs/DEVELOPMENT.md)：日常编辑与聚焦检查工作流
- [部署手册](docs/DEPLOYMENT.md)：无编译器 OCI 打包契约与生产运维流程
- [详细实施计划](docs/PLAN.md)：各阶段里程碑与当前完成台账
- [当前状态](docs/STATUS.md)：各子系统与新模型路径的实测状态边界
- [基准测试契约](docs/BENCHMARKING.md)：性能评估方法与基线对比规范
- [架构决策记录](docs/DECISIONS.md)：关键技术取舍与边界约定
- [技术债治理策略](docs/DEBT_POLICY.md)：结构性债务收敛规则
- [执行经济学编译策略](docs/EXECUTION_ECONOMICS_2026-10-08.md)：编译调度与成本约束原则
- [Two-Spark 性能工程指南](docs/TWO_SPARK_PERFORMANCE_GUIDE.md)、[内核实施手册](docs/TWO_SPARK_KERNEL_PLAYBOOK.md) 与 [实测历史记录](docs/TWO_SPARK_PERFORMANCE_HISTORY.md)
- [实验性 LunaChip / PBlaze3 后端](docs/LUNACHIP_BACKEND.md)：设备契约、LunaTile 编译切片与 Qwen3-0.6B 内存准备进展
