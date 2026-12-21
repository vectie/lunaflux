# DeepSeek-V4.1-Flash-1214 · LunaFlux 部署模型卡 v2.4

**模型 ID** `deepseek-v4.1-flash-1214`　·　**服务版本** v24　·　LunaFlux + LunaCake

支持中文、英文、代码和图文混合对话。用户可以在一条消息中交错放入文字与多张图片，模型返回文本或函数调用。客户端可用 `GET /v1/models` 查询 `supports_tool_calls`、输入类型和长度。

| 设置 | 双机 TP2 接口 |
|---|---|
| 输入 | 文本、PNG、JPEG、静态 WebP，可交错发送多张图 |
| 输出 | 文本或 `tool_calls`，JSON 或 SSE 流式返回 |
| 工具调用 | 开启，客户端负责校验参数、执行函数和返回结果 |
| 最大输入 | **524,288 tokens**，含系统消息、对话模板、历史消息、图片、工具定义和结果 |
| 最大输出 | **16,384 tokens**，用 `max_completion_tokens` 设置，省略时默认 128 |
| 总容量 | **540,672 tokens**，输入和输出分别限额 |
| 图片预算 | 每图最多 1,024 个位置，整次请求最多 4,096 个图片位置、16,777,216 个解码像素 |
| 请求大小 | JSON 请求体最大 8 MiB，含 Base64 编码 |
| 并发 | 开启 NVMe 分页时最多 8 路，每路单独计算输入和输出预算 |
| 缓存 | 普通请求默认隔离。直接访问推理服务时，可显式保留并复用自己会话的前缀 |

两台 Spark 共享算力，按预填充块和解码步交替推进，所有位置占用时额外的直连请求返回 HTTP 503。25,088 个位置是普通槽位的常驻容量，超过后由分层缓存管理。独立长文频繁切换时要计入 SSD 读取和索引恢复耗时。关闭 NVMe 分页时恢复 v23 的独占限制。

## v24 缓存实测

在两台 Spark 上直连测试 8 份不同的输入，每份 2,366–2,401 个位置。三组均正确返回各自的编号和国家。首字时间取服务端预填充完成时刻，不含外部网络、图像编码或分词。

| 路径 | 首字中位数 | 最慢请求 |
|---|---:|---:|
| v23 内存，未复用 | 45.08 秒 | 51.92 秒 |
| v24 首次请求，保留前缀 | 46.45 秒 | 51.29 秒 |
| v24 每路复用 2,048 个位置 | 4.58 秒 | 9.12 秒 |

客户端通过直接推理接口设置 `cache_prompt: true`。在返回的 `usage` 中取得私有 `prompt_cache_key`，下次随完整消息提交同名顶层字段。通过 `usage.prompt_tokens_details.cached_tokens` 确认命中。服务重启后缓存与复用句柄失效，MaaS 密钥不受影响。公网入口的常规请求无需新增字段，专用缓存字段的透传需另行验证。[分页设计及验证边界](DEEPSEEK_1214_PAGING.md)

## WorkBuddy 设置

选择设置 → 模型 → 添加自定义模型，打开自定义协议。填写 [完整 API 地址](https://suanli.kechuangfuwu.com:8443/user/v1/chat/completions)，使用 [用户控制台](https://suanli.kechuangfuwu.com:8443/user/) 中已授权的企业密钥。

| 设置 | DeepSeek V4.1 Flash |
|---|---|
| 模型 ID | `deepseek-v4.1-flash-1214` |
| API 格式 | OpenAI Chat Completions |
| 最大输入 Token 数 | 524288 |
| 最大输出 Token 数 | 16384 |
| 工具调用 | 开启 |
| 图片输入 | 开启 |

工具由客户端通过 `tools` 声明。`tool_choice` 可设为 `auto`、`none`、`required` 或指定函数。收到 `finish_reason=tool_calls` 后，保留原助手消息，按调用 ID 追加 `role=tool` 的结果，再发起下一次请求。流式调用的参数以完整 JSON 字符串返回，按 `index` 匹配。使用并行调用时需要回传本轮所有结果。执行前由客户端检查名称、参数与授权。

## v23 并发实测

2026-12-21，双 Spark TP2，沿用 v21 CUDA 镜像。对同一组 8 条短文本请求，旧版同时提交成功 3 条，另 5 条返回 503。新版全部成功，回答、结束原因及用量均与旧版逐条执行一致。到达时序会影响旧版成功条数。

| 测试 | 结果 |
|---|---|
| 公网流式，两次各 8 路 | 每轮第一路结束前，8 路均已收到各自的数字序列。每路上限 78 tokens，16 条流全部返回对应前缀及 `[DONE]`。每轮最慢请求分别为 8.83 秒、8.84 秒 |
| MoonGate 经公网转发 | 临时监听端口，8 路同时活跃，均收到结束标记，最慢 9.01 秒 |
| 公网工具调用 | 8 路分别输入 720–734 tokens，跨预填充块。全部返回匹配各自货号的 `lookup_pack` 调用 |
| 容量与释放 | 8 路占满时额外的直连请求返回 503。8,910 输入加 16,384 预留输出触发独占，同时到达的短请求返回 503。长请求正常结束后恢复 8 路 |

数字序列易于投机解码，仅用于验证并发与隔离。一般对话的生成速度取决于任务和共享负载。

## 工具调用实测

同一把企业密钥原先发送带工具的请求返回 HTTP 400。升级后，公网 JSON 和 SSE 各完成三次请求，前两次返回 `tool_calls`，最后一次返回 `stop`。客户端使用测试库存表和实际的整数乘法，两次只改变每箱件数和传输模式。

| 调用 | JSON | SSE |
|---|---|---|
| 查询 ZX-85 每箱件数 | 37 | 43 |
| 计算 7 箱总件数 | 37 × 7 | 43 × 7 |
| 最终回答 | 259 | 301 |
| 三次 HTTP 耗时之和 | 5.07 秒 | 4.72 秒 |

指定函数的图文测试输入 28,645 个位置，包含两张 PNG 和一段长文，耗时 92.98 秒。模型正确生成 `record_colors` 的参数 `{"first":"red","second":"blue","code":"715932"}`。交换两张图片后，函数参数也改为蓝色在前、红色在后。并行查询时，客户端倒序提交的两条结果仍按 ID 匹配。重复或缺失的 ID 返回 HTTP 400。

v22b 用双图、工具定义和指定函数前缀做了输入计数，恰好 524,288 个位置可以预留 16,384 个输出位置，再加一个输入位置即被拒绝。下方满长生成数据来自 v21。本轮沿用相同的 CUDA 镜像和上下文容量。

## 通过公网发送一张图

使用已获授权的企业密钥。OpenAI 兼容客户端的 [Base URL](https://suanli.kechuangfuwu.com:8443/user/v1) 为 `https://suanli.kechuangfuwu.com:8443/user/v1`。先用同一密钥访问 [模型列表](https://suanli.kechuangfuwu.com:8443/user/v1/models)，核对名称、输入类型和长度。

向 [Chat Completions 接口](https://suanli.kechuangfuwu.com:8443/user/v1/chat/completions) 发送 POST 请求。下面的样例内含一张蓝色 PNG，可直接用作请求体。输出预算允许模型提前结束。

```json
{
  "model": "deepseek-v4.1-flash-1214",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "image_url",
          "image_url": {
            "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAGUlEQVR4AQEOAPH/AAAA/wAA/wAAAP8AAP8X9gP9z4n3RAAAAABJRU5ErkJggg=="
          }
        },
        {
          "type": "text",
          "text": "What is the dominant color of this image? Answer with just one English word."
        }
      ]
    }
  ],
  "max_completion_tokens": 16384,
  "stream": true
}
```

如果只需要少量输出，可以调低 `max_completion_tokens`。也可以使用 `max_tokens`，两个值同时出现时必须一致。长文请开启流式响应，客户端应读取保活行并等待 `[DONE]`。

图片仅放在 `user` 消息里。把 `url` 替换为以 `data:image/png;base64,`、`data:image/jpeg;base64,` 或 `data:image/webp;base64,` 开头的图片数据。远程网址和文件路径会被拒绝。纯文本会话可以继续使用字符串。

## v21 双机实测

| 任务 | 结果 |
|---|---|
| 换图对照 | 同一问题分别回答 Red、Blue。红蓝左右交换后，回答顺序随之反转 |
| 多图与形状 | 正确识别两张图的先后颜色，以及白底上的蓝色圆形 |
| 海报识别 | 读对两行英文，并认出鲸鱼图标。1,678 × 937 的 WebP 请求耗时 14.93 秒 |
| 长文加图片 | 33,831 个输入 token，正确取回开头的 468391 和末尾的蓝色圆形。耗时 108.81 秒 |
| 首尾双图 | 66,234 个输入 token，预留 16,384 个输出位置。回答 `729164, red, circle, blue`，编号、首图颜色和末图形状及颜色全部正确。耗时 231.41 秒 |
| 长输出 | 读图答出 Blue 后继续生成，实际输出 16,384 个 token，结束原因为 `length`。耗时 225.40 秒 |
| 文本基准 | 三轮混合任务解码中位数 56.49 tokens/s，端到端 40.46 tokens/s，客观题 12/12 |

## v21 公网实测

使用原企业密钥访问 `/user/v1`。模型列表返回文字、图片和两个长度上限。两张图片依次返回 `Red, Blue`，交换顺序并开启流式请求后返回 `Blue, Red`。设置 `max_completion_tokens=1` 时只返回 `Blue`，并标明 `length`。

在两张图片中间插入长文，实际输入 80,915 个位置。客户端收到 18 次保活和一个结束标记，290.49 秒后完整收到 `715932, red, blue circle`。首个 HTTP 字节出现在第 16.49 秒，包含保活的响应开始时间不能当成模型首字时间。

## v21 满长实测

双机直连的一次流式请求使用了 **524,288 输入 + 16,384 输出**。首字为 `Blue`，随后从 1 连续数到 5,794，逐项核对无误。收到 `finish_reason=length` 和 `[DONE]`。

| 指标 | 结果 |
|---|---:|
| 首字等待 | 60 分 20.44 秒 |
| 平均输入处理速度 | 144.81 个位置/秒 |
| 首字后生成速度 | 42.54 tokens/s |
| 总耗时 | 66 分 45.58 秒 |
| 含预填充的输出速度 | 4.09 tokens/s |
| 两台整机最低可用内存 | 3.45 GiB、5.80 GiB |

这次容量测试使用重复文本、蓝色 PNG 和连续计数。首字等待占总时间的 90.4%。投机预测接受率为 92.4%，普通对话和代码任务的速度可能差异很大。满长测试直接访问推理服务，公网验证另列。

## 模型与硬件

[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · MIT　|　[Mia-AiLab EXL3 v3 2.9 bpw](https://modelscope.cn/models/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)

两台 NVIDIA DGX Spark GB10 经 RoCE 连接。32 层原生视觉编码器，3 × 3 特征合并，40 层语言主干，3 层预测。使用独立 Engram 表和自适应投机解码。视觉编码使用 BF16，输入缩放由 CUDA 实现，像素边缘可能与上游处理器略有差异。

[实测与部署说明](DEEPSEEK_1214_VISION.md) · [机器可读模型卡](DEEPSEEK_1214_MODEL_CARD.json)
