# DeepSeek-V4.1-Flash-1214 · LunaFlux 部署模型卡 v2.0

**模型 ID** `deepseek-v4.1-flash-1214`　·　**服务版本** v21　·　LunaFlux + LunaCake

支持中文、英文、代码和图文混合对话。用户可以在一条消息中交错放入文字与多张图片，模型返回文本。客户端可用 `GET /v1/models` 查询输入类型和长度。

| 设置 | 双机 TP2 接口 |
|---|---|
| 输入 | 文本、PNG、JPEG、静态 WebP |
| 输出 | 文本，JSON 或 SSE 流式返回 |
| 最大输入 | **524,288 tokens**，含系统消息、对话模板、历史消息和图片 |
| 最大输出 | **16,384 tokens**，用 `max_completion_tokens` 设置，省略时默认 128 |
| 总容量 | **540,672 tokens**，输入和输出分别限额 |
| 图片预算 | 每图最多 1,024 个位置，整次请求最多 4,096 个图片位置、16,777,216 个解码像素 |
| 请求大小 | JSON 请求体最大 8 MiB，含 Base64 编码 |
| 并发 | 单序列。繁忙时返回 HTTP 503，可稍后重试 |

## 发送一张图

向已授权的 LunaFlux 服务发送 `POST /v1/chat/completions`。下面的样例内含一张蓝色 PNG，可直接用作请求体。输出预算允许模型提前结束。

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

图片仅放在 `user` 消息里。把 `url` 替换为以 `data:image/png;base64,`、`data:image/jpeg;base64,` 或 `data:image/webp;base64,` 开头的图片数据。远程网址和文件路径会被拒绝。纯文本会话可以继续使用字符串。

## 双机实测

| 任务 | 结果 |
|---|---|
| 换图对照 | 同一问题分别回答 Red、Blue。红蓝左右交换后，回答顺序随之反转 |
| 多图与形状 | 正确识别两张图的先后颜色，以及白底上的蓝色圆形 |
| 海报识别 | 读对两行英文，并认出鲸鱼图标。1,678 × 937 的 WebP 请求耗时 14.93 秒 |
| 长文加图片 | 33,831 个输入 token，正确取回开头的 468391 和末尾的蓝色圆形。耗时 108.81 秒 |
| 首尾双图 | 66,234 个输入 token，预留 16,384 个输出位置。回答 `729164, red, circle, blue`，编号、首图颜色和末图形状及颜色全部正确。耗时 231.41 秒 |
| 长输出 | 读图答出 Blue 后继续生成，实际输出 16,384 个 token，结束原因为 `length`。耗时 225.40 秒 |
| 文本基准 | 三轮混合任务解码中位数 56.49 tokens/s，端到端 40.46 tokens/s，客观题 12/12 |

**满长边界**　将 524,100 个文本 token、184 个图片位置与 4 个模板位置放进同一请求，使用线上二进制预检通过，同时预留 16,384 个输出位置。任一上限加一都会拒绝。尚未完整跑完 512K 输入再生成 16K 输出的组合。以上小样本不能说明所有图片和长文均能正确识别。

## 模型与硬件

[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · MIT　|　[Mia-AiLab EXL3 v3 2.9 bpw](https://modelscope.cn/models/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)

两台 NVIDIA DGX Spark GB10 经 RoCE 连接。32 层原生视觉编码器，3 × 3 特征合并，40 层语言主干，3 层预测。使用独立 Engram 表和自适应投机解码。视觉编码使用 BF16，输入缩放由 CUDA 实现，像素边缘可能与上游处理器略有差异。

[实测与部署说明](DEEPSEEK_1214_VISION.md) · [机器可读模型卡](DEEPSEEK_1214_MODEL_CARD.json)
