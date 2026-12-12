# Luoy-N1-Flash-Lite 128M

> 一个**从零训练**的 1.38 亿参数中文小模型：单个 147MB 文件，会先想再答。

[![Params](https://img.shields.io/badge/params-138M-blue)](./MODEL_CARD.md)
[![Size](https://img.shields.io/badge/GGUF_Q8__0-147MB-green)](../../releases)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](./LICENSE)
[![From scratch](https://img.shields.io/badge/training-from%20scratch-orange)](./MODEL_CARD.md)

---

## 演示

> 截图来自 [api.luoy.live](https://api.luoy.live) 在线体验。**注：网站上挂的名字是 `luoy-n1-flash-lite-pro`，即本项目这个模型**，体验时注意区分命名。

![在线对话演示：打招呼与「讲一下什么是爱情」，思考 + 回复，67.9 tok/s](assets/demo-chat.png)

再来一张更真实的 —— 问它写快排，思考得一本正经，正文直接坦白「虽然我没写代码……我也不知道具体怎么加代码的，你试试看！」（53.4 tok/s）：

![问快排函数：思考正经，回答坦白不会写代码，53.4 tok/s](assets/demo-code.jpg)

## 三个特点

### 1. 小
- **1.383 亿参数**，Q8_0 量化后单文件 **147 MB**
- 4 核 CPU 上 `llama-server` 实测 **69.4 tok/s** 生成（`-t 2`），提示词处理 39.7 tok/s
- 常驻内存约 190 MB（模型 147 MB + 2048 上下文 KV 约 40 MB），手机、树莓派、老笔记本都能跑，完全离线

### 2. 能日常对话
- SFT 阶段专门训了口语化人设对话，中文口语、闲聊、生活问答是主战场
- 词表 6400（区别于千问/LLaMA 那套十万级词表），中文短句的 token 效率反而更高

### 3. 有深度思考的思维链
回复开头先输出一段 `<think>…</think>` 的自言自语，再给正式答案。真实输出（温度 0.6，`max_tokens=160`，被截断在思考段）：

```
<think>
嗯，用户问的是"用一句话讲述你"。这问题挺日常的，但得按 luoy 的人设来。
首先，得想想怎么回答才自然……用轻松的语气说，别太正经也别太短。
可以稍微调侃一下自己，然后给出一些思考过程的思考方向。
用户可能是在学习新东西？或者单纯好奇，有时候是随便聊聊天，想深究就深究。
不过直接甩口头禅"嘿嘿"不合适，那太敷衍了，感觉像在念稿子。
```

思考段是**靠 SFT 数据训出来的**，不是外挂模板。

---

## 规格

| 项 | 值 |
|---|---|
| 参数量 | ≈ 138.3 M（词嵌入与输出层共享） |
| 层数 | 10 |
| hidden_size | 1024 |
| 注意力 | 8 头 / 4 组 KV 头，head_dim 128（GQA） |
| FFN | SwiGLU，intermediate = 3264 |
| 词表 | 6400（自建 BPE + ChatML 特殊符 `<|im_start|>` / `<|im_end|>`） |
| 归一化 | RMSNorm（含 q/k norm），RoPE θ = 1e6 |
| 架构 | Qwen3 式（由 MiniMind 训练框架实现） |
| 量化 | Q8_0（`ggml` type 7） |
| 文件大小 | 147,257,408 字节 |
| 训练序列长度 | 预训练 512 / SFT 768 |
| 建议推理上下文 | ≤ 2048（再长会明显退化） |
| 推荐采样 | `temp 0.6` / `top_p 0.9` / `repeat_penalty 1.15` |

---

## 快速开始

### 下载：三个版本，按需选

| 文件 | 大小 | 适合 | 实测速度 |
|---|---|---|---|
| `luoy-n1-flash-lite-128m-Q4_K_M.gguf` | **87 MB** | 手机、低配、想省内存 —— **推荐** | 89.5 tok/s |
| `luoy-n1-flash-lite-128m-Q8_0.gguf` | 147 MB | 质量与体积平衡 | 69.4 tok/s |
| `luoy-n1-flash-lite-128m-F16.gguf` | 265 MB | 原版精度，做二次量化 / 微调 | — |

速度是 4 核 CPU、`-t 2` 下的解码速度。

```bash
# 推荐：Q4_K_M，87MB
curl -L -o luoy-128m.gguf \
  https://github.com/wbsLuoyang/luoy-n1-flash-lite-128m/releases/latest/download/luoy-n1-flash-lite-128m-Q4_K_M.gguf

# 或者质量更好的 Q8_0，147MB
# curl -L -o luoy-128m.gguf \
#   https://github.com/wbsLuoyang/luoy-n1-flash-lite-128m/releases/latest/download/luoy-n1-flash-lite-128m-Q8_0.gguf
```

### llama.cpp（命令行）
```bash
llama-cli -m luoy-128m.gguf -c 2048 --jinja \
  -p "<|im_start|>user\n用一句话介绍你自己<|im_end|>\n<|im_start|>assistant\n" \
  -n 256 --temp 0.6 --top-p 0.9 --repeat-penalty 1.15
```

### llama.cpp（OpenAI 兼容 API）
```bash
llama-server -m luoy-128m.gguf --alias luoy-n1-flash-lite-128m \
  -c 2048 -t 4 --jinja --temp 0.6 --top-p 0.9 --repeat-penalty 1.15 \
  --host 127.0.0.1 --port 8080
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":256,"temperature":0.6}'
```

### Ollama
```bash
ollama create luoy-128m -f Modelfile    # 先把 gguf 放到本目录
ollama run luoy-128m "用一句话介绍你自己"
```

### Python（openai SDK 指向本地服务）
见 [`examples/openai_client.py`](./examples/openai_client.py)。

---

## 训练是怎么做的（从 0，不是续训）

核心证据：预训练脚本里 `--from_weight none`（训练框架中该参数意为"从头开始"，随机初始化）。完整脚本都在 [`training/`](./training)。

| 阶段 | 脚本 | 关键配置 |
|---|---|---|
| ① 造预训练语料 | `training/gen_pretrain_128m.py` | 用 MiMo API（`mimo-v2.6-flash`）按 20 个主题批量生成 800–2000 字中文知识文本，目标 3000 条；另把既有知识数据转纯文本合并 |
| ② 预训练 | `training/pretrain_128m.slurm`、`training/full_v2.slurm` | **`--from_weight none`**（随机初始化）、3 epochs（v2 用 2 epochs）、lr 5e-4、bs 32、seq 512、bf16、单卡 DCU |
| ③ SFT | `training/sft_128m.slurm` | `--from_weight pretrain128m_v2`、3 epochs、lr 2e-5、bs 24、seq 768、口语人设 + 思维链数据 |
| ④ 导出 GGUF | `training/gguf_v3.slurm`、`training/pipeline_128m.sh` | `convert_hf_to_gguf.py` → Q8_0（qwen3 架构补丁版） |

训练框架：[MiniMind](https://github.com/jingyaogong/minimind)（Apache-2.0），本模型沿用其架构规格与分词器设计；权重、语料、SFT 数据均为本项目自己的。

---

## 使用建议（边界在哪）

- **它的强项是日常口语对话**：闲聊、人设互动、短问答；复杂推理、代码、长文档不是这一版的重点，留给后续规模更大的版本。
- **预训练语料是合成文本**：知识面来自大模型生成的中文材料，涉及事实、数字、专业结论时请自行核对，不要直接当资料源。
- **尚未做安全对齐**：没有拒答训练，正式产品使用建议自己加一层内容过滤。
- **上下文按 ≤ 2048 用**：训练长度为 512/768，开太大反而退化。
- **词表 6400**：中文口语很省 token，英文/代码会被切碎，非中文任务不划算。

---

## English

**Luoy-N1-Flash-Lite 128M** is a 138M-parameter Chinese chat model **trained from scratch** (random init, `--from_weight none`) on a self-built 6400-token BPE vocabulary. It ships as a single 147 MB Q8_0 GGUF and emits a `<think>` chain-of-thought before the final answer, learned from SFT data rather than a prompted template. Decoding runs at ~69 tok/s on a 4-core CPU. Best at casual Chinese conversation; expect hallucinations on facts and weak performance on code/math/long context. MIT licensed; training framework based on [MiniMind](https://github.com/jingyaogong/minimind).

---

## 许可

代码与权重：**MIT**（见 [LICENSE](./LICENSE)）。
训练框架 MiniMind 为 Apache-2.0，致谢见 [MODEL_CARD](./MODEL_CARD.md)。
