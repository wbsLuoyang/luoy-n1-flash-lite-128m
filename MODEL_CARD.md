# Model Card — Luoy-N1-Flash-Lite 128M

## 基本信息

| 字段 | 值 |
|---|---|
| 模型名 | `luoy-n1-flash-lite-128m` |
| 版本 | v1（GGUF `luoy-n1-flash-lite-128m-qwen3-Q8_0.gguf`） |
| 架构 | Qwen3 式 decoder-only（MiniMind 实现），RMSNorm + GQA + SwiGLU + RoPE(1e6) |
| 参数量 | ≈ 138.3 M（tie_word_embeddings） |
| 层数 / hidden / FFN | 10 / 1024 / 3264 |
| 注意力 | 8 heads，4 KV heads，head_dim 128 |
| 词表 | 6400，自建 BPE；特殊符 `<|endoftext|>`(0) `<|im_start|>`(1) `<|im_end|>`(2) |
| 量化 | Q8_0（147,257,408 字节） |
| 训练序列长度 | pretrain 512 / SFT 768 |
| 建议推理上下文 | ≤ 2048 |
| 采样 | temp 0.6 / top_p 0.9 / repeat_penalty 1.15 |
| 语言 | 中文为主，英文可用但词表效率低 |
| 许可 | MIT（权重 + 本仓脚本） |

## 训练来源

**从头训练（from scratch）**，不是任何现成模型上的续训或微调的"改名版"。判据：

1. 预训练脚本 `training/pretrain_128m.slurm` 明确使用 `--from_weight none`；训练框架注释：*"为none则从头开始"*。
2. 词表 6400 是本项目自建 BPE，任何公开中文小模型都没有这套 vocab；`token_embd.weight` 形状 `[1024, 6400]`。
3. 形状 10 层 / 1024 hidden / head_dim 128 / kv 4 / FFN 3264 与任一无公开权重可对应（30M–0.6B 区间无此组合的公开检查点）。

流水线：

1. **语料**（`training/gen_pretrain_128m.py`）：MiMo API 批量生成中文知识文本（20 主题，800–2000 字/条，目标 3000 条）+ 既有知识/SFT 数据去标注后转纯文本，合成 `pretrain_128m.jsonl`；v2 追加 `pretrain_corpus_128m.jsonl`。
2. **预训练**（`training/pretrain_128m.slurm` / `full_v2.slurm`）：随机初始化，bf16，单卡 DCU，lr 5e-4，bs 32，accum 4，seq 512，3 epochs（v2 为 2 epochs）。
3. **SFT**（`training/sft_128m.slurm`）：接预训练权重，lr 2e-5，bs 24，seq 768，3 epochs，数据为口语人设对话 + 带 `<think>` 段的思维链样本（`sft_luoy_128m.jsonl`）。
4. **导出**（`training/gguf_v3.slurm`）：`convert_hf_to_gguf.py`（含 qwen3 架构补丁）→ f16 → Q8_0。

训练框架：[jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0）。
预训练语料由小米 MiMo API（`mimo-v2.6-flash`）生成，属合成数据；若用于商业场景，请自行确认上游 API 条款。

## 实测性能

服务器环境：x86_64，4 核，无 GPU，`llama-server` 的 `-t 2`，Q8_0，`-c 2048`。

| 指标 | 值 |
|---|---|
| 生成速度 | **69.4 tok/s** |
| 提示词处理 | 39.7 tok/s |
| 常驻内存 | ≈ 190 MB（模型 147 MB + 2048 上下文 KV 约 40 MB） |
| 首 token 延迟 | 量级 20–30 ms/提示 token |

## 已知局限

- **定位**：日常中文口语对话为主；复杂推理、代码、长文档属于下一版扩规模的范围。
- **知识来源**：预训练语料为 LLM 合成文本，涉及事实/数字/专业结论请自行核对，不建议直接作为资料源。
- **安全**：未做安全对齐与拒答训练，生产使用建议自行加内容过滤。
- **上下文**：训练长度 512/768，建议推理 ≤ 2048。
- **词表**：6400 词表对中文口语高效，英文/代码 token 化效率较低。
- **重复控制**：长回复建议 `repeat_penalty 1.15`。

## 思维链说明

`<think>…</think>` 是模型作为**普通文本**输出的段落（不是特殊 token、也不是客户端注入的模板），来自 SFT 数据训练。因此：

- 需要给足 `max_tokens`（≥256），否则会被截断在思考段（本仓 README 的示例即截断样本）；
- 思考段以 `</think>` 闭合；想要"只出答案"可在 system 里要求"不要输出思考过程"。

## 引用

```bibtex
@misc{luoy_n1_flash_lite_128m,
  title  = {Luoy-N1-Flash-Lite 128M: a from-scratch Chinese chat model with a learned chain of thought},
  author = {Luoy (wbsLuoyang)},
  year   = {2026},
  url    = {https://github.com/wbsLuoyang/luoy-n1-flash-lite-128m}
}
```
