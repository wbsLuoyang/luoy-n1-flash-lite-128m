#!/usr/bin/env bash
# 用 llama.cpp 的最短路径
# 1) 取模型
#    curl -L -o luoy-128m.gguf \
#      https://github.com/wbsLuoyang/luoy-n1-flash-lite-128m/releases/latest/download/luoy-n1-flash-lite-128m-qwen3-Q8_0.gguf
# 2) 跑本脚本
set -euo pipefail
MODEL="${1:-luoy-128m.gguf}"

# --- 一次性问答（命令行） ---
llama-cli -m "$MODEL" \
  -c 2048 --jinja -t 4 \
  -p "<|im_start|>user
用一句话介绍你自己<|im_end|>
<|im_start|>assistant
" \
  -n 256 --temp 0.6 --top-p 0.9 --repeat-penalty 1.15

# --- 常驻 OpenAI 兼容服务 ---
# llama-server -m "$MODEL" --alias luoy-n1-flash-lite-128m \
#   -c 2048 -t 4 --jinja --temp 0.6 --top-p 0.9 --repeat-penalty 1.15 \
#   --host 127.0.0.1 --port 8080
#
# curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
#   -d '{"messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":256,"temperature":0.6}'
