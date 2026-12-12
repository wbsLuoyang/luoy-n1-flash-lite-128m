#!/usr/bin/env python3
"""调用本地 llama-server（OpenAI 兼容）的最简示例。

先起服务:
    llama-server -m luoy-128m.gguf --alias luoy-n1-flash-lite-128m \
      -c 2048 -t 4 --jinja --temp 0.6 --top-p 0.9 --repeat-penalty 1.15 \
      --host 127.0.0.1 --port 8080

依赖: pip install openai
"""
import os
import re

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=os.environ.get("LUOY_API_KEY", "local"))


def chat(prompt: str, system: str = "你是 luoy，一个口语化、爱聊天的小助手。") -> tuple[str, str]:
    resp = client.chat.completions.create(
        model="luoy-n1-flash-lite-128m",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0.6,
        top_p=0.9,
        max_tokens=512,
    )
    text = resp.choices[0].message.content or ""
    # <think>…</think> 是模型作为普通文本输出的，需要自己剥
    think = "".join(re.findall(r"<think>(.*?)(?:</think>|$)", text, re.S)).strip()
    answer = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S).strip()
    return think, answer


if __name__ == "__main__":
    think, answer = chat("用一句话介绍你自己")
    if think:
        print("【思考】\n" + think + "\n")
    print("【回答】\n" + (answer or "(思考段用光了 max_tokens，请调大)") )
