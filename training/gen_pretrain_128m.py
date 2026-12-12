#!/usr/bin/env python3
"""生成 128M 预训练语料：MiMo API 批量生成中文文本 → JSONL {"text": "..."}"""
import json, os, time, random, sys
import urllib.request

API_URL = "https://api.xiaomimimo.com/v1/chat/completions"
API_KEY = os.environ.get("MIMO_API_KEY", "")
MODEL = "mimo-v2.6-flash"
OUT = "/root/pretrain_128m.jsonl"

# 多样化主题覆盖
TOPICS = [
    "自然科学：物理、化学、生物、天文、地理",
    "数学：代数、几何、概率统计、微积分入门",
    "计算机科学：编程语言、算法、操作系统、网络",
    "人工智能：机器学习、深度学习、自然语言处理",
    "历史：中国历史、世界历史、重大事件",
    "地理：各国概况、地形气候、自然资源",
    "文学：古典文学、现代文学、诗歌散文",
    "哲学：中西方哲学、逻辑学、伦理学",
    "医学健康：常见疾病、营养学、中医养生",
    "经济金融：宏观经济、货币银行、投资理财",
    "法律：宪法、民法、刑法基础常识",
    "心理学：认知心理学、社会心理学、情绪管理",
    "音乐美术：音乐史、绘画流派、艺术鉴赏",
    "体育运动：各类运动规则、体育史、健身知识",
    "日常生活：烹饪、旅行、家居、生活窍门",
    "工程技术：机械、电子、建筑、材料科学",
    "农业：种植技术、畜牧业、农业现代化",
    "环保生态：气候变化、物种保护、可持续发展",
    "航天航空：火箭、卫星、空间站、宇宙探索",
    "军事：武器装备、军事历史、国防知识",
]

PROMPT_TEMPLATE = """请围绕以下主题写一段丰富、详实的中文知识文本，大约{length}字。
要求：内容准确、语言流畅自然、信息密度高、覆盖多个知识点。
直接输出文本内容，不要标题、不要列表符号、不要"好的"之类的开场白。

主题：{topic}"""

def call_mimo(prompt, max_tokens=2048):
    data = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.8,
    }).encode("utf-8")
    req = urllib.request.Request(API_URL, data=data, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    })
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  API错误: {e}", flush=True)
        return None

def convert_existing_data():
    """把现有的 SFT/知识数据转成纯文本"""
    texts = []
    # 知识修正数据
    for f in ["/root/user-center/data/sft_fix3.jsonl", "/root/user-center/data/sft_fix4.jsonl"]:
        if not os.path.exists(f):
            continue
        with open(f, encoding="utf-8") as fp:
            for line in fp:
                try:
                    row = json.loads(line)
                    convs = row.get("conversations", [])
                    for c in convs:
                        content = c.get("content", "")
                        # 去掉think标签，只留正文
                        if "##" in content:
                            parts = content.split("##")
                            content = parts[-1] if len(parts) > 1 else content
                        content = content.replace("##", "").strip()
                        if len(content) > 20:
                            texts.append(content)
                except:
                    pass
    print(f"从现有数据提取 {len(texts)} 段文本", flush=True)
    return texts

def main():
    # 收集已有数据
    existing = convert_existing_data()
    
    # 写入 JSONL
    count = 0
    with open(OUT, "w", encoding="utf-8") as fp:
        for t in existing:
            fp.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
            count += 1
    
    # MiMo 生成补充语料
    target = 3000  # 目标生成条数
    lengths = [800, 1000, 1200, 1500, 2000]  # 多样化长度
    
    for i in range(target):
        topic = random.choice(TOPICS)
        length = random.choice(lengths)
        prompt = PROMPT_TEMPLATE.format(topic=topic, length=length)
        
        text = call_mimo(prompt, max_tokens=min(length * 2, 4096))
        if text and len(text) > 100:
            with open(OUT, "a", encoding="utf-8") as fp:
                fp.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            count += 1
        
        if (i + 1) % 50 == 0:
            print(f"进度: {i+1}/{target}, 总条数: {count}", flush=True)
        
        # 限速
        time.sleep(0.3)
    
    print(f"\n完成！共生成 {count} 条预训练数据 → {OUT}", flush=True)
    sz = os.path.getsize(OUT) / 1024 / 1024
    print(f"文件大小: {sz:.1f} MB", flush=True)

if __name__ == "__main__":
    main()
