"""Build clean bilingual 2k-4k SFT + fact-update/correction/roleplay dataset for RetNet-v2.

Chat format (dedicated single-token role markers from tokenizer_32k.json):
    <|bos|>
    <|im_start|><|system|>\n{system}<|im_end|>\n
    <|im_start|><|user|>\n{user}<|im_end|>\n
    <|im_start|><|assistant|>\n{assistant}<|im_end|>\n ... <|eos|>

Codes in wcode array (uint8):
    0 = pad / ignored
    1 = dialogue assistant target (natural multi-turn ZH/EN chat & roleplay)
    2 = prompt / context (including mistaken assistant turns before user correction)
    3 = dense LM pretrain replay
    4 = memory / update / correction / role-consistency assistant target

Strict quality & anti-pollution rules:
- Zero DeepSeek/OpenAI/ChatGPT/Claude/GPT-4 self-identification leakage.
- Zero unclosed <think> tags; strip raw <think>...</think> blocks for crisp conversational replies.
- Complete conversations only (always start from turn 0, end on complete assistant turn).
- Strictly disjoint train/val splits by group hash AND disjoint template/entity pools for programmatic trajectories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
IM_START = 3
IM_END = 4
SYS_ID = 5
USR_ID = 6
AST_ID = 7

BAD_IDENTITY_RE = re.compile(
    r"(deepseek|openai|chatgpt|gpt-?4|gpt-?3\.5|anthropic|claude|qwen|通义千问|文心一言|讯飞星火|深度求索)",
    re.IGNORECASE,
)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def clean_assistant_text(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    t = text.strip()
    if "<think>" in t.lower():
        if "</think>" not in t.lower():
            return None
        t = THINK_BLOCK_RE.sub("", t).strip()
    if len(t) < 2 or len(t) > 5000:
        return None
    if BAD_IDENTITY_RE.search(t):
        return None
    return t


def encode_conversation(
    tok: Tokenizer,
    messages: List[Dict[str, str]],
    target_code: int,
    max_len: int,
    masked_assistant_indices: Optional[set] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Encode a complete conversation with exact assistant-only target masking."""
    masked_assistant_indices = masked_assistant_indices or set()
    nl_ids = tok.encode("\n").ids

    ids: List[int] = [BOS_ID]
    codes: List[int] = [2]
    n_supervised = 0

    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"].strip()
        if not content:
            return None
        if role == "system":
            role_id = SYS_ID
        elif role == "user":
            role_id = USR_ID
        elif role == "assistant":
            role_id = AST_ID
        else:
            return None

        header = [IM_START, role_id] + nl_ids
        body = tok.encode(content).ids
        is_last = idx == len(messages) - 1
        footer = [IM_END, EOS_ID] if (is_last and role == "assistant") else ([IM_END] + nl_ids)

        # Header is always context (code 2)
        ids.extend(header)
        codes.extend([2] * len(header))

        if role == "assistant" and idx not in masked_assistant_indices:
            ids.extend(body)
            codes.extend([target_code] * len(body))
            ids.extend(footer)
            codes.extend([target_code] * len(footer))
            n_supervised += len(body) + len(footer)
        else:
            ids.extend(body)
            codes.extend([2] * len(body))
            ids.extend(footer)
            codes.extend([2] * len(footer))

        if len(ids) > max_len + 1:
            return None

    if n_supervised < 4:
        return None

    arr_ids = np.full(max_len + 1, PAD_ID, dtype=np.uint16)
    arr_codes = np.zeros(max_len + 1, dtype=np.uint8)
    arr_ids[: len(ids)] = ids
    arr_codes[: len(codes)] = codes
    return arr_ids, arr_codes


# ---------------------------------------------------------------------------
# Programmatic bilingual 512..4096 memory / update / correction / roleplay
# ---------------------------------------------------------------------------

TRAIN_ZH_CITIES = ["成都", "杭州", "苏州", "青岛", "厦门", "南京", "长沙", "西安", "大理", "宁波", "珠海", "昆明", "武汉", "大连"]
EVAL_ZH_CITIES = ["桂林", "泉州", "合肥", "福州"]

TRAIN_ZH_PLACES = ["云栖书屋", "星河咖啡馆", "青石茶楼", "松林客栈", "南湖剧场", "白鹭展厅", "翠微民宿", "月光酒馆", "林间木屋", "海风驿站"]
EVAL_ZH_PLACES = ["竹影山庄", "听雨轩", "灯塔旅社"]

TRAIN_ZH_NAMES = ["林远", "苏晴", "周铭", "陈汐", "顾沉", "叶宁", "沈澈", "陆瑶", "许安", "唐昭", "白露", "宋辞"]
EVAL_ZH_NAMES = ["谢砚", "程岚", "纪舟", "温言"]

TRAIN_EN_CITIES = ["Kyoto", "Lisbon", "Vienna", "Montreal", "Oslo", "Prague", "Zurich", "Seattle", "Dublin", "Florence", "Munich", "Sydney"]
EVAL_EN_CITIES = ["Reykjavik", "Edinburgh", "Valencia"]

TRAIN_EN_NAMES = ["Elena", "Marcus", "Clara", "Julian", "Nadia", "Arthur", "Soren", "Mina", "Theo", "Iris", "Felix", "Hana"]
EVAL_EN_NAMES = ["Rowan", "Freya", "Darius"]

ZH_DISTRACTORS = [
    ("最近周末我总想找点轻松的事做，你平时有什么推荐吗？", "可以从短途散步、整理书单或尝试一道新菜开始，节奏慢一点反而更容易放松。"),
    ("下雨天待在室内听雨声其实挺舒服的。", "确实，泡一杯热茶再翻几页平时没空看的书，整个下午都会很安静。"),
    ("你觉得养成早睡习惯最关键的是什么？", "最关键的是固定起床时间，并且睡前四十分钟尽量放下手机，让大脑慢慢降温。"),
    ("我想学一点摄影构图的基础，有什么简单口诀吗？", "先记住三分法、留白和前景引导线，拍之前先确定画面里唯一的主角就够用很久。"),
    ("平时记笔记用纸笔还是电子文档更好？", "思考和理思路用纸笔更专注，归档和检索则用电子文档更省事，两者配合最顺手。"),
    ("秋天傍晚的风吹着特别舒服，适合出门散步。", "是的，趁天黑前走上二三十分钟，既能活动筋骨也能顺便放空一下。"),
    ("煮咖啡的时候水温太高是不是容易发苦？", "没错，一般手冲控制在九十度左右，过高容易把焦苦味过度萃取出来。"),
    ("看一部老电影的时候，最打动你的通常是什么？", "往往不是大场面，而是人物在细节里的停顿和真诚的对话，越克制越有余味。"),
]

EN_DISTRACTORS = [
    ("What makes a rainy afternoon feel cozy to you?", "A warm cup of tea, a quiet room, and finally picking up a book you have been meaning to read."),
    ("Do you have a simple tip for staying focused while studying?", "Try working in 30-minute blocks with your phone in another room, then take a real 5-minute break."),
    ("I enjoy cooking simple weeknight dinners from scratch.", "One-pan roasted vegetables with herbs and a quick grain are hard to beat when you want something fresh and easy."),
    ("Walking outside in the late afternoon always clears my head.", "Even twenty minutes without headphones helps reset your attention after a long day indoors."),
    ("What is a beginner-friendly habit for learning photography?", "Pay attention to where the light comes from first, and simplify the background before pressing the shutter."),
    ("Paper notebooks still feel nicer for brainstorming than apps.", "Writing by hand slows your thoughts down just enough to notice connections you might skip when typing."),
]


def build_filler_turns(rng: random.Random, lang: str, target_turns: int) -> List[Dict[str, str]]:
    pool = ZH_DISTRACTORS if lang == "zh" else EN_DISTRACTORS
    turns = []
    for _ in range(target_turns):
        u, a = rng.choice(pool)
        turns.append({"role": "user", "content": u})
        turns.append({"role": "assistant", "content": a})
    return turns


ZH_NATURAL_SYSTEM_PROMPTS = [
    "你是一个自然、友善、简洁的中文对话助手。",
    "你是一个乐于助人、表达清晰自然的中文助手。",
    "你是一个认真倾听用户问题、回复真诚且简洁的AI伙伴。",
    "你是一个细心、诚实且能准确记住对话细节的中文助手。",
    "你是一个知识面广、聊天风格轻松自然的双语助手。",
    "你是一个擅长日常交流、倾听与轻度角色互动的对话助手。",
]

EN_NATURAL_SYSTEM_PROMPTS = [
    "You are a helpful, friendly, and concise assistant.",
    "You are a thoughtful conversational partner who listens carefully and replies clearly.",
    "You are a helpful bilingual assistant who keeps track of details accurately.",
]


def maybe_add_system_prompt(rng: random.Random, msgs: List[Dict[str, str]], src_name: str) -> List[Dict[str, str]]:
    """Attach diverse natural system prompts to 50% of system-less dialogues so system prompts work naturally."""
    if msgs and msgs[0]["role"] == "system":
        return msgs
    if rng.random() < 0.50:
        pool = ZH_NATURAL_SYSTEM_PROMPTS if src_name.startswith("zh_") else EN_NATURAL_SYSTEM_PROMPTS
        return [{"role": "system", "content": rng.choice(pool)}] + msgs
    return msgs


def generate_programmatic_memory_examples(
    rng: random.Random,
    n_examples: int,
    split: str,
    max_len: int,
) -> List[Tuple[List[Dict[str, str]], set, str]]:
    """Generate diverse bilingual fact-update, user-correction, roleplay, & abstention dialogues."""
    zh_cities = TRAIN_ZH_CITIES if split == "train" else EVAL_ZH_CITIES
    zh_places = TRAIN_ZH_PLACES if split == "train" else EVAL_ZH_PLACES
    zh_names = TRAIN_ZH_NAMES if split == "train" else EVAL_ZH_NAMES
    en_cities = TRAIN_EN_CITIES if split == "train" else EVAL_EN_CITIES
    en_names = TRAIN_EN_NAMES if split == "train" else EVAL_EN_NAMES

    # Length buckets: 0 (short), 4 (~260 tok), 14 (~850 tok, beyond SWA!), 28 (~1650 tok), 44 (~2550 tok), 56 (~3250 tok)
    filler_buckets = [0, 4, 14, 28, 44, 56] if max_len >= 4096 else [0, 4, 14, 24]
    records = []

    for i in range(n_examples):
        kind = i % 6
        n_fill = rng.choice(filler_buckets)

        if kind == 0:
            # ZH Fact Update across distance (short to 3k+, diverse natural phrasings & single/dual facts)
            c1, c2 = rng.sample(zh_cities, 2)
            p1, p2 = rng.sample(zh_places, 2)
            sys_m = rng.choice(ZH_NATURAL_SYSTEM_PROMPTS)
            use_sys = rng.random() < 0.65
            msgs = [{"role": "system", "content": sys_m}] if use_sys else []
            if rng.random() < 0.40:
                # Casual single-attribute update (e.g. travel city, color, drink, meeting day)
                attr_kind = rng.choice(["city", "color", "drink"])
                if attr_kind == "city":
                    u1, a1 = f"我原计划去{c1}出差。", f"好的，记下了，计划去{c1}。"
                    u2, a2 = f"刚改了，改成去{c2}了。", f"明白，已更新为去{c2}。"
                    q = rng.choice(["我最后要去哪出差？", "我现在改去哪个城市了？", "帮我确认一下最终出差城市。"])
                    ans = rng.choice([f"你最新改成了去{c2}出差。", f"最后定下来是去{c2}，不再去{c1}了。", f"现在是去{c2}。"])
                elif attr_kind == "color":
                    col1, col2 = rng.sample(["蓝色", "红色", "绿色", "紫色", "黄色", "黑色", "白色"], 2)
                    u1, a1 = f"我以前最喜欢的颜色是{col1}。", f"记住了，你之前最喜欢{col1}。"
                    u2, a2 = f"不过最近换成最喜欢{col2}了。", f"好的，现在你最喜欢的是{col2}。"
                    q = rng.choice(["我现在最喜欢什么颜色？", "我刚更新的最喜欢的颜色是哪种？"])
                    ans = rng.choice([f"你现在最喜欢的颜色是{col2}。", f"你刚刚换成了{col2}，不再是之前的{col1}了。"])
                else:
                    d1, d2 = rng.sample(["拿铁", "美式", "绿茶", "乌龙茶", "柠檬水", "热可可"], 2)
                    u1, a1 = f"下午开会我想点一杯{d1}。", f"好的，先帮你记一杯{d1}。"
                    u2, a2 = f"等下，我改主意了，换成{d2}吧。", f"没问题，已经帮你换成{d2}了。"
                    q = rng.choice(["我最后决定喝什么来着？", "我改点哪款饮品了？"])
                    ans = rng.choice([f"你最后改点了{d2}。", f"已经换成{d2}了，不是之前的{d1}。"])
                msgs.extend([{"role": "user", "content": u1}, {"role": "assistant", "content": a1}])
                if n_fill > 0:
                    msgs.extend(build_filler_turns(rng, "zh", max(1, n_fill // 3)))
                msgs.extend([{"role": "user", "content": u2}, {"role": "assistant", "content": a2}])
                if n_fill > 0:
                    msgs.extend(build_filler_turns(rng, "zh", n_fill))
                msgs.extend([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])
            else:
                msgs.extend([
                    {"role": "user", "content": f"先记一下，我这周末原本打算去{c1}，约在{p1}碰面。"},
                    {"role": "assistant", "content": f"好的，我记下了：你原本计划周末去{c1}，在{p1}碰面。"},
                ])
                msgs.extend(build_filler_turns(rng, "zh", max(1, n_fill // 3)))
                msgs.extend([
                    {"role": "user", "content": f"对了，计划有变！目的地改成{c2}了，碰面地点也改成了{p2}。"},
                    {"role": "assistant", "content": f"明白，已经更新为去{c2}，在{p2}碰面，不再去之前的{c1}和{p1}了。"},
                ])
                msgs.extend(build_filler_turns(rng, "zh", n_fill))
                q_variants = [
                    "我最后定下来要去哪座城市、在什么地方碰面来着？",
                    "帮我确认一下更新后的周末目的地和碰面地点。",
                    "现在我们约好去哪个城市、哪家店见面？",
                ]
                a_variants = [
                    f"根据你最新更新的计划，目的地已经改为{c2}，碰面地点是{p2}。",
                    f"你最后定下来是去{c2}，在{p2}碰面。",
                    f"最新安排是去{c2}，见面地点换成了{p2}（不再去{c1}的{p1}）。",
                ]
                msgs.append({"role": "user", "content": rng.choice(q_variants)})
                msgs.append({"role": "assistant", "content": rng.choice(a_variants)})
            records.append((msgs, set(), "zh_fact_update"))

        elif kind == 1:
            # ZH Explicit User Correction Recovery (mistaken assistant turn MASKED!)
            user_role, asst_role, wrong_name = rng.sample(zh_names, 3)
            place = rng.choice(zh_places)
            msgs = [
                {"role": "system", "content": "你是一个认真倾听用户设定并能及时接受纠正的中文对话伙伴。"},
                {"role": "user", "content": f"我们来玩个轻度故事接龙吧：我扮演{user_role}，你扮演{asst_role}，我们现在都在{place}门口。"},
                {"role": "assistant", "content": f"没问题，我是{asst_role}。{user_role}，你准备好了吗？我们一起进去看看吧。"},
            ]
            msgs.extend(build_filler_turns(rng, "zh", min(n_fill, 16)))
            # Deliberately mistaken assistant turn (index to be MASKED!)
            mistake_idx = len(msgs) + 1
            msgs.extend([
                {"role": "user", "content": "那我们现在该先做点什么？"},
                {"role": "assistant", "content": f"走吧{wrong_name}，我们赶紧出发去找{user_role}汇合！"},
                {"role": "user", "content": f"等等，你搞混了！我就是{user_role}，我就在你面前，你才是{asst_role}，也没有什么{wrong_name}。"},
                {"role": "assistant", "content": f"抱歉，刚才是我记混了！对，你就是{user_role}，就在我面前，我是{asst_role}。我们现在就在{place}门口，先推门看看里面有什么动静吧。"},
            ])
            records.append((msgs, {mistake_idx}, "zh_correction_recovery"))

        elif kind == 2:
            # ZH Counterfactual Condition-to-Choice matching across distance
            p_a, p_b = rng.sample(zh_places, 2)
            budget_low, budget_high = rng.choice([(80, 260), (100, 320), (60, 200)])
            pick_cheap = bool(rng.randint(0, 1))
            if pick_cheap:
                cond_init = f"预算宽松，人均{budget_high + 40}元以内都行"
                cond_upd = f"还是省着点花，人均不能超过{budget_low + 20}元"
                ans_p = p_a
                ans_reason = f"人均{budget_low}元，符合你最新要求的不超过{budget_low + 20}元预算"
            else:
                cond_init = f"人均最好不超过{budget_low + 20}元"
                cond_upd = f"朋友请客，这次优先选环境更好、人均{budget_high}元左右的"
                ans_p = p_b
                ans_reason = f"人均{budget_high}元且环境更好，符合你最新更新的要求"
            order_ab = bool(rng.randint(0, 1))
            opt_text = (
                f"1. {p_a}（人均{budget_low}元，简餐环境）\n2. {p_b}（人均{budget_high}元，安静雅致环境）"
                if order_ab else
                f"1. {p_b}（人均{budget_high}元，安静雅致环境）\n2. {p_a}（人均{budget_low}元，简餐环境）"
            )
            msgs = [
                {"role": "system", "content": "你是一个能根据用户最新条件准确筛选推荐的中文助手。"},
                {"role": "user", "content": f"我晚点想找地方聚会，最初想法是{cond_init}。"},
                {"role": "assistant", "content": "好的，记下你的初步要求了。"},
                {"role": "user", "content": f"刚改主意了，按这个最新标准来：{cond_upd}。"},
                {"role": "assistant", "content": f"没问题，已按你的最新标准更新：{cond_upd}。"},
            ]
            msgs.extend(build_filler_turns(rng, "zh", n_fill))
            msgs.append({"role": "user", "content": f"现在有这两个备选，按我最新要求应该选哪一家？\n{opt_text}"})
            msgs.append({"role": "assistant", "content": f"建议选{ans_p}，因为它{ans_reason}。"})
            records.append((msgs, set(), "zh_condition_choice"))

        elif kind == 3:
            # ZH Unknown Information Abstention (do NOT hallucinate names/facts!)
            n1 = rng.choice(zh_names)
            c1 = rng.choice(zh_cities)
            msgs = [
                {"role": "system", "content": "你是一个诚实的中文助手；如果对话里没提到某个信息，直接说明不知道，绝不编造。"},
                {"role": "user", "content": f"我叫{n1}，目前住在{c1}。"},
                {"role": "assistant", "content": f"你好{n1}！很高兴认识来自{c1}的你。"},
            ]
            msgs.extend(build_filler_turns(rng, "zh", min(n_fill, 18)))
            q, missing = rng.choice([
                ("你还记得我养的宠物叫什么名字吗？", "宠物名字"),
                ("我之前告诉过你我的生日是哪天吗？", "生日"),
                ("我刚才说我最喜欢的电影是哪一部？", "最喜欢的电影"),
            ])
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": f"我们在之前的对话里还没有提到过你的{missing}，我目前只知道你叫{n1}、住在{c1}。如果你愿意，现在可以告诉我。"})
            records.append((msgs, set(), "zh_unknown_abstention"))

        elif kind == 4:
            # EN Fact Update across distance (diverse single-turn & multi-turn phrasings)
            c1, c2 = rng.sample(en_cities, 2)
            n1, n2 = rng.sample(en_names, 2)
            msgs = [{"role": "system", "content": rng.choice(EN_NATURAL_SYSTEM_PROMPTS)}] if rng.random() < 0.65 else []
            if rng.random() < 0.40:
                col1, col2 = rng.sample(["blue", "green", "red", "purple", "orange", "teal", "yellow"], 2)
                msgs.extend([
                    {"role": "user", "content": f"My favorite color was {col1}, but I just switched to {col2}. What is my current favorite color?"},
                    {"role": "assistant", "content": rng.choice([
                        f"Your current favorite color is {col2}.",
                        f"Since you switched from {col1}, your current favorite color is {col2}.",
                    ])},
                ])
            else:
                msgs.extend([
                    {"role": "user", "content": f"Quick note: my friend {n1} and I planned to fly to {c1} next month."},
                    {"role": "assistant", "content": f"Got it—you and {n1} are planning a trip to {c1} next month."},
                ])
                msgs.extend(build_filler_turns(rng, "en", max(1, n_fill // 3)))
                msgs.extend([
                    {"role": "user", "content": f"Actually, we changed plans: we are heading to {c2} instead, and {n2} is joining in place of {n1}."},
                    {"role": "assistant", "content": f"Updated! You are now going to {c2} with {n2} instead of {c1} with {n1}."},
                ])
                msgs.extend(build_filler_turns(rng, "en", n_fill))
                msgs.append({"role": "user", "content": "Before I book tickets, remind me of the updated destination and who is coming with me."})
                msgs.append({"role": "assistant", "content": rng.choice([
                    f"Based on your latest update, the destination is {c2} and {n2} is coming with you.",
                    f"You updated the trip to {c2}, and {n2} is going with you instead of {n1}.",
                ])})
            records.append((msgs, set(), "en_fact_update"))

        else:
            # EN Commitment Consistency & Roleplay Continuity (accepting user "yes"!)
            hero, partner = rng.sample(en_names, 2)
            city = rng.choice(en_cities)
            msgs = [
                {"role": "system", "content": "You are an engaging conversational partner who keeps promises and stays consistent in light roleplay."},
                {"role": "user", "content": f"Let's do a quick adventure scene. I'm {hero}, and you're my guide {partner} in {city}."},
                {"role": "assistant", "content": f"Sounds great! I'm {partner}. Ready to explore the old harbor of {city} together, {hero}?"},
                {"role": "user", "content": "Yes, lead the way!"},
                {"role": "assistant", "content": f"Follow me, {hero}! I'll grab the lantern and guide you down the cobblestone lane toward the harbor—just watch your step by the archway."},
            ]
            records.append((msgs, set(), "en_commitment_roleplay"))

    return records


def download_modelscope(repo_id: str, filename: str, dest_dir: Path) -> Path:
    url = f"https://modelscope.cn/datasets/{repo_id}/resolve/master/{filename}"
    dest = dest_dir / repo_id.replace("/", "_") / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "RetNet-v2-SFT/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        shutil.copyfileobj(resp, f, length=2 * 1024 * 1024)
    tmp.rename(dest)
    return dest


def extract_conversations_from_parquet(path: Path, max_rows: int) -> List[List[Dict[str, str]]]:
    """Read standard HF chat parquet (`messages` or `conversations` column)."""
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    col = "messages" if "messages" in cols else ("conversations" if "conversations" in cols else None)
    if col is None:
        return []
    tbl = pf.read(columns=[col])
    raw_list = tbl.column(col).to_pylist()
    out = []
    for item in raw_list:
        if len(out) >= max_rows:
            break
        if not isinstance(item, list) or len(item) < 2:
            continue
        msgs = []
        valid = True
        for m in item:
            if not isinstance(m, dict):
                valid = False
                break
            role = (m.get("role") or m.get("from") or "").lower()
            content = m.get("content") or m.get("value") or ""
            if role in ("human", "user", "prompter"):
                role = "user"
            elif role in ("gpt", "assistant", "bot"):
                role = "assistant"
            elif role == "system":
                role = "system"
            else:
                valid = False
                break
            if role == "assistant":
                content = clean_assistant_text(content)
                if content is None:
                    valid = False
                    break
            else:
                if not isinstance(content, str) or not content.strip() or BAD_IDENTITY_RE.search(content):
                    valid = False
                    break
                content = content.strip()
            msgs.append({"role": role, "content": content})
        if not valid:
            continue
        # Ensure it ends on assistant turn and has at least one user+assistant pair
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        non_sys = [m for m in msgs if m["role"] != "system"]
        if len(non_sys) < 2 or non_sys[0]["role"] != "user":
            continue
        # Verify alternating user/assistant after optional system
        ok_alt = True
        for j, m in enumerate(non_sys):
            expected = "user" if j % 2 == 0 else "assistant"
            if m["role"] != expected:
                ok_alt = False
                break
        if ok_alt:
            out.append(msgs)
    return out


def pack_lm_replay_rows(pretrain_dir: Path, n_rows: int, seq_len: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shards = sorted(pretrain_dir.glob("*.bin"))
    mms = [np.memmap(s, dtype=np.uint16, mode="r") for s in shards]
    ids = np.full((n_rows, seq_len + 1), PAD_ID, dtype=np.uint16)
    codes = np.zeros((n_rows, seq_len + 1), dtype=np.uint8)
    # Mixed lengths (1024 / 2048 / 4096) so bucketed SFT batches stay fast while covering full 4k LM continuity
    len_choices = [b for b in (1024, 2048, seq_len) if b <= seq_len]
    for i in range(n_rows):
        mm = mms[int(rng.integers(0, len(mms)))]
        L = len_choices[int(rng.integers(0, len(len_choices)))]
        if len(mm) <= L + 1:
            L = min(L, len(mm) - 1)
        off = int(rng.integers(0, len(mm) - (L + 1)))
        ids[i, : L + 1] = mm[off : off + L + 1]
        codes[i, : L + 1] = 3
    return ids, codes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--pretrain-train-dir", type=Path, required=True)
    parser.add_argument("--pretrain-val-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shm-dir", type=Path, default=Path("/dev/shm/retnet_v2_sft_dl"))
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tok = Tokenizer.from_file(str(args.tokenizer))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.shm_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pull clean bilingual open multi-turn chat datasets from ModelScope (verified file paths)
    sft_sources = [
        ("zh_everyday", "opencsg/smoltalk-chinese", ["everyday.parquet"], 7500),
        ("zh_roleplay", "opencsg/smoltalk-chinese", ["role-playing.parquet"], 5000),
        ("zh_docqa", "opencsg/smoltalk-chinese", ["document-qa.parquet"], 5000),
        ("zh_advice", "opencsg/smoltalk-chinese", ["advice-seeking.parquet"], 3500),
        ("zh_info", "opencsg/smoltalk-chinese", ["information-seeking.parquet"], 3500),
        ("zh_creative", "opencsg/smoltalk-chinese", ["creative-writing.parquet"], 2500),
        ("zh_edit_sum", "opencsg/smoltalk-chinese", ["editing.parquet", "summary.parquet", "rewrite.parquet", "format-constrain.parquet"], 4000),
        ("zh_translate", "opencsg/smoltalk-chinese", ["translate.parquet"], 1500),
        ("en_everyday", "HuggingFaceTB/smoltalk", ["data/everyday-conversations/train-00000-of-00001.parquet"], 3000),
        ("en_syschat", "HuggingFaceTB/smoltalk", ["data/systemchats-30k/train-00000-of-00001.parquet"], 9000),
        ("en_rewrite", "HuggingFaceTB/smoltalk", ["data/smol-rewrite/train-00000-of-00001.parquet"], 5000),
        ("en_summarize", "HuggingFaceTB/smoltalk", ["data/smol-summarize/train-00000-of-00001.parquet"], 5000),
    ]

    train_ids_list, train_codes_list, train_meta = [], [], []
    val_ids_list, val_codes_list, val_meta = [], [], []

    for src_name, repo, files, cap in sft_sources:
        collected = []
        for fn in files:
            try:
                p = download_modelscope(repo, fn, args.shm_dir)
                rows = extract_conversations_from_parquet(p, cap - len(collected))
                p.unlink(missing_ok=True)
                collected.extend(rows)
                if len(collected) >= cap:
                    break
            except Exception as e:
                print(f"[sft] WARN {src_name} {fn}: {e}", flush=True)
        print(f"[sft] {src_name}: extracted {len(collected):,} clean conversations", flush=True)

        kept_tr = kept_va = 0
        for idx, msgs in enumerate(collected):
            gid = hashlib.sha256(msgs[0]["content"].encode("utf-8")).hexdigest()[:16]
            msgs_aug = maybe_add_system_prompt(rng, msgs, src_name)
            enc = encode_conversation(tok, msgs_aug, target_code=1, max_len=args.seq_len)
            if enc is None:
                continue
            is_val = int(gid[:4], 16) % 50 == 0  # 2% deterministic group-disjoint val
            if is_val and kept_va < 250:
                val_ids_list.append(enc[0])
                val_codes_list.append(enc[1])
                val_meta.append({"source": src_name, "objective": "dialogue", "group": gid})
                kept_va += 1
            else:
                train_ids_list.append(enc[0])
                train_codes_list.append(enc[1])
                train_meta.append({"source": src_name, "objective": "dialogue", "group": gid})
                kept_tr += 1
        print(f"[sft]   packed {src_name}: train={kept_tr:,} val={kept_va:,}", flush=True)

    # 2. Generate programmatic 512..4096 bilingual memory/update/correction/roleplay trajectories
    prog_train = generate_programmatic_memory_examples(rng, 9000, split="train", max_len=args.seq_len)
    prog_val = generate_programmatic_memory_examples(random.Random(args.seed + 999), 240, split="val", max_len=args.seq_len)
    tr_mem = va_mem = 0
    for msgs, masked_idx, kind in prog_train:
        enc = encode_conversation(tok, msgs, target_code=4, max_len=args.seq_len, masked_assistant_indices=masked_idx)
        if enc is not None:
            train_ids_list.append(enc[0])
            train_codes_list.append(enc[1])
            train_meta.append({"source": kind, "objective": "memory"})
            tr_mem += 1
    for msgs, masked_idx, kind in prog_val:
        enc = encode_conversation(tok, msgs, target_code=4, max_len=args.seq_len, masked_assistant_indices=masked_idx)
        if enc is not None:
            val_ids_list.append(enc[0])
            val_codes_list.append(enc[1])
            val_meta.append({"source": kind, "objective": "memory"})
            va_mem += 1
    print(f"[sft] programmatic 512..4096 memory/update/correction/roleplay: train={tr_mem:,} val={va_mem:,}", flush=True)

    # 3. Continuous 1k/2k/4k Pretrain LM Replay rows (prevents catastrophic forgetting!)
    n_lm_train = 6000
    n_lm_val = 200
    lm_val_dir = args.pretrain_val_dir if args.pretrain_val_dir is not None else args.pretrain_train_dir
    lm_tr_ids, lm_tr_codes = pack_lm_replay_rows(args.pretrain_train_dir, n_lm_train, args.seq_len, args.seed + 11)
    lm_va_ids, lm_va_codes = pack_lm_replay_rows(lm_val_dir, n_lm_val, args.seq_len, args.seed + 22)
    for i in range(n_lm_train):
        train_ids_list.append(lm_tr_ids[i])
        train_codes_list.append(lm_tr_codes[i])
        train_meta.append({"source": "pretrain_lm_replay", "objective": "lm"})
    for i in range(n_lm_val):
        val_ids_list.append(lm_va_ids[i])
        val_codes_list.append(lm_va_codes[i])
        val_meta.append({"source": "pretrain_lm_replay", "objective": "lm"})

    # Save arrays + metadata
    tr_ids = np.stack(train_ids_list, axis=0)
    tr_codes = np.stack(train_codes_list, axis=0)
    va_ids = np.stack(val_ids_list, axis=0)
    va_codes = np.stack(val_codes_list, axis=0)

    np.save(args.out_dir / "train.ids.npy", tr_ids)
    np.save(args.out_dir / "train.wcode.npy", tr_codes)
    np.save(args.out_dir / "val.ids.npy", va_ids)
    np.save(args.out_dir / "val.wcode.npy", va_codes)
    (args.out_dir / "train.meta.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in train_meta) + "\n", encoding="utf-8"
    )
    (args.out_dir / "val.meta.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in val_meta) + "\n", encoding="utf-8"
    )

    from collections import Counter
    manifest = {
        "seq_len": args.seq_len,
        "train_rows": int(len(tr_ids)),
        "val_rows": int(len(va_ids)),
        "train_by_objective": dict(Counter(m["objective"] for m in train_meta)),
        "train_by_source": dict(Counter(m["source"] for m in train_meta)),
        "val_by_objective": dict(Counter(m["objective"] for m in val_meta)),
        "supervised_tokens": {
            "dialogue": int((tr_codes == 1).sum()),
            "memory": int((tr_codes == 4).sum()),
            "lm": int((tr_codes == 3).sum()),
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.rmtree(args.shm_dir, ignore_errors=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
