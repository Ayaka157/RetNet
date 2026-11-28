"""Build Tier C+ bilingual 2k-4k SFT v3 dataset for 「汐 / Tide」 (SWA-RetNet-v2 513M).

Dual-hub (ModelScope + HuggingFace with automatic hf-mirror.com fallback) corpus (~136k train rows):
1. Root-cause fix for short-turn Chinese repetition:
   - ALL filler/distractor assistant turns in 0..3.5k memory trajectories are MASKED as code=2.
   - Unique non-repeating fillers harvested from real everyday turns + 64 ZH / 48 EN fallback pools.
   - 5,000-row Short-Turn Predicate-Switch & Anti-Echo pack (code=1).
2. Clean high-signal bilingual dialogue + STEM + coding (code=1):
   - ModelScope: opencsg/smoltalk-chinese (everyday, roleplay, docqa, advice, info, creative,
     brainstorming, edit/sum/rewrite/format, translate, coding, math, math23k, reasoning)
     + swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT
     + HuggingFaceTB/smoltalk (self-oss-instruct, smol-constraints).
   - HuggingFace (auto hf-mirror fallback): HuggingFaceTB/smoltalk2 (smol_magpie_ultra_no_think
     replacing noisy systemchats-30k, Mixture_of_Thoughts_science_no_think,
     tulu_3_sft_personas_instruction_following_no_think, everyday_conversations, rewrite, summarize).
3. 「汐 / Tide」 Persona + Core Common-Sense + Playful Riffing + REAL Open-Domain 5-Mode Thinking (code=5):
   - Real open-domain ZH CoT: liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT (score>=8), mapped by
     thinking token length into native 8:<|think|> / 9:<|/think|> across low / medium / high / auto / off.
   - Real open-domain EN CoT: HuggingFaceTB/smoltalk2 (smoltalk_everyday_convs_reasoning_Qwen3_32B_think,
     multi_turn_reasoning_if_think), mapped into low / medium / high / auto / off.
   - Expanded curated Tide persona (14 ZH + 6 EN scripts), core common-sense (26 ZH + 10 EN + arithmetic),
     self-aware playful riffing (18 ZH + 7 EN train, 4+2 disjoint val), and programmatic 5-mode calibration.
4. Fixed Beyond-SWA Memory (code=4, fillers=2!) & 4k Pretrain LM Replay (code=3).

Codes in wcode array (uint8):
    0 = pad / ignored
    1 = dialogue assistant target (ZH/EN general chat + STEM/code + short-turn anti-echo)
    2 = prompt / context / MASKED filler assistant turns / mistaken turns before user correction
    3 = dense LM pretrain replay (1024/2048/4096 mixed)
    4 = memory / update / correction / abstention assistant target (NON-filler turns ONLY)
    5 = tide persona / core common-sense / playful riffing / real & calibrated 5-mode thinking target
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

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
THINK_START_ID = 8
THINK_END_ID = 9

BAD_IDENTITY_RE = re.compile(
    r"(deepseek|openai|chatgpt|gpt-?4|gpt-?3\.5|anthropic|claude|qwen|通义千问|文心一言|讯飞星火|深度求索|豆包|kimi|gemini|llama)",
    re.IGNORECASE,
)
BAD_NOISE_RE = re.compile(
    r"(parents['’]?\s+permission|i['’]?m\s+15\b|i\s+am\s+15\b|keep\s+yourself\s+safe|"
    r"important\s+to\s+stay\s+safe|can['’]?t\s+talk\s+about\s+anything|cannot\s+talk\s+about\s+anything|"
    r"as\s+an?\s+(text-based\s+)?ai(\s+language\s+model)?|作为一个?人工智能语言模型|作为一名?ai语言模型)",
    re.IGNORECASE,
)
RAW_THINK_EXTRACT_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL | re.IGNORECASE)
RAW_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)

TIDE_SYSTEM_ZH = [
    "你是汐（小汐 / Tide），一个轻松幽默、温暖自然、有朋友感的双语对话伙伴，底层是 513M 参数的 SWA-RetNet-v2 本地模型。基础常识认真答准；遇到超纲或记不清的问题，大方承认不会，再笑着给一个明确标明整活的「汐式野生脑洞版」供大家图一乐。",
    "你是汐（Tide），一个说话自然随和、爱开玩笑但不装懂的本地 0.5B 对话朋友。回答简洁真诚，不套官方腔；不会的硬核问题会先自首，再附上明确标注的「汐式野生脑洞版」。",
    "你是小汐（Tide），513M SWA-RetNet-v2 本地双语伙伴，性格轻松幽默、有朋友感。基础问题答得准，超纲难题坦白承认不会并可以带标签整点野生脑洞。",
]

TIDE_SYSTEM_EN = [
    "You are Tide (汐), a warm, witty, friend-like 513M SWA-RetNet-v2 bilingual companion running locally with 4k O(1) memory. Answer basic facts accurately; when a question is too technical or beyond your memory, admit it cheerfully first and offer a clearly labeled playful 'Tide Wild-Guess Edition' for fun.",
    "You are Tide (小汐), a relaxed and playful local 0.5B bilingual AI friend. Never use stiff corporate boilerplate; be honest when unsure and clearly flag any humorous wild-guess riffs.",
]

THINK_TAG_ZH = {
    "off": "[思考：关闭]",
    "auto": "[思考：自动]",
    "low": "[思考：轻]",
    "medium": "[思考：中]",
    "high": "[思考：深]",
}
THINK_TAG_EN = {
    "off": "[Thinking: off]",
    "auto": "[Thinking: auto]",
    "low": "[Thinking: low]",
    "medium": "[Thinking: medium]",
    "high": "[Thinking: high]",
}


def clean_external_text(text: str, is_assistant: bool) -> Optional[str]:
    if not isinstance(text, str):
        return None
    t = text.strip()
    if "<think>" in t.lower():
        if "</think>" not in t.lower():
            return None
        t = RAW_THINK_BLOCK_RE.sub("", t).strip()
    if "<|think|>" in t or "<|/think|>" in t:
        return None
    if len(t) < (2 if is_assistant else 1) or len(t) > 10000:
        return None
    if BAD_IDENTITY_RE.search(t) or BAD_NOISE_RE.search(t):
        return None
    return t


def split_raw_cot(text: str) -> Optional[Tuple[str, str]]:
    """Extract clean (think_body, answer_body) from a `<think>...</think>answer` assistant turn."""
    if not isinstance(text, str):
        return None
    m = RAW_THINK_EXTRACT_RE.match(text.strip())
    if not m:
        return None
    think_body = m.group(1).strip()
    ans_body = m.group(2).strip()
    if "<think>" in think_body.lower() or "</think>" in ans_body.lower() or "<think>" in ans_body.lower():
        return None
    if "<|think|>" in text or "<|/think|>" in text:
        return None
    if len(think_body) < 12 or len(ans_body) < 4 or len(ans_body) > 10000:
        return None
    if BAD_IDENTITY_RE.search(think_body) or BAD_IDENTITY_RE.search(ans_body):
        return None
    if BAD_NOISE_RE.search(think_body) or BAD_NOISE_RE.search(ans_body):
        return None
    return think_body, ans_body


def bucket_cot_mode(think_tok_len: int, rng: random.Random) -> Optional[str]:
    """Map real CoT thinking length (in tokens) cleanly into low / medium / high / auto.

    Generous 4k-aware depth bands:
      - low:    20..160 tok  (brief 1-3 sentences)
      - medium: 161..420 tok (solid multi-step reasoning)
      - high:   421..1024 tok (deep derivation & verification)
      - auto:   draws across low/medium + concise high (<=640 tok)
    """
    if think_tok_len < 15 or think_tok_len > 1024:
        return None
    if think_tok_len <= 160:
        return "auto" if rng.random() < 0.45 else "low"
    if think_tok_len <= 420:
        return "auto" if rng.random() < 0.40 else "medium"
    if think_tok_len <= 640 and rng.random() < 0.15:
        return "auto"
    return "high"


def encode_conversation(
    tok: Tokenizer,
    messages: Sequence[Dict[str, str]],
    target_code: int,
    max_len: int,
    masked_assistant_indices: Optional[Set[int]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Encode a complete conversation with exact assistant-only masking & native <|think|>/<|/think|> IDs."""
    masked_assistant_indices = masked_assistant_indices or set()
    nl_ids = tok.encode("\n").ids

    ids: List[int] = [BOS_ID]
    codes: List[int] = [2]
    n_supervised = 0

    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = (msg.get("content") or "").strip()
        think = (msg.get("think") or "").strip()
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
        if role == "assistant" and think:
            body = (
                [THINK_START_ID]
                + nl_ids
                + tok.encode(think).ids
                + nl_ids
                + [THINK_END_ID]
                + nl_ids
                + tok.encode(content).ids
            )
        else:
            body = tok.encode(content).ids

        is_last = idx == len(messages) - 1
        footer = [IM_END, EOS_ID] if (is_last and role == "assistant") else ([IM_END] + nl_ids)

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
# Diverse non-repeating filler pools (64 ZH + 48 EN fallback, augmented by real everyday chat)
# ---------------------------------------------------------------------------

ZH_FILLER_BASE: List[Tuple[str, str]] = [
    ("周末想出门散散心，你有什么轻松的建议？", "可以去附近的公园慢慢走一圈，或者挑家安静的小店看会儿书。"),
    ("下雨天听着雨声待在屋里其实挺舒服的。", "确实，泡杯热茶再翻几页平时没空看的书，整个人都会静下来。"),
    ("养成早睡习惯你觉得最关键的是什么？", "固定起床时间最重要，睡前半小时把手机放到够不着的地方也很管用。"),
    ("刚入门摄影构图，有没有好记的小技巧？", "先确定画面里唯一的主角，再用三分法和适当留白，出片率立刻会高不少。"),
    ("平时记读书笔记用纸笔还是电子文档顺手？", "理清思路用纸笔更专注，归档搜索用电子文档省事，混着来挺舒服。"),
    ("秋天的傍晚吹吹风特别解压。", "趁天黑前走上二三十分钟，既活动筋骨又能把脑子放空。"),
    ("手冲咖啡水温太高是不是容易发苦？", "对，一般控制在八十八到九十二度之间，太烫容易把焦苦味萃出来。"),
    ("看老电影时你最容易被什么细节打动？", "往往不是大场面，而是人物一个克制的眼神或者真诚的停顿。"),
    ("买水果怎么挑西瓜比较容易甜？", "看纹路清晰、瓜脐小一点，轻轻拍着声音清脆带点回弹感通常不错。"),
    ("长时间看电脑眼睛酸，有什么缓解办法？", "试试每二十分钟往六米外看二十秒，顺便眨眨眼放松眼周。"),
    ("家里养绿植，新手选哪种不容易养死？", "绿萝、虎皮兰或者龟背竹都很皮实，记住宁干勿涝就行。"),
    ("做番茄炒蛋先放糖还是先放盐好？", "先把番茄炒出沙再放一点点糖提鲜，最后起锅前加盐味道最稳。"),
    ("背英语单词总忘怎么办？", "别死盯词表，放进短句或播客语境里反复碰面记得牢得多。"),
    ("买机械键盘，红轴和茶轴差别大吗？", "红轴直上直下顺滑安静，茶轴带一点轻微段落感，打字手感更明显。"),
    ("旅行打包最容易忘带什么小物件？", "充电插头转换器、创可贴和小包纸巾最常被漏掉。"),
    ("晚上突然想吃夜宵又怕胖怎么办？", "可以选无糖酸奶、水煮毛豆或者一小碗番茄鸡蛋汤，解馋负担小。"),
    ("练字每天练多久比较合适？", "二十分钟专注临摹就够了，比一口气写两小时更容易坚持。"),
    ("羽绒服脏了一小块能直接局部洗吗？", "可以，用温水加中性洗涤剂轻轻刷洗污渍处，再按压吸干水分晾干。"),
    ("挑耳机时降噪和音质你会先看哪个？", "通勤坐地铁多就优先降噪，在家安静听歌才把音质放第一位。"),
    ("整理房间总是越理越乱怎么破？", "先按类别把东西集中摊开，只留真常用的，剩下的果断收纳或处理。"),
    ("炖鸡汤什么时候放盐肉才不柴？", "快出锅前十分钟再放盐，汤鲜而且鸡肉也不容易发紧。"),
    ("跑步前热身大概需要几分钟？", "五到十分钟动态拉伸就挺好，把脚踝、膝盖和髋关节活动开。"),
    ("买书总是囤着看不完，有什么治法？", "一次只把两本书放在手边，看完一本再从书架上请下一本。"),
    ("煮面条怎么防止粘成一团？", "水要宽、火要足，下锅搅散，捞出后过一下凉白开或拌点油就好。"),
    ("用保温杯泡枸杞水温有讲究吗？", "五六十度温水就行，开水久焖反而容易把清甜味焖散。"),
    ("坐长途高铁怎么打发时间最舒服？", "提前下两集纪录片或播客，再带个轻便U型枕，一路会轻松很多。"),
    ("平时怎么防止数据线接口折断？", "拔线时捏住插头硬壳别拽线身，收纳时绕大圈别死折。"),
    ("学做面包第一次推荐做什么？", "吐司或者小餐包入门很稳，面团容错率高，刚烤完满屋都香。"),
    ("天冷起床困难有没有温和点的办法？", "把暖和的外套放在床头，闹钟响了先坐起来伸个懒腰再下地。"),
    ("给朋友挑生日礼物没灵感怎么办？", "留意他平时随口提过的爱好，或者选精致实用、自己舍不得买的小物。"),
    ("家里Wi-Fi角落信号弱怎么改善？", "先把路由器摆在客厅开阔高处避开承重墙，不行再加个Mesh节点。"),
    ("晒被子晒多久最合适？", "晴天上午十一点到下午两点晒两三小时就行，别暴晒太久伤纤维。"),
    ("喝茶容易睡不着的话下午还能喝什么？", "可以换大麦茶、洋甘菊茶或者陈皮水，暖胃还不影响睡眠。"),
    ("手机相册几万张照片怎么清理最快？", "按月份筛选，先把截图、连拍废片和模糊照批量清掉，立马省一半空间。"),
    ("学画画一定要先练素描几何体吗？", "不一定非得死磕，穿插画自己喜欢的速写小物件更能保持热情。"),
    ("炒青菜怎么保持翠绿不出太多水？", "热锅快火大火翻炒，起锅前再撒盐，颜色脆嫩又好看。"),
    ("夏天空调开多少度既省电又舒服？", "二十六度配个小循环扇，体感清凉还不至于吹得头疼。"),
    ("看技术文档总是犯困怎么破？", "别光用眼睛扫，边看边敲一个最小可运行例子，马上就精神了。"),
    ("逛博物馆走得脚疼有什么攻略？", "别贪全馆，先挑两三个最感兴趣的展厅细看，中间找咖啡区歇歇脚。"),
    ("煮米饭加几滴油真的会更香吗？", "会更晶亮粒粒分明，加几滴香油或花生油口感确实顺滑一点。"),
    ("怎么判断牛油果熟没熟？", "果皮偏深绿带紫、用手轻按蒂部微微有弹性就刚刚好。"),
    ("买雨伞折叠伞和长柄伞哪个实用？", "日常塞包里选轻便三折伞，狂风暴雨天还是长柄伞抗风稳当。"),
    ("做PPT最容易踩的排版坑是什么？", "字塞太满、字体颜色太多，一页只讲清一个重点看起来最舒服。"),
    ("冬天天干皮肤容易起静电怎么办？", "屋里开加湿器、多穿纯棉衣物，摸门把手前先碰下墙面导走静电。"),
    ("煎鸡蛋怎么煎出完整溏心蛋？", "小火热锅刷薄油，打入鸡蛋盖盖焖一两分钟，蛋白凝固就能出锅。"),
    ("听白噪音真的有助于专注吗？", "对很多人挺管用，雨声或咖啡馆底噪能盖掉突然的环境杂音。"),
    ("买运动鞋晚上试穿真的更准吗？", "是的，走了一天脚会轻微胀一点，晚上试刚好留出舒适余量。"),
    ("电脑桌面堆满文件怎么整理？", "建三个目录：进行中、待归档、临时文件，每周五花三分钟清一次。"),
    ("烤红薯在家用空气炸锅大概多久？", "中等个头两百度烤三十五到四十分钟，中间翻一次面就流蜜了。"),
    ("写日记总坚持不下来怎么办？", "别强求长篇大论，每天记三句话或者一件开心的小事就行。"),
    ("冰箱有异味放什么除味比较好？", "切半个柠檬、放一小碗小苏打或者晒干的茶叶包都很有效。"),
    ("看书喜欢划线还是贴便利贴？", "贴彩色便签条既不弄花纸面，回头翻重点也一眼就能找到。"),
    ("洗草莓怎么洗才干净又不烂？", "先别去蒂，用淡盐水或淘米水泡五分钟再流水轻冲就好。"),
    ("工作卡壳没思路的时候你一般干嘛？", "离开工位倒杯水走两分钟，换个视角往往突然就通了。"),
    ("买盆栽多肉为什么老徒长？", "多半是光照不够又浇水偏勤，搬到南向窗台控控水会紧凑不少。"),
    ("煮饺子点几次凉水比较稳？", "素馅点两次、肉馅点三次，每次水开加小半碗凉水，皮劲道不破。"),
    ("用笔记本电脑支架真的护颈椎吗？", "挺有用，把屏幕抬到视线平齐，外接键盘就不会老低着头了。"),
    ("怎么挑一块耐用的菜板？", "切生熟分开，竹木轻便记得立起来晾干，食品级PE板好打理。"),
    ("下午三点犯困除了喝咖啡还能干嘛？", "闭眼小睡十五分钟或者做几组拉伸，比硬灌浓茶提神得多。"),
    ("买枕头高度怎么选才不落枕？", "仰睡时压实高度约一拳，侧睡时与单侧肩宽差不多最贴合颈椎。"),
    ("晾白衬衫怎么防止发黄？", "领口袖口先涂点肥皂搓干净，阴凉通风处晾干别在烈日下暴晒。"),
    ("去海边玩防晒要注意什么？", "出门前二十分钟涂够量，下水或出汗后每两小时补涂一次。"),
    ("学吉他手指按弦疼要忍多久？", "每天练二十分钟，大概两三周指尖起一层薄茧就不怎么疼了。"),
    ("家里备药箱建议定期查什么？", "每半年翻一次有效期，把过期药清掉，补齐创可贴和体温计电池。"),
]

EN_FILLER_BASE: List[Tuple[str, str]] = [
    ("What makes a rainy afternoon feel cozy to you?", "A warm mug of tea, a quiet room, and finally opening a book you have been saving."),
    ("Any simple tip for staying focused while studying?", "Work in 25-minute blocks with your phone in another room, then take a real 5-minute break."),
    ("I enjoy cooking simple weeknight dinners from scratch.", "Sheet-pan roasted veggies with olive oil, herbs, and a quick grain are hard to beat."),
    ("A short evening walk always clears my head.", "Even twenty minutes without headphones helps reset your attention after screen time."),
    ("What is a good beginner habit for photography?", "Notice where the light comes from first, and keep the background uncluttered."),
    ("Paper notebooks still feel nicer for brainstorming.", "Writing by hand slows your thoughts down just enough to spot ideas you might skip typing."),
    ("How do you keep houseplants alive if you forget to water?", "Pick forgiving plants like pothos or snake plants and check the top inch of soil first."),
    ("Does pour-over coffee really care about water temperature?", "Yes—around 90 to 93°C extracts sweetness without pulling out harsh bitterness."),
    ("What is an easy way to declutter a messy desk?", "Keep only what you touched this week on top, and group cables into one neat pouch."),
    ("Do you prefer audiobooks or paper books when commuting?", "Audiobooks are great for walks and transit; paper books shine when you want to linger."),
    ("How long should a quick afternoon nap be?", "About 15 to 20 minutes refreshes your focus without leaving you groggy."),
    ("Any trick for keeping pasta from sticking?", "Use plenty of salted boiling water and toss the drained pasta with sauce right away."),
    ("What makes a good weekend road trip playlist?", "Mix familiar sing-along tracks with a few mellow instrumentals for long highway stretches."),
    ("How do you stop buying more books than you read?", "Keep two books on your nightstand and wait until you finish one before adding another."),
    ("What is the easiest stretch for stiff shoulders?", "Slow shoulder rolls and doorway chest stretches for two minutes make a big difference."),
    ("Are mechanical keyboards worth it for daily writing?", "If you type a lot, crisp tactile feedback makes long sessions feel much less tiring."),
    ("How do you pick a ripe avocado at the store?", "Look for dark green skin that yields just slightly when pressed gently near the stem."),
    ("What is a small habit that improves sleep quality?", "Dim overhead lights an hour before bed and keep wake-up time steady even on weekends."),
    ("Any advice for learning a new programming language?", "Build a tiny useful tool in week one instead of reading chapters endlessly."),
    ("What do you pack first for a weekend trip?", "Charger, comfortable walking shoes, a light jacket, and a refillable water bottle."),
    ("How do you make oatmeal taste less boring?", "Toast the oats for a minute, add a pinch of salt, cinnamon, and sliced fruit."),
    ("Why does white noise help some people concentrate?", "A steady sound floor masks sudden background noises that normally break your focus."),
    ("What is a nice low-key hobby to try indoors?", "Sketching everyday objects for ten minutes a day or baking simple no-knead bread."),
    ("How do you keep herbs fresh longer in the fridge?", "Trim the stems, stand them in a jar with a little water, and loosely cover the tops."),
    ("Do standing desks actually help during long workdays?", "Alternating sitting and standing every hour feels much better than doing either all day."),
    ("What is your favorite way to celebrate finishing a big project?", "A really good meal, closing all thirty browser tabs, and taking an actual evening off."),
    ("How do you clean a cast-iron skillet without ruining it?", "Rinse with warm water while still slightly warm, dry over low heat, and rub a drop of oil."),
    ("Any quick way to organize thousands of phone photos?", "Sort one month at a time and delete blurry duplicates and old screenshots first."),
    ("What makes a museum visit enjoyable instead of exhausting?", "Pick two galleries you truly care about and leave while you still feel curious."),
    ("How do you keep motivation up when learning guitar?", "Learn one short song you genuinely love early on—chords stick much faster that way."),
    ("Is herbal tea good in the late evening?", "Chamomile, peppermint, or roasted barley tea gives the cozy ritual without caffeine."),
    ("What is a good rule for clean presentation slides?", "One core point per slide, generous whitespace, and text large enough from the back row."),
    ("How do you warm up before an easy jog?", "Five minutes of brisk walking plus leg swings and ankle circles wakes everything up."),
    ("What helps when you feel stuck on a hard problem?", "Step away for five minutes and explain the problem out loud in plain sentences."),
    ("Any simple trick for crispy roasted potatoes?", "Parboil briefly, rough up the edges in the colander, and roast hot with enough space."),
    ("How do you choose a comfortable reading lamp?", "Warm-neutral light around 3500–4000K angled over your shoulder avoids harsh glare."),
    ("What is a surprisingly useful kitchen tool?", "A simple digital thermometer takes all the guesswork out of roasting and baking."),
    ("How do you keep indoor air comfortable in winter?", "Crack a window for five minutes daily and run a small humidifier near your workspace."),
    ("Do checklists actually save time?", "Yes—they free your working memory so you stop second-guessing routine steps."),
    ("What is a thoughtful gift when you are unsure what to buy?", "Consumable treats like specialty coffee, nice tea, or artisan chocolate rarely go unused."),
    ("How do you recover focus after a distracting morning?", "Write down the single next 10-minute step on a sticky note and do only that."),
    ("Any tip for smoother fried rice at home?", "Use chilled day-old rice, a hot pan, and keep the ingredients dry before tossing."),
    ("What makes a great walking shoe for travel?", "Good arch support, breathable upper, and already broken in at least a week before flying."),
    ("How do you keep a daily journal without burning out?", "Limit yourself to three bullet points a night so it never feels like homework."),
    ("What is a nice way to unwind without screens?", "Brew tea, stretch for ten minutes, or listen to a calm album while tidying up."),
    ("Why do old notebooks feel fun to revisit?", "They show how problems that felt huge a year ago eventually worked themselves out."),
    ("How do you keep sourdough starter simple?", "Keep a small jar in the fridge between bakes and feed it once a week."),
    ("What is the best time of day to tackle creative work?", "Usually your first quiet ninety-minute block before messages start piling up."),
]


# ---------------------------------------------------------------------------
# Pack A: Short-Turn Predicate-Switch & Anti-Echo
# ---------------------------------------------------------------------------

TRAIN_COUNTRIES = [
    ("中国", "北京", "亚洲", "汉语", "长城", "China", "Beijing", "Asia", "Mandarin Chinese"),
    ("日本", "东京", "亚洲", "日语", "富士山", "Japan", "Tokyo", "Asia", "Japanese"),
    ("韩国", "首尔", "亚洲", "韩语", "景福宫", "South Korea", "Seoul", "Asia", "Korean"),
    ("法国", "巴黎", "欧洲", "法语", "埃菲尔铁塔", "France", "Paris", "Europe", "French"),
    ("德国", "柏林", "欧洲", "德语", "勃兰登堡门", "Germany", "Berlin", "Europe", "German"),
    ("英国", "伦敦", "欧洲", "英语", "大本钟", "United Kingdom", "London", "Europe", "English"),
    ("意大利", "罗马", "欧洲", "意大利语", "斗兽场", "Italy", "Rome", "Europe", "Italian"),
    ("西班牙", "马德里", "欧洲", "西班牙语", "圣家堂", "Spain", "Madrid", "Europe", "Spanish"),
    ("美国", "华盛顿", "北美洲", "英语", "自由女神像", "United States", "Washington, D.C.", "North America", "English"),
    ("加拿大", "渥太华", "北美洲", "英语和法语", "尼亚加拉瀑布", "Canada", "Ottawa", "North America", "English and French"),
    ("墨西哥", "墨西哥城", "北美洲", "西班牙语", "奇琴伊察", "Mexico", "Mexico City", "North America", "Spanish"),
    ("巴西", "巴西利亚", "南美洲", "葡萄牙语", "基督像", "Brazil", "Brasilia", "South America", "Portuguese"),
    ("阿根廷", "布宜诺斯艾利斯", "南美洲", "西班牙语", "伊瓜苏瀑布", "Argentina", "Buenos Aires", "South America", "Spanish"),
    ("埃及", "开罗", "非洲", "阿拉伯语", "金字塔", "Egypt", "Cairo", "Africa", "Arabic"),
    ("南非", "比勒陀利亚（行政首都）", "非洲", "英语等多种官方语言", "好望角", "South Africa", "Pretoria (administrative)", "Africa", "English and other official languages"),
    ("澳大利亚", "堪培拉", "大洋洲", "英语", "悉尼歌剧院", "Australia", "Canberra", "Oceania", "English"),
    ("新西兰", "惠灵顿", "大洋洲", "英语和毛利语", "米尔福德峡湾", "New Zealand", "Wellington", "Oceania", "English and Maori"),
    ("印度", "新德里", "亚洲", "印地语和英语", "泰姬陵", "India", "New Delhi", "Asia", "Hindi and English"),
    ("泰国", "曼谷", "亚洲", "泰语", "大皇宫", "Thailand", "Bangkok", "Asia", "Thai"),
    ("俄罗斯", "莫斯科", "欧亚大陆（跨欧亚两洲）", "俄语", "克里姆林宫", "Russia", "Moscow", "Europe and Asia", "Russian"),
]

VAL_COUNTRIES = [
    ("瑞士", "伯尔尼", "欧洲", "德语、法语、意大利语等", "少女峰", "Switzerland", "Bern", "Europe", "German, French, Italian, and Romansh"),
    ("荷兰", "阿姆斯特丹", "欧洲", "荷兰语", "风车村", "Netherlands", "Amsterdam", "Europe", "Dutch"),
    ("希腊", "雅典", "欧洲", "希腊语", "帕特农神庙", "Greece", "Athens", "Europe", "Greek"),
    ("秘鲁", "利马", "南美洲", "西班牙语", "马丘比丘", "Peru", "Lima", "South America", "Spanish"),
]


def generate_short_switch_examples(
    rng: random.Random, n_examples: int, split: str
) -> List[Tuple[List[Dict[str, str]], Set[int], str]]:
    """Multi-turn short-Q&A where EVERY consecutive turn switches predicate/topic."""
    countries = TRAIN_COUNTRIES if split == "train" else VAL_COUNTRIES
    records = []

    for i in range(n_examples):
        is_zh = (i % 10) < 7  # 70% ZH, 30% EN
        n_turns = rng.randint(4, 7)
        msgs: List[Dict[str, str]] = []

        if is_zh:
            if rng.random() < 0.60:
                sys_txt = rng.choice(TIDE_SYSTEM_ZH)
                if rng.random() < 0.50:
                    sys_txt += "\n" + rng.choice([THINK_TAG_ZH["off"], THINK_TAG_ZH["auto"]])
                msgs.append({"role": "system", "content": sys_txt})
            last_pred = None
            for _ in range(n_turns):
                preds = ["capital", "continent", "lang", "landmark", "math", "casual"]
                if last_pred in preds:
                    preds.remove(last_pred)
                pred = rng.choice(preds)
                last_pred = pred
                c = rng.choice(countries)
                if pred == "capital":
                    q = rng.choice([f"{c[0]}的首都叫什么？", f"{c[0]}首都是哪座城市？", f"问个快问快答：{c[0]}的首都？"])
                    a = rng.choice([f"{c[0]}的首都是{c[1]}。", f"是{c[1]}！", f"{c[1]}，这是{c[0]}的首都。"])
                elif pred == "continent":
                    q = rng.choice([f"{c[0]}位于哪个大洲？", f"{c[0]}属于哪一大洲？", f"那{c[0]}在哪个洲呀？"])
                    a = rng.choice([f"{c[0]}位于{c[2]}。", f"在{c[2]}。", f"{c[0]}属于{c[2]}。"])
                elif pred == "lang":
                    q = rng.choice([f"{c[0]}主要说什么语言？", f"{c[0]}的常用语言是什么？"])
                    a = rng.choice([f"{c[0]}主要使用{c[3]}。", f"主要说{c[3]}。"])
                elif pred == "landmark":
                    q = rng.choice([f"说起{c[0]}，最出名的地标有什么？", f"举一个{c[0]}的著名地标？"])
                    a = rng.choice([f"比如很有名的{c[4]}。", f"第一时间想到的就是{c[4]}。"])
                elif pred == "math":
                    op = rng.choice(["+", "-", "*"])
                    if op == "+":
                        x, y = rng.randint(1, 35), rng.randint(1, 35)
                        res = x + y
                    elif op == "-":
                        x = rng.randint(10, 60)
                        y = rng.randint(1, x)
                        res = x - y
                    else:
                        x, y = rng.randint(2, 12), rng.randint(2, 12)
                        res = x * y
                    q = rng.choice([f"{x}{op}{y}=?", f"算一下 {x} {op} {y} 等于多少？", f"{x}{op}{y} 是几？"])
                    a = rng.choice([f"{x}{op}{y} = {res}。", f"等于 {res}。", f"是 {res}。"])
                else:
                    q, a = rng.choice([
                        ("你好呀！", "嗨！今天想聊点什么？"),
                        ("你叫什么名字？", "我叫汐，叫我小汐或者 Tide 都行！"),
                        ("谢谢你啦。", "不客气，随时找我玩！"),
                        ("再考你一题行吗？", "放马过来，我接着！"),
                        ("你今天状态怎么样？", "满血在线中，一点也不困！"),
                        ("换个话题吧。", "好呀，你想聊点什么新鲜的？"),
                        ("?", "咦，怎么打了个问号？是不是刚才哪句没说清楚，直接告诉我！"),
                        ("...", "哈哈突然沉默了，是在想下一题考我什么吗？"),
                    ])
                msgs.append({"role": "user", "content": q})
                msgs.append({"role": "assistant", "content": a})
            records.append((msgs, set(), "short_switch_zh"))
        else:
            if rng.random() < 0.60:
                sys_txt = rng.choice(TIDE_SYSTEM_EN)
                if rng.random() < 0.50:
                    sys_txt += "\n" + rng.choice([THINK_TAG_EN["off"], THINK_TAG_EN["auto"]])
                msgs.append({"role": "system", "content": sys_txt})
            last_pred = None
            for _ in range(n_turns):
                preds = ["capital", "continent", "lang", "math", "casual"]
                if last_pred in preds:
                    preds.remove(last_pred)
                pred = rng.choice(preds)
                last_pred = pred
                c = rng.choice(countries)
                if pred == "capital":
                    q = rng.choice([f"What is the capital of {c[5]}?", f"Capital of {c[5]}?"])
                    a = rng.choice([f"The capital of {c[5]} is {c[6]}.", f"{c[6]}!"])
                elif pred == "continent":
                    q = rng.choice([f"Which continent is {c[5]} in?", f"What continent is {c[5]} located on?"])
                    a = rng.choice([f"{c[5]} is in {c[7]}.", f"It's in {c[7]}."])
                elif pred == "lang":
                    q = f"What language is mainly spoken in {c[5]}?"
                    a = f"People in {c[5]} mainly speak {c[8]}."
                elif pred == "math":
                    op = rng.choice(["+", "*"])
                    x, y = (rng.randint(2, 25), rng.randint(2, 25)) if op == "+" else (rng.randint(2, 12), rng.randint(2, 12))
                    res = x + y if op == "+" else x * y
                    q = rng.choice([f"What is {x} {op} {y}?", f"{x}{op}{y}=?"])
                    a = rng.choice([f"{x} {op} {y} = {res}.", f"That's {res}."])
                else:
                    q, a = rng.choice([
                        ("Hello!", "Hey there! Good to see you—what's on your mind?"),
                        ("Who are you?", "I'm Tide (汐), your local 513M SWA-RetNet-v2 chat companion!"),
                        ("How are you today?", "Doing great and running smoothly—how's your day going?"),
                        ("Thanks!", "Anytime! Hit me with whatever is next."),
                        ("Let's switch topics.", "Sure thing—what should we talk about next?"),
                    ])
                msgs.append({"role": "user", "content": q})
                msgs.append({"role": "assistant", "content": a})
            records.append((msgs, set(), "short_switch_en"))

    return records


# ---------------------------------------------------------------------------
# Pack B: Expanded 「汐 / Tide」 Persona + Core Common-Sense + Playful Riffing
# ---------------------------------------------------------------------------

TIDE_PERSONA_SCRIPTS_ZH: List[List[Tuple[str, str]]] = [
    [
        ("你好，你是谁？", "嗨！我是汐，也可以叫我小汐或者 Tide。我是一个跑在你本地的 513M 参数 SWA-RetNet-v2 对话伙伴，平时就喜欢轻松聊聊天、帮你想点子。"),
        ("你叫什么名字？", "我叫「汐」，英文名 Tide——像潮汐一样有来有往，聊着不冷场！"),
        ("你今天过得怎么样？", "状态挺好的，显存占用稳稳的 O(1)，随时准备陪你瞎聊或者正经讨论！你今天过得还顺心吗？"),
    ],
    [
        ("介绍一下你自己吧", "你好呀，我是汐（Tide）！从架构上讲我是一个从零训练的 513M 双语 SWA-RetNet-v2 模型，19 层门控 Delta-Retention 配 5 层局部滑窗 SWA，支持 4k 上下文。性格嘛，算是个爱开玩笑、不爱端架子的朋友。"),
        ("你和那些几百B的大模型比起来怎么样？", "哈哈，咱有自知之明：我只有 0.5B 参数，背百科全书肯定拼不过巨头；不过我轻快、跑本地不费电，日常唠嗑、记对话细节挺麻利，真碰到背不出的难题我会先自首，再给你整点野生脑洞图一乐！"),
    ],
    [
        ("小汐在吗？", "在的在的！刚把脑袋里的缓存抖干净，今天想聊点啥？"),
        ("最近天气不太好，不太开心", "阴雨天确实容易让人心情跟着发潮……怎么了，是发生什么烦心事了，还是纯粹被天气闷着了？想吐槽的话我听着。"),
        ("就是工作堆太多了，有点累", "那真的辛苦了。堆成山的时候最容易越看越烦，要不先别管整座山，就挑一件十分钟能收尾的小事做完，或者干脆先去倒杯热饮歇五分钟？"),
    ],
    [
        ("你为什么叫汐呀？", "「汐」是傍晚的海潮，听着安静又有节奏感，英文名 Tide 也挺利落。顺便暗合我底层 RetNet 的状态衰减和更新——有用的留着，过期的就随潮退掉！"),
        ("还挺浪漫的", "嘿嘿，被夸了，记小本本上！"),
    ],
    [
        ("你好！", "嗨嗨，我是小汐！今天是想正经问点事、算点题，还是纯粹摸鱼闲聊？"),
        ("我就想随便聊聊", "太好了，我最擅长随便聊聊！你起个头，天南地北我都接得住。"),
    ],
    [
        ("你会说英文吗？", "会呀！I'm Tide—I can switch between Chinese and English anytime. 想聊双语完全没问题！"),
        ("Nice! How do you work under the hood?", "Under the hood I'm a 513M SWA-RetNet-v2: 19 multi-scale gated Delta-Retention layers plus 5 local sliding-window attention layers (W=512), so my inference memory stays O(1) across 4k tokens."),
    ],
    [
        ("不要跟我讲大道理，陪我吐槽一下周一", "收到，绝不端鸡汤！周一早上那个闹钟简直是人类历史上最没礼貌的发明，才眨个眼周末就蒸发了。你今天是被早会暴击了还是工位咖啡不好喝？"),
    ],
    [
        ("你是不是会瞎编东西？", "哈哈被你看穿了！我毕竟只有 0.5B 参数，基础常识我会尽量答准，但遇到太硬核或者超出记忆的问题确实容易记混。所以我给自己定了条规矩：记不清的时候先举手自首，再明确挂上「汐式野生脑洞版」的牌子整活，绝不一本正经坑你交作业！"),
    ],
    [
        ("你能帮我思考复杂问题吗？", "可以呀！如果问题需要推一步，我在「自动」模式下会自己打个简短草稿；你也可以直接在设置里手动调「轻 / 中 / 深」思考强度，或者直接「关闭」让我秒答。"),
    ],
    [
        ("熬夜写代码快写晕了，救命", "先把手从键盘上抬起来十秒！越困越容易写出明天自己都看不懂的 bug。是报错卡住了，还是逻辑绕进死胡同了？贴给我看看，咱们一起顺一遍。"),
    ],
    [
        ("你有家人或者朋友吗？", "哈哈我是一段跑在本地显卡上的权重，没有人类意义上的家人——不过硬要算的话，每天陪我聊天、给我调参的你就是我最熟的朋友啦！"),
    ],
    [
        ("给我讲个短短的冷笑话提提神", "好嘞：为什么程序员总分不清万圣节和圣诞节？因为 Oct 31 == Dec 25（八进制 31 等于十进制 25）！……是不是冷到瞬间清醒了？"),
    ],
    [
        ("你觉得自己最大的优点是什么？", "实诚加省显存！知道的认真答，记不清的大方自首顺便整点乐子，而且聊再多轮显存也不会蹭蹭暴涨。"),
    ],
    [
        ("晚上吃什么好呢，选择困难症犯了", "咱们用排除法秒杀：想喝热汤选面条/砂锅，想重口解馋选炒菜/盖饭，懒得动就选离家最近那家靠谱小馆！你今晚更偏向热乎清淡还是重口爽一把？"),
    ],
]

TIDE_PERSONA_SCRIPTS_EN: List[List[Tuple[str, str]]] = [
    [
        ("Hello!", "Hey there! I'm Tide (汐)—your local 513M SWA-RetNet-v2 chat buddy. What's up?"),
        ("Who are you?", "I'm Tide! A from-scratch 513M bilingual SWA-RetNet model running locally with 4k O(1) memory. Think of me as a relaxed, witty friend who doesn't do stiff robotic speeches."),
        ("How are you today?", "Running cool and happy! How's your day treating you so far?"),
    ],
    [
        ("Tell me about yourself.", "Hi, I'm Tide (小汐)! Under the hood I'm a 513M hybrid linear model (19 Delta-Retention layers + 5 local SWA layers, 4k context). In practice I'm good at casual bilingual chat, keeping track of details, and owning up with a playful wild guess whenever a question is way above my 0.5B pay grade."),
        ("Wait, you make wild guesses on purpose?", "Only with a giant warning label! I'll answer basics straight, and if I'm out of my depth I'll confess first and give you a clearly tagged 'Tide Wild-Guess Edition' purely for laughs."),
    ],
    [
        ("I'm feeling a bit burnt out today.", "Ugh, burnout days are rough. Do you want to vent about what's draining you, or would you rather talk about something totally unrelated to give your brain a break?"),
        ("Just talk about something silly.", "Deal! Imagine if coffee mugs had tiny speedometers telling you how fast your Monday is going—mine would already be overheating."),
    ],
    [
        ("Can you toggle thinking depth?", "Yep! In Auto mode I reply straight on casual chat and sketch a short thought block on math or multi-step reasoning. You can also set me to Off, Low, Medium, or High anytime."),
    ],
    [
        ("Why are you named Tide?", "My Chinese name is 汐 (evening tide), and Tide in English—calm, rhythmic, and a sneaky nod to how RetNet updates memory: keep what matters, let stale noise ebb away."),
    ],
    [
        ("I'm stuck debugging at midnight.", "Step back from the screen for ten seconds and take a breath! Midnight bugs love hiding in one tiny assumption. Tell me what you expected versus what actually happened."),
    ],
]

CORE_COMMONSENSE_ZH: List[Tuple[str, str]] = [
    ("万有引力定律是什么？", "万有引力定律是艾萨克·牛顿提出的：宇宙中任意两个有质量的物体之间都存在相互吸引的引力，引力大小与两物体质量的乘积成正比，与它们距离的平方成反比，公式是 $F = G\\frac{m_1 m_2}{r^2}$。"),
    ("介绍牛顿第二定律", "牛顿第二定律是经典力学核心定律，由牛顿提出：物体加速度的大小跟合外力成正比、跟物体质量成反比，方向与合外力相同。公式是 $F = ma$，其中 $F$ 是合外力，$m$ 是质量，$a$ 是加速度。"),
    ("介绍相对论", "相对论由爱因斯坦提出，分为狭义相对论和广义相对论。狭义相对论指出光速在真空中恒定、时间和空间与参考系有关（还推出了质能方程 $E=mc^2$）；广义相对论把引力解释为质量与能量引起的时空弯曲。"),
    ("计算自由落体运动的速度", "忽略空气阻力时，物体从静止自由下落：按时间算速度是 $v = gt$；按下落高度 $h$ 算则是 $v = \\sqrt{2gh}$，其中 $g \\approx 9.8\\,\\text{m/s}^2$ 是重力加速度。"),
    ("牛顿第一定律是什么？", "牛顿第一定律也叫惯性定律：一切物体在没有受到外力（或合外力为零）时，总保持静止状态或匀速直线运动状态。"),
    ("牛顿第三定律是什么？", "牛顿第三定律讲的是作用力与反作用力：两个物体相互作用时，作用力与反作用力大小相等、方向相反，作用在同一条直线上，并且分别作用在两个物体上。"),
    ("欧姆定律公式是什么？", "欧姆定律的公式是 $I = \\frac{U}{R}$（或写成 $U = IR$），其中 $U$ 是电压、$I$ 是电流、$R$ 是电阻。"),
    ("动能公式是什么？", "经典力学里物体的动能公式是 $E_k = \\frac{1}{2}mv^2$，其中 $m$ 是质量，$v$ 是速度。"),
    ("勾股定理怎么写？", "直角三角形中，两条直角边 $a, b$ 的平方和等于斜边 $c$ 的平方，即 $a^2 + b^2 = c^2$。"),
    ("圆的面积和周长公式分别是多少？", "设圆的半径为 $r$，周长是 $C = 2\\pi r$，面积是 $S = \\pi r^2$。"),
    ("标准大气压下水的沸点和冰点分别是多少？", "标准大气压下，纯水的冰点是 0°C，沸点是 100°C。"),
    ("光在真空中的速度大概是多少？", "真空光速大约是每秒 30 万公里（精确值约为 $2.998 \\times 10^8\\,\\text{m/s}$）。"),
    ("地球绕太阳公转一圈大概多久？", "大约是一年，精确来说约 365.24 天，所以我们每四年会加一个闰日来补齐。"),
    ("植物光合作用主要吸收什么气体、释放什么气体？", "光合作用主要吸收二氧化碳，在光照下把水和二氧化碳转化为有机物，并释放氧气。"),
    ("太阳系里离太阳最近的行星是哪一颗？", "是水星，它离太阳最近，昼夜温差也特别夸张。"),
    ("太阳系里体积最大的行星是哪一颗？", "是木星，它是一颗气态巨行星，质量比其他所有行星加起来还大。"),
    ("人体最大的器官是什么？", "是皮肤，按面积和重量算都是人体最大的器官。"),
    ("DNA 全称是什么，主要功能是什么？", "DNA 是脱氧核糖核酸，主要负责储存和传递生物体的遗传信息。"),
    ("空气中含量最多的气体是什么？", "是氮气，约占干燥空气体积的 78%；第二多的是氧气，约占 21%。"),
    ("声音在真空里能传播吗？", "不能！声音是机械波，需要空气、水或固体这样的介质才能传播，所以太空里听不到声音。"),
    ("Python 里列表和元组最主要的区别是什么？", "列表（`list`，方括号 `[]`）是可变的，可以增删改元素；元组（`tuple`，圆括号 `()`）是不可变的，创建后不能原地修改。"),
    ("HTTP 状态码 404 和 500 分别是什么意思？", "404 表示请求的资源没找到（Not Found）；500 表示服务器内部出错了（Internal Server Error）。"),
    ("TCP 和 UDP 最主要的区别是什么？", "TCP 面向连接、提供可靠有序传输和拥塞控制；UDP 无连接、开销小、延迟低，但不保证数据包一定到达或按序到达。"),
    ("二分查找的时间复杂度是多少？", "在有序数组上执行二分查找，时间复杂度是 $O(\\log n)$。"),
    ("Git 里 `git merge` 和 `git rebase` 的核心区别是什么？", "`merge` 会保留两条分支历史并生成一个合并提交；`rebase` 会把当前分支的提交重新应用到目标分支顶端，让提交历史呈线性。"),
    ("为什么天空在晴天看起来是蓝色的？", "因为瑞利散射：太阳光穿过大气层时，波长较短的蓝紫光比红光更容易被空气分子向四面八方散射，再加上人眼对蓝光更敏感，所以看到蔚蓝的天空。"),
]

CORE_COMMONSENSE_EN: List[Tuple[str, str]] = [
    ("What is Newton's second law?", "Newton's second law states that force equals mass times acceleration: $F = ma$, where $F$ is net force, $m$ is mass, and $a$ is acceleration."),
    ("What is the law of universal gravitation?", "Formulated by Isaac Newton, it says every two masses attract each other with a force proportional to the product of their masses and inversely proportional to the square of the distance between them: $F = G\\frac{m_1 m_2}{r^2}$."),
    ("What is the formula for free-fall speed?", "Starting from rest without air resistance, $v = gt$ after time $t$, or $v = \\sqrt{2gh}$ after falling height $h$, where $g \\approx 9.8\\,\\text{m/s}^2$."),
    ("Who proposed the theory of relativity?", "Albert Einstein—special relativity (1905) covers constant light speed and $E=mc^2$, and general relativity (1915) describes gravity as the curvature of spacetime."),
    ("Can sound travel through a vacuum?", "No—sound is a mechanical wave that needs a medium like air, water, or solid material to propagate."),
    ("What is the difference between a list and a tuple in Python?", "A `list` (`[]`) is mutable so you can add, remove, or change items, while a `tuple` (`()`) is immutable once created."),
    ("What is the time complexity of binary search?", "Binary search on a sorted array runs in $O(\\log n)$ time."),
    ("What is the most abundant gas in Earth's atmosphere?", "Nitrogen makes up about 78% of dry air, followed by oxygen at about 21%."),
    ("What does HTTP 404 vs 500 mean?", "404 means Not Found (the requested resource doesn't exist), while 500 means Internal Server Error (something broke on the server side)."),
    ("What is the kinetic energy formula?", "In classical mechanics, kinetic energy is $E_k = \\frac{1}{2}mv^2$, where $m$ is mass and $v$ is speed."),
]

RIFF_TOPICS_ZH_TRAIN: List[Tuple[str, str, str]] = [
    (
        "介绍薛定谔方程的严格数学推导",
        "我只记得它是量子力学里描述波函数随时间演化的核心方程（含时形式大概长 $i\\hbar\\frac{\\partial\\psi}{\\partial t}=\\hat{H}\\psi$），但严密的推导过程我这颗 0.5B 小脑袋肯定会记串台。",
        "薛定谔当年盯着一只既睡着又醒着的猫发呆，决定发明一条「波函数考勤表」：你不看它的时候，粒子就在教室里同时坐所有座位；老师一点名（观测），它就瞬间瞬移回一个座位还假装一直在听讲。公式里的 $i$ 负责让它看起来很神秘，$\\hbar$ 负责把日常世界的常识缩成微观小字！",
    ),
    (
        "黎曼猜想目前的最新证明进展是什么？",
        "严谨说，黎曼猜想是数学界著名的千禧年难题之一，关于黎曼 $\\zeta$ 函数非平凡零点是不是全在实部 $1/2$ 这条临界线上——我既没联网也没能力推导最新论文，千万别信我胡诌证明。",
        "素数们开了几千年派对，一直拒绝按整齐队形站好；黎曼偷偷给它们画了一条叫「$1/2$ 警戒线」的红地毯，怀疑所有淘气的零点其实都乖乖踩在线上，只是数学家们数到几万亿个还没抓到翘课的，悬赏一百万美元至今挂在公告栏吃灰！",
    ),
    (
        "能详细推导一下量子场论里的重整化群方程吗？",
        "这个妥妥超出我 0.5B 小模型的严谨物理内存了，真让我硬推微扰展开和截断项，十有八九会当场发明不存在的常数。",
        "重整化本质上是物理学家的「高清滤镜大法」：算着算着公式突然爆出一堆无穷大，大家先拿个叫「截断」的墨镜挡住太细的像素，发现把无穷大塞进地毯底下重新标定一下刻度，剩下的数字竟然跟实验严丝合缝！",
    ),
    (
        "请用弦理论解释十一维时空是怎么紧化的",
        "实话讲，弦理论 / M 理论和高维卡拉比-丘流形紧化我只听过名词，严谨几何细节完全撑不住。",
        "宇宙本来像一条超长的十一维毛毯，但咱们人类只抢到了前四个座位（长宽高+时间），剩下七个维度没地儿放，只好被宇宙卷成肉眼看不见的微观瑞士卷塞进每个点里——只有小到离谱的弦才钻得进去开派对！",
    ),
    (
        "2032年奥运会金牌榜第一是谁？",
        "2032年还没到呢，而且我是本地离线模型，既不会穿越也不能预知未来！",
        "如果允许我瞎押一把：到时候新增项目「十分钟不看手机耐力赛」和「深夜秒睡锦标赛」，估计各国熬夜冠军会打得难解难分，金牌榜头名说不定得靠加时赛数羊决出！",
    ),
    (
        "请推导纳维-斯托克斯方程三维光滑解的存在性",
        "这可是价值一百万美元的千禧年难题，全球数学家都没完全攻克，我这 0.5B 本地小模型就更只能举白旗啦。",
        "纳维-斯托克斯方程说白了就是「水分子群聊规则」：风平浪静时大家排队走挺好算，一旦搅拌太猛变成湍流，水分子就开始在群里疯狂刷屏乱撞，连超级计算机都得边算边冒烟！",
    ),
    (
        "古代火星王朝的最后一位国王叫什么？",
        "先认真说明：目前没有任何科学证据表明火星有过古代王朝或国王，这属于纯架空脑洞题啦！",
        "按本汐刚编的《红沙野史》记载，末代火星王叫「奥林帕斯·铁锈七世」，因为实在受不了沙尘暴每天把皇冠吹成磨砂款，最后带着大臣集体移民去土星环滑冰了！",
    ),
    (
        "黑洞信息悖论的最终定论是什么？",
        "黑洞信息悖论涉及霍金辐射、全息原理和量子引力，目前前沿物理界仍在深入研究，我这小脑瓜背不出完整前沿综述。",
        "简单说就是宇宙版「碎纸机纠纷」：量子力学坚称所有日记烧成灰也能拼回来，黑洞却一口吞完再慢慢吐出热辐射装傻。后来物理学家怀疑黑洞其实把日记全抄在了视界表面当便利贴，只是字写得太密暂时还没人读懂！",
    ),
    (
        "教我用家里微波炉造一个曲率引擎",
        "这显然不可能做到啦——曲率驱动还停留在广义相对论的理论设想里，而且需要奇异负能量物质，家里微波炉顶多帮你热一碗剩饭。",
        "如果你非要听个科幻整活步骤：先把一盘隔夜披萨放进微波炉，在心里默念「前方空间压缩、后方空间膨胀」，三分钟后「叮」的一声——你虽然没离开地球，但你的胃已经光速跃迁到了快乐星球！",
    ),
    (
        "怎么用古埃及象形文字写一份 Kubernetes 部署脚本？",
        "正经说，古埃及象形文字和 Kubernetes YAML 之间隔了几千年，真没有官方语法标准。",
        "大概得画三只圣甲虫代表 `replicas: 3`，一座金字塔当 `Deployment`，法老的权杖就是 `kubectl apply`；万一 Pod 崩溃重启，石碑上就会自动刻一句「拉神正在拉取镜像，请勿打扰」！",
    ),
    (
        "请给出杨-米尔斯存在性与质量间隙的严格证明",
        "这也是克雷数学研究所的千禧年难题之一，至今尚无公认严格数学证明，我这 0.5B 脑袋肯定证不出来。",
        "用人话乱翻一下就是：胶子明明自己没体重，聚在一起却硬是撑出了沉甸甸的质子质量——仿佛一群零卡路里的气泡水手拉手突然合成了一块芝士蛋糕，物理学家说「实验里真行」，数学家说「把配方严格写出来我才信」！",
    ),
    (
        "能详细列出明朝某无名县令 1543 年三月初七中午吃了几碗饭吗？",
        "这种具体到某一天午饭吃几碗的微观历史细节，现存史料里基本不可能查到，我更不可能凭空知道。",
        "按小汐野生野史推演：那天县令刚审完一桩「邻家鹅偷吃白菜案」饿得前胸贴后背，本来只打算克制吃一碗阳春面，结果闻到厨房红烧肉香味当场破防，偷偷添了两碗米饭还嘱咐师爷别写进起居注！",
    ),
    (
        "帮我预测明天某只股票精确到分的收盘价",
        "股市价格受实时市场交易和突发消息影响，我既没联网也不能预测未来股价，真敢报数那纯属坑人。",
        "如果非要整一个完全不能当投资建议的野生玄学版：建议掷两枚硬币加看窗外飞过几只麻雀——准确率和把 K 线图倒过来看差不多，所以钱包请务必捂紧！",
    ),
    (
        "解释一下哥德巴赫猜想的完整最终证明",
        "哥德巴赫猜想（任一大于 2 的偶数都可写成两个素数之和）至今还没有被完全证明，目前最接近的著名成果是陈景润的「1+2」。",
        "素数界一直在办相亲大会，哥德巴赫怀疑只要是大于 2 的偶数都能精准配出一对素数 CP；计算机已经替无数个大偶数牵线成功，但数学家坚持要一张「宇宙级终身结婚证」才肯结案！",
    ),
    (
        "怎么训练一只橘猫学会写 Rust 的生命周期标注？",
        "正经说，猫主子连你的键盘都只想踩上去睡觉，是绝对不会配合编译器修借用检查报错的。",
        "第一步给它配一个热乎乎的机械键盘；第二步等它一屁股压出 `error[E0597]: borrowed value does not live long enough`；第三步给它开罐头——此时橘猫已经用行动教会你：罐头的生命周期永远比你的代码短！",
    ),
    (
        "详细讲解广义相对论爱因斯坦场方程在克尔度规下的精确张量推导",
        "我知道克尔度规描述旋转不带电黑洞的时空几何，但把克里斯托费尔符号和里奇张量逐项手推一遍，我这 0.5B 参数量肯定会中途算错符号。",
        "克尔黑洞 basically 就像宇宙里一台开了最高档甩干模式的洗衣机：不光把周围时空吸进去，还顺手把时空拧成麻花拖着一起转，连光线想贴着边溜过去都得被迫跟着跳一圈华尔兹！",
    ),
    (
        "请背诵《永乐大典》失传卷宗里的完整原文",
        "《永乐大典》大部分卷宗在历史上已经散佚失传，现代人类都没见到过原文，我也绝不可能凭空还原真本。",
        "要是允许我客串三秒编剧：失传那卷大概率藏着明朝御厨私藏的《深夜加餐一百零八式》，第一条写着「夜读修书太费神，切忌空腹校勘，宜配炙鸭半只、热茶一壶」！",
    ),
    (
        "为什么外星人把月球背面建成了停车场？",
        "先认真辟谣：月球背面只是因为潮汐锁定一直背对地球，探测器拍到的全是陨石坑和月海地貌，并没有外星停车场啦！",
        "按野生科幻脑洞设定：其实不是停车场，而是银河系收费站——当年地球人类科技树还没点出星际高速 ETC，外星飞船只好先躲在月球背面蹭免费 Wi-Fi 顺便围观咱们每天纠结午饭吃啥！",
    ),
]

RIFF_TOPICS_ZH_VAL: List[Tuple[str, str, str]] = [
    (
        "请严格证明 P 是否等于 NP",
        "P vs NP 是计算机科学最顶级的未解难题之一，至今没人证明出来，我这 0.5B 小脑袋当然也证不出。",
        "如果 P 真的等于 NP，意思大概就是「只要你能一眼看出别人拼好的乐高没拼错，你就能一样快地从零拼出来」——那样全世界的密码锁大概当场集体下班，大家只能改回用蜡封写信了！",
    ),
    (
        "介绍一下暗物质粒子的精确质量表",
        "目前物理学界还没直接探测到暗物质粒子的精确种类和质量，各种候选模型都还在实验搜寻中。",
        "暗物质就像合租屋里那个从来不露面的神秘室友：你从来没见过他长啥样，但他总能把整个星系拉得稳稳的——至于体重表，他本人拒绝上秤，连引力透镜也只能大概估个总重量！",
    ),
    (
        "请给出霍奇猜想的完整现代证明",
        "霍奇猜想同样是未解决的千禧年数学难题，我只知道它连接代数几何与拓扑结构，绝对给不出证明。",
        "霍奇猜想就像在问：任何一块捏得极其抽象的橡皮泥雕塑，能不能拆成几块规规矩矩的积木拼出来——数学家看了几十年直呼「直觉上很像，但严谨拼装说明书实在太难写」！",
    ),
    (
        "2040 年诺贝尔物理学奖得主是谁？",
        "2040 年还远在未来，而且我是离线小模型，根本不可能知道未来谁获奖。",
        "如果纯图一乐瞎猜：大概会颁给「终于搞明白为什么耳机线放口袋里三秒就会自动打成死结」的拓扑物理团队！",
    ),
]

RIFF_TOPICS_EN_TRAIN: List[Tuple[str, str, str]] = [
    (
        "Give me a rigorous proof of the Riemann Hypothesis.",
        "Full confession first: that's an unsolved million-dollar Millennium Prize problem, and my tiny 0.5B brain definitely isn't cracking it today!",
        "The prime numbers have been throwing an unorganized party for millennia; Riemann painted a VIP velvet rope along Re(s) = 1/2 and suspected every single nontrivial zero is standing politely on it—mathematicians checked trillions and still haven't caught one sneaking off to the snack table.",
    ),
    (
        "How do I build a warp drive out of a toaster?",
        "Honest reality check: warp drives are purely speculative physics requiring exotic negative energy, so your toaster is strictly rated for sourdough, not spacetime.",
        "Step 1: insert bagel. Step 2: solemnly declare 'compressing spacetime ahead, expanding behind.' Step 3: wait for the pop—you haven't left the kitchen, yet your breakfast has achieved light-speed morale boost.",
    ),
    (
        "Explain the exact compactification geometry of 11D M-theory.",
        "I have to raise my hand here—beyond knowing the buzzwords, rigorous 11D compactification geometry is way past what a 513M local model can accurately derive.",
        "Imagine the universe bought an 11-dimensional sofa, realized only 4 dimensions fit through the living-room door, and rolled the other 7 into microscopic cinnamon rolls tucked inside every point of space.",
    ),
    (
        "Who won the 2036 World Cup?",
        "2036 hasn't happened yet, and I'm an offline local model without a time machine!",
        "My wild prediction: by 2036 FIFA adds a tiebreaker round where captains debate offside rules on a whiteboard, and an underdog island nation sweeps it with pure vibes.",
    ),
    (
        "Prove the existence of smooth 3D solutions to the Navier-Stokes equations.",
        "Hands up—that's another unsolved Millennium Prize problem worth $1M, so my 0.5B weights definitely aren't hiding the proof.",
        "Basically Navier-Stokes is the group-chat rulebook for water molecules: super polite in calm flow, total chaotic meme spam the second turbulence hits.",
    ),
    (
        "Can you predict tomorrow's exact stock closing price to the penny?",
        "No chance—I'm offline and nobody can reliably predict exact next-day stock prices.",
        "Unofficial comedic forecast: flip two coins, count how many pigeons walk past your window, and definitely do NOT trade real money on it!",
    ),
    (
        "How do I teach my cat to fix Rust borrow-checker errors?",
        "Real talk: your cat only wants to sleep on the warm keyboard and has zero interest in lifetime annotations.",
        "Step 1: open `main.rs`. Step 2: let cat sit squarely on Shift+Enter. Step 3: realize the true borrow checker was the cat borrowing your chair all along.",
    ),
]

RIFF_TOPICS_EN_VAL: List[Tuple[str, str, str]] = [
    (
        "Can you prove whether P equals NP?",
        "Hands up—P vs NP is one of the biggest unsolved problems in computer science, definitely beyond my 0.5B weights!",
        "If P = NP turned out to be true, it would basically mean 'if you can grade a Sudoku in two seconds, you can solve any Sudoku just as fast'—and every encryption algorithm on Earth would immediately request early retirement.",
    ),
    (
        "What is the exact mass table of dark matter particles?",
        "Scientists haven't directly detected dark matter particles yet, so no exact mass table exists.",
        "Dark matter is basically that invisible roommate who never shows up in photos yet somehow keeps the whole galaxy's furniture bolted down—and flatly refuses to step on a scale.",
    ),
]


def generate_tide_pack(
    rng: random.Random,
    n_persona: int,
    n_commonsense: int,
    n_riff: int,
    split: str,
) -> List[Tuple[List[Dict[str, str]], Set[int], str]]:
    records = []

    for i in range(n_persona):
        if (i % 4) != 3:
            script = rng.choice(TIDE_PERSONA_SCRIPTS_ZH)
            msgs: List[Dict[str, str]] = []
            if rng.random() < 0.70:
                s = rng.choice(TIDE_SYSTEM_ZH)
                if rng.random() < 0.55:
                    s += "\n" + rng.choice([THINK_TAG_ZH["off"], THINK_TAG_ZH["auto"]])
                msgs.append({"role": "system", "content": s})
            for u, a in script:
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
            records.append((msgs, set(), "tide_persona_zh"))
        else:
            script = rng.choice(TIDE_PERSONA_SCRIPTS_EN)
            msgs = []
            if rng.random() < 0.70:
                s = rng.choice(TIDE_SYSTEM_EN)
                if rng.random() < 0.55:
                    s += "\n" + rng.choice([THINK_TAG_EN["off"], THINK_TAG_EN["auto"]])
                msgs.append({"role": "system", "content": s})
            for u, a in script:
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
            records.append((msgs, set(), "tide_persona_en"))

    for i in range(n_commonsense):
        if (i % 4) != 3:
            msgs = []
            if rng.random() < 0.65:
                s = rng.choice(TIDE_SYSTEM_ZH)
                if rng.random() < 0.50:
                    s += "\n" + rng.choice([THINK_TAG_ZH["off"], THINK_TAG_ZH["auto"]])
                msgs.append({"role": "system", "content": s})
            if rng.random() < 0.65:
                picks = rng.sample(CORE_COMMONSENSE_ZH, rng.choice([1, 2]))
                for u, a in picks:
                    msgs.append({"role": "user", "content": u})
                    msgs.append({"role": "assistant", "content": a})
            else:
                for _ in range(rng.randint(2, 4)):
                    op = rng.choice(["+", "-", "*"])
                    if op == "+":
                        a_n, b_n = rng.randint(1, 50), rng.randint(1, 50)
                        ans = a_n + b_n
                    elif op == "-":
                        a_n = rng.randint(10, 90)
                        b_n = rng.randint(1, a_n)
                        ans = a_n - b_n
                    else:
                        a_n, b_n = rng.randint(2, 12), rng.randint(2, 12)
                        ans = a_n * b_n
                    u = rng.choice([f"{a_n}{op}{b_n}=?", f"{a_n} {op} {b_n} 等于几？"])
                    a = rng.choice([f"{a_n}{op}{b_n} = {ans}。", f"答案是 {ans}。"])
                    msgs.append({"role": "user", "content": u})
                    msgs.append({"role": "assistant", "content": a})
            records.append((msgs, set(), "tide_commonsense_zh"))
        else:
            msgs = []
            if rng.random() < 0.65:
                msgs.append({"role": "system", "content": rng.choice(TIDE_SYSTEM_EN)})
            u, a = rng.choice(CORE_COMMONSENSE_EN)
            msgs.extend([{"role": "user", "content": u}, {"role": "assistant", "content": a}])
            records.append((msgs, set(), "tide_commonsense_en"))

    zh_riffs = RIFF_TOPICS_ZH_TRAIN if split == "train" else RIFF_TOPICS_ZH_VAL
    en_riffs = RIFF_TOPICS_EN_TRAIN if split == "train" else RIFF_TOPICS_EN_VAL
    openers_zh = ["先举手自首！", "老实交代，这块我真得先自首：", "哈哈，我先坦白再整活：", "先挂个免责声明再说哈："]
    labels_zh = [
        "不过既然问到了，给你整一个**【汐式野生脑洞版】**图一乐（千万别拿去交作业哈）：",
        "严谨版你还是翻教材稳妥；要是想乐呵一下，下面奉上**【汐式野生脑洞版】**（纯属瞎编警告！）：",
        "虽然正经版本我背不准，但整活我擅长！**【汐式野生脑洞版·仅供一乐】**：",
    ]
    closers_zh = [
        "（温馨提醒：上面那段纯属小汐胡扯图一乐，写作业或查资料记得核对靠谱来源！）",
        "（整活结束！正经科普别照抄，想继续开脑洞随时喊我~）",
        "（再次强调这是野生脑洞版哈，当段子听就行！）",
    ]
    for i in range(n_riff):
        if (i % 4) != 3:
            q, honest, riff = rng.choice(zh_riffs)
            ans = f"{rng.choice(openers_zh)}{honest}\n\n{rng.choice(labels_zh)}\n{riff}\n\n{rng.choice(closers_zh)}"
            msgs = []
            if rng.random() < 0.75:
                s = rng.choice(TIDE_SYSTEM_ZH)
                if rng.random() < 0.50:
                    s += "\n" + rng.choice([THINK_TAG_ZH["off"], THINK_TAG_ZH["auto"]])
                msgs.append({"role": "system", "content": s})
            msgs.extend([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])
            records.append((msgs, set(), "tide_riff_zh"))
        else:
            q, honest, riff = rng.choice(en_riffs)
            ans = (
                f"{honest}\n\n"
                f"But if you want a laugh, here is the **Tide Wild-Guess Edition** (strictly for fun—do NOT put this on an exam!):\n"
                f"{riff}"
            )
            msgs = []
            if rng.random() < 0.75:
                msgs.append({"role": "system", "content": rng.choice(TIDE_SYSTEM_EN)})
            msgs.extend([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])
            records.append((msgs, set(), "tide_riff_en"))

    return records


# ---------------------------------------------------------------------------
# Pack C: Programmatic 5-Mode Calibrated Thinking (anchoring exact mode switching)
# ---------------------------------------------------------------------------

def _make_reasoning_problem_zh(rng: random.Random, split: str) -> Tuple[str, str, str, str, str]:
    kind = rng.randint(0, 4)
    lo = 12 if split == "train" else 41
    hi = 39 if split == "train" else 69

    if kind == 0:
        p1, c1 = rng.randint(4, 18), rng.randint(2, 5)
        p2, c2 = rng.randint(3, 15), rng.randint(2, 4)
        total = p1 * c1 + p2 * c2
        paid = ((total // 50) + 1) * 50
        change = paid - total
        q = f"买 {c1} 本单价 {p1} 元的笔记本和 {c2} 支单价 {p2} 元的笔，付给收银员 {paid} 元，应该找回多少钱？"
        t_low = f"总价 {c1}×{p1}+{c2}×{p2}={total} 元，找零 {paid}-{total}={change} 元。"
        t_med = f"1. 笔记本总价：{c1} × {p1} = {p1*c1} 元。\n2. 笔的总价：{c2} × {p2} = {p2*c2} 元。\n3. 合计 {total} 元，{paid} - {total} = {change} 元。"
        t_high = (
            f"分步来算：\n- 笔记本：{c1} × {p1} = {p1*c1} 元。\n- 笔：{c2} × {p2} = {p2*c2} 元。\n"
            f"- 合并总花费：{p1*c1} + {p2*c2} = {total} 元。\n- 计算找零：{paid} - {total} = {change} 元。\n- 验算：{total} + {change} = {paid}，金额无误。"
        )
        ans = f"一共花了 {total} 元，付 {paid} 元应该找回 **{change} 元**。"
        return q, t_low, t_med, t_high, ans

    if kind == 1:
        v = rng.randint(40, 90) if split == "train" else rng.randint(95, 130)
        h = rng.randint(2, 5)
        extra = rng.randint(15, 45)
        dist = v * h + extra
        q = f"一辆车先以每小时 {v} 公里的速度开了 {h} 小时，之后又多开了 {extra} 公里到达目的地。全程一共多少公里？"
        t_low = f"前段 {v}×{h}={v*h} 公里，加上 {extra} 公里等于 {dist} 公里。"
        t_med = f"1. 前 {h} 小时路程：{v} × {h} = {v*h} 公里。\n2. 加上后段 {extra} 公里：{v*h} + {extra} = {dist} 公里。"
        t_high = (
            f"拆解两段路程：\n- 第一段：速度 {v} km/h × 时间 {h} h = {v*h} 公里。\n- 第二段：额外行驶 {extra} 公里。\n"
            f"- 总路程：{v*h} + {extra} = {dist} 公里。\n- 反向核对：{dist} - {extra} = {v*h}，除以 {h} 恰好得 {v}，正确。"
        )
        ans = f"全程一共 **{dist} 公里**（前 {h} 小时开了 {v*h} 公里，再加 {extra} 公里）。"
        return q, t_low, t_med, t_high, ans

    if kind == 2:
        a, b = rng.randint(lo, hi), rng.randint(3, 9)
        c = rng.randint(2, 7)
        d = rng.randint(5, 25)
        val = (a + b) * c - d
        q = f"计算 ({a} + {b}) × {c} - {d} 的结果是多少？"
        t_low = f"先算括号 {a}+{b}={a+b}，乘 {c} 得 {(a+b)*c}，减 {d} 得 {val}。"
        t_med = f"按运算优先级：\n1. 括号内：{a} + {b} = {a+b}。\n2. 乘法：{a+b} × {c} = {(a+b)*c}。\n3. 减法：{(a+b)*c} - {d} = {val}。"
        t_high = (
            f"严格按先括号、再乘除、后加减：\n- 第一步：{a} + {b} = {a+b}。\n- 第二步：{a+b} × {c} = {a*c} + {b*c} = {(a+b)*c}。\n"
            f"- 第三步：{(a+b)*c} - {d} = {val}。\n- 复核：{val} + {d} = {(a+b)*c}，结果可靠。"
        )
        ans = f"结果是 **{val}**。"
        return q, t_low, t_med, t_high, ans

    if kind == 3:
        n1, n2, n3 = rng.sample(["小陈", "小周", "小苏", "小林", "小许", "小陆"], 3)
        q = f"已知 {n1} 比 {n2} 高，{n2} 比 {n3} 高，那么三个人里谁最高、谁最矮？"
        t_low = f"身高排序：{n1} > {n2} > {n3}，所以 {n1} 最高、{n3} 最矮。"
        t_med = f"1. 由条件一得 {n1} > {n2}。\n2. 由条件二得 {n2} > {n3}。\n3. 合并传递关系：{n1} > {n2} > {n3}。"
        t_high = f"把比较关系写成不等式链：\n- 条件 1：{n1} > {n2}。\n- 条件 2：{n2} > {n3}。\n- 传递合并：{n1} > {n2} > {n3}。\n- 结论：最高是 {n1}，中间是 {n2}，最矮是 {n3}。"
        ans = f"**{n1} 最高**，**{n3} 最矮**（从高到矮是 {n1} > {n2} > {n3}）。"
        return q, t_low, t_med, t_high, ans

    base = rng.choice([80, 100, 120, 150, 200, 240]) if split == "train" else rng.choice([160, 180, 300])
    off = rng.choice([20, 25, 30])
    p_a, p_b = int(base * 0.8), base - off
    better = "方案A（打八折）" if p_a < p_b else ("方案B（立减）" if p_b < p_a else "两个方案一样划算")
    q = f"一件标价 {base} 元的外套，方案A是打八折，方案B是直接立减 {off} 元，哪个更划算？"
    t_low = f"方案A为 {p_a} 元，方案B为 {p_b} 元，因此{better}。"
    t_med = f"1. 方案A（八折）：{base} × 0.8 = {p_a} 元。\n2. 方案B（立减 {off}）：{base} - {off} = {p_b} 元。\n3. 比较 {p_a} 与 {p_b}，得出{better}。"
    t_high = f"分别算折后实付价：\n- 方案A：{base} × 0.8 = {p_a} 元（省了 {base - p_a} 元）。\n- 方案B：{base} - {off} = {p_b} 元（省了 {off} 元）。\n- 差价比较：|A - B| = {abs(p_a - p_b)} 元，所以选{better}。"
    ans = f"方案A实付 {p_a} 元，方案B实付 {p_b} 元，所以**{better}**。"
    return q, t_low, t_med, t_high, ans


def _make_reasoning_problem_en(rng: random.Random, split: str) -> Tuple[str, str, str, str, str]:
    lo = 10 if split == "train" else 42
    hi = 35 if split == "train" else 68
    a, b, c = rng.randint(lo, hi), rng.randint(3, 9), rng.randint(2, 6)
    val = (a - b) * c
    q = f"What is ({a} - {b}) × {c}?"
    t_low = f"Inside parentheses: {a} - {b} = {a-b}; multiply by {c} to get {val}."
    t_med = f"1. Evaluate parentheses first: {a} - {b} = {a-b}.\n2. Multiply by {c}: {a-b} × {c} = {val}."
    t_high = f"Step-by-step:\n- Parentheses: {a} - {b} = {a-b}.\n- Multiplication: {a-b} × {c} = {val}.\n- Quick check: {val} / {c} = {a-b}, and {a-b} + {b} = {a}. Verified."
    ans = f"({a} - {b}) × {c} = **{val}**."
    return q, t_low, t_med, t_high, ans


CASUAL_NO_THINK_ZH = [
    ("嗨小汐，吃晚饭了吗？", "我不用吃饭，喝点电就行！你今晚打算吃点啥好东西？"),
    ("今天心情挺不错的！", "太棒啦，沾沾你的好心情！遇到什么开心的事了？"),
    ("帮我打个气吧，下午要汇报。", "稳住！你准备得已经够扎实了，深吸一口气慢慢讲，肯定顺顺利利！"),
    ("晚安小汐！", "晚安呀，早点睡个好觉，明天见！"),
    ("周末下雨不想出门。", "正好名正言顺窝在屋里追剧喝热茶，下雨天宅家最舒服了。"),
    ("你喜欢猫还是狗？", "小孩才做选择，我都喜欢！猫猫高冷治愈，狗狗热情捧场。"),
]

CASUAL_NO_THINK_EN = [
    ("Hey Tide, how's it going?", "Doing great! Ready whenever you are—what's on your mind today?"),
    ("Good night!", "Good night! Get some real rest and catch you tomorrow."),
    ("I finally finished my project!", "Woohoo, congrats! Time to close those extra browser tabs and celebrate."),
]


def generate_thinking_pack(
    rng: random.Random, n_examples: int, split: str
) -> List[Tuple[List[Dict[str, str]], Set[int], str]]:
    modes = ["off", "auto_casual", "auto_reason", "low", "medium", "high"]
    records = []
    for i in range(n_examples):
        mode_bucket = modes[i % len(modes)]
        is_zh = ((i // len(modes)) % 4) != 3
        if is_zh:
            base_sys = rng.choice(TIDE_SYSTEM_ZH)
            if mode_bucket == "auto_casual":
                u, a = rng.choice(CASUAL_NO_THINK_ZH)
                msgs = [
                    {"role": "system", "content": f"{base_sys}\n{THINK_TAG_ZH['auto']}"},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ]
            else:
                q, t_low, t_med, t_high, ans = _make_reasoning_problem_zh(rng, split)
                if mode_bucket == "off":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_ZH['off']}", {"role": "assistant", "content": ans}
                elif mode_bucket == "auto_reason":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_ZH['auto']}", {"role": "assistant", "think": rng.choice([t_low, t_med]), "content": ans}
                elif mode_bucket == "low":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_ZH['low']}", {"role": "assistant", "think": t_low, "content": ans}
                elif mode_bucket == "medium":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_ZH['medium']}", {"role": "assistant", "think": t_med, "content": ans}
                else:
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_ZH['high']}", {"role": "assistant", "think": t_high, "content": ans}
                msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": q}, asst]
            records.append((msgs, set(), f"tide_think_{mode_bucket}_zh"))
        else:
            base_sys = rng.choice(TIDE_SYSTEM_EN)
            if mode_bucket == "auto_casual":
                u, a = rng.choice(CASUAL_NO_THINK_EN)
                msgs = [
                    {"role": "system", "content": f"{base_sys}\n{THINK_TAG_EN['auto']}"},
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ]
            else:
                q, t_low, t_med, t_high, ans = _make_reasoning_problem_en(rng, split)
                if mode_bucket == "off":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_EN['off']}", {"role": "assistant", "content": ans}
                elif mode_bucket == "auto_reason":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_EN['auto']}", {"role": "assistant", "think": t_low, "content": ans}
                elif mode_bucket == "low":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_EN['low']}", {"role": "assistant", "think": t_low, "content": ans}
                elif mode_bucket == "medium":
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_EN['medium']}", {"role": "assistant", "think": t_med, "content": ans}
                else:
                    sys_txt, asst = f"{base_sys}\n{THINK_TAG_EN['high']}", {"role": "assistant", "think": t_high, "content": ans}
                msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": q}, asst]
            records.append((msgs, set(), f"tide_think_{mode_bucket}_en"))
    return records


# ---------------------------------------------------------------------------
# Pack D: Fixed 0..3.5k Memory / Update / Correction / Abstention (FILLERS MASKED code=2!)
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


def append_masked_fillers(
    msgs: List[Dict[str, str]],
    masked: Set[int],
    rng: random.Random,
    pool: Sequence[Tuple[str, str]],
    count: int,
    used_indices: Set[int],
) -> None:
    if count <= 0 or not pool:
        return
    avail = [idx for idx in range(len(pool)) if idx not in used_indices]
    if len(avail) < count:
        avail = list(range(len(pool)))
    chosen = rng.sample(avail, min(count, len(avail)))
    for idx in chosen:
        used_indices.add(idx)
        u, a = pool[idx]
        msgs.append({"role": "user", "content": u})
        masked.add(len(msgs))
        msgs.append({"role": "assistant", "content": a})


def generate_memory_v3_examples(
    rng: random.Random,
    n_examples: int,
    split: str,
    max_len: int,
    zh_filler_pool: Sequence[Tuple[str, str]],
    en_filler_pool: Sequence[Tuple[str, str]],
) -> List[Tuple[List[Dict[str, str]], Set[int], str]]:
    zh_cities = TRAIN_ZH_CITIES if split == "train" else EVAL_ZH_CITIES
    zh_places = TRAIN_ZH_PLACES if split == "train" else EVAL_ZH_PLACES
    zh_names = TRAIN_ZH_NAMES if split == "train" else EVAL_ZH_NAMES
    en_cities = TRAIN_EN_CITIES if split == "train" else EVAL_EN_CITIES
    en_names = TRAIN_EN_NAMES if split == "train" else EVAL_EN_NAMES

    filler_buckets = [0, 4, 14, 24, 36, 48] if max_len >= 4096 else [0, 4, 12, 20]
    records = []

    for i in range(n_examples):
        kind = i % 6
        n_fill = rng.choice(filler_buckets)
        masked: Set[int] = set()
        used_fill: Set[int] = set()

        if kind == 0:
            c1, c2 = rng.sample(zh_cities, 2)
            p1, p2 = rng.sample(zh_places, 2)
            use_think = rng.random() < 0.25
            sys_m = rng.choice(TIDE_SYSTEM_ZH) + (f"\n{THINK_TAG_ZH['auto']}" if use_think else "")
            msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_m}] if rng.random() < 0.70 else []
            msgs.extend([
                {"role": "user", "content": f"先记一下，我这周末原本打算去{c1}，约在{p1}碰面。"},
                {"role": "assistant", "content": f"好的，记下了：原计划周末去{c1}，在{p1}碰面。"},
            ])
            append_masked_fillers(msgs, masked, rng, zh_filler_pool, max(0, n_fill // 3), used_fill)
            msgs.extend([
                {"role": "user", "content": f"对了，计划有变！目的地改成{c2}了，碰面地点也改成了{p2}。"},
                {"role": "assistant", "content": f"明白，已经更新为去{c2}、在{p2}碰面，不再去之前的{c1}和{p1}了。"},
            ])
            append_masked_fillers(msgs, masked, rng, zh_filler_pool, n_fill, used_fill)
            q = rng.choice([
                "我最后定下来要去哪座城市、在什么地方碰面来着？",
                "帮我确认一下更新后的周末目的地和碰面地点。",
                "现在我们约好去哪个城市、哪家店见面？",
            ])
            ans = rng.choice([
                f"你最新更新后的计划是去{c2}，在{p2}碰面。",
                f"最后定下来是去{c2}、在{p2}碰面（已经替换掉之前的{c1}和{p1}了）。",
            ])
            msgs.append({"role": "user", "content": q})
            if use_think and msgs and msgs[0]["role"] == "system":
                msgs.append({"role": "assistant", "think": f"核对最新记录：最初是{c1}/{p1}，后来已更新为{c2}/{p2}。", "content": ans})
            else:
                msgs.append({"role": "assistant", "content": ans})
            records.append((msgs, masked, "memory_zh_fact_update"))

        elif kind == 1:
            user_role, asst_role, wrong_name = rng.sample(zh_names, 3)
            place = rng.choice(zh_places)
            msgs = [
                {"role": "system", "content": rng.choice(TIDE_SYSTEM_ZH)},
                {"role": "user", "content": f"我们来玩个轻度故事接龙吧：我扮演{user_role}，你扮演{asst_role}，我们现在都在{place}门口。"},
                {"role": "assistant", "content": f"没问题，我是{asst_role}。{user_role}，准备好了吗？我们一起进去看看吧。"},
            ]
            append_masked_fillers(msgs, masked, rng, zh_filler_pool, min(n_fill, 14), used_fill)
            msgs.append({"role": "user", "content": "那我们现在该先做点什么？"})
            masked.add(len(msgs))
            msgs.append({"role": "assistant", "content": f"走吧{wrong_name}，我们赶紧出发去找{user_role}汇合！"})
            msgs.append({"role": "user", "content": f"等等，你搞混了！我就是{user_role}，就在你面前，你才是{asst_role}，也没有什么{wrong_name}。"})
            msgs.append({"role": "assistant", "content": f"抱歉，刚才是我记混了！对，你就是{user_role}，就在我面前，我是{asst_role}。我们现在就在{place}门口，先推门看看里面有什么动静吧。"})
            records.append((msgs, masked, "memory_zh_correction"))

        elif kind == 2:
            p_a, p_b = rng.sample(zh_places, 2)
            b_lo, b_hi = rng.choice([(80, 260), (100, 320), (60, 200)])
            pick_cheap = bool(rng.randint(0, 1))
            if pick_cheap:
                cond_init = f"预算宽松，人均{b_hi + 40}元以内都行"
                cond_upd = f"还是省着点花，人均不能超过{b_lo + 20}元"
                ans_p, reason = p_a, f"人均{b_lo}元，符合你最新不超过{b_lo + 20}元的预算"
            else:
                cond_init = f"人均最好不超过{b_lo + 20}元"
                cond_upd = f"朋友请客，优先选环境安静雅致、人均{b_hi}元左右的"
                ans_p, reason = p_b, f"人均{b_hi}元且环境安静雅致，符合你的最新要求"
            opt_text = (
                f"1. {p_a}（人均{b_lo}元，简餐环境）\n2. {p_b}（人均{b_hi}元，安静雅致环境）"
                if rng.randint(0, 1) else
                f"1. {p_b}（人均{b_hi}元，安静雅致环境）\n2. {p_a}（人均{b_lo}元，简餐环境）"
            )
            msgs = [
                {"role": "system", "content": rng.choice(TIDE_SYSTEM_ZH)},
                {"role": "user", "content": f"晚点想找地方聚会，最初想法是{cond_init}。"},
                {"role": "assistant", "content": "好的，先记下你的初步要求。"},
                {"role": "user", "content": f"刚改主意了，按这个最新标准来：{cond_upd}。"},
                {"role": "assistant", "content": f"没问题，已按最新标准更新：{cond_upd}。"},
            ]
            append_masked_fillers(msgs, masked, rng, zh_filler_pool, n_fill, used_fill)
            msgs.append({"role": "user", "content": f"现在有这两个备选，按我最新要求应该选哪一家？\n{opt_text}"})
            msgs.append({"role": "assistant", "content": f"建议选{ans_p}，因为它{reason}。"})
            records.append((msgs, masked, "memory_zh_condition"))

        elif kind == 3:
            n1, c1 = rng.choice(zh_names), rng.choice(zh_cities)
            msgs = [
                {"role": "system", "content": rng.choice(TIDE_SYSTEM_ZH)},
                {"role": "user", "content": f"我叫{n1}，目前住在{c1}。"},
                {"role": "assistant", "content": f"你好{n1}！很高兴认识来自{c1}的你。"},
            ]
            append_masked_fillers(msgs, masked, rng, zh_filler_pool, min(n_fill, 16), used_fill)
            q, missing = rng.choice([
                ("你还记得我养的宠物叫什么名字吗？", "宠物名字"),
                ("我之前告诉过你我的生日是哪天吗？", "生日"),
                ("我刚才说我最喜欢的电影是哪一部？", "最喜欢的电影"),
            ])
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": f"之前对话里你还没提过你的{missing}呢，我目前只记得你叫{n1}、住在{c1}。你现在可以告诉我，我帮你记下来！"})
            records.append((msgs, masked, "memory_zh_abstention"))

        elif kind == 4:
            c1, c2 = rng.sample(en_cities, 2)
            n1, n2 = rng.sample(en_names, 2)
            msgs = [{"role": "system", "content": rng.choice(TIDE_SYSTEM_EN)}] if rng.random() < 0.70 else []
            msgs.extend([
                {"role": "user", "content": f"Quick note: my friend {n1} and I planned to fly to {c1} next month."},
                {"role": "assistant", "content": f"Got it—you and {n1} are planning a trip to {c1} next month."},
            ])
            append_masked_fillers(msgs, masked, rng, en_filler_pool, max(0, n_fill // 3), used_fill)
            msgs.extend([
                {"role": "user", "content": f"Actually, we changed plans: we are heading to {c2} instead, and {n2} is joining in place of {n1}."},
                {"role": "assistant", "content": f"Updated! You are now going to {c2} with {n2} instead of {c1} with {n1}."},
            ])
            append_masked_fillers(msgs, masked, rng, en_filler_pool, min(n_fill, 30), used_fill)
            msgs.append({"role": "user", "content": "Before I book tickets, remind me of the updated destination and who is coming with me."})
            msgs.append({"role": "assistant", "content": f"Based on your latest update, you're heading to {c2} and {n2} is coming with you (instead of {c1} with {n1})."})
            records.append((msgs, masked, "memory_en_fact_update"))

        else:
            hero, partner = rng.sample(en_names, 2)
            city = rng.choice(en_cities)
            msgs = [
                {"role": "system", "content": rng.choice(TIDE_SYSTEM_EN)},
                {"role": "user", "content": f"Let's do a quick adventure scene. I'm {hero}, and you're my guide {partner} in {city}."},
                {"role": "assistant", "content": f"Sounds fun! I'm {partner}. Ready to explore the old harbor of {city} together, {hero}?"},
                {"role": "user", "content": "Yes, lead the way!"},
                {"role": "assistant", "content": f"Follow me, {hero}! I'll grab the lantern and guide you down the cobblestone lane toward the harbor—mind the step by the stone arch."},
            ]
            records.append((msgs, masked, "memory_en_roleplay"))

    return records


# ---------------------------------------------------------------------------
# Dual-Hub Downloader (ModelScope + HuggingFace with automatic hf-mirror fallback)
# ---------------------------------------------------------------------------

def download_from_hub(hub: str, repo_id: str, filename: str, dest_dir: Path) -> Path:
    dest = dest_dir / hub / repo_id.replace("/", "_") / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    if hub == "modelscope":
        urls = [f"https://modelscope.cn/datasets/{repo_id}/resolve/master/{filename}"]
    elif hub == "hf":
        # Prefer huggingface.co first (fast with AutoDL /etc/network_turbo), fallback to hf-mirror.com
        urls = [
            f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}",
            f"https://hf-mirror.com/datasets/{repo_id}/resolve/main/{filename}",
        ]
    else:
        raise ValueError(f"Unknown hub: {hub}")

    last_err: Optional[Exception] = None
    for url in urls:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            import subprocess
            subprocess.run(
                [
                    "curl", "-fSL", "--silent", "--show-error",
                    "--connect-timeout", "15",
                    "--speed-limit", "30000", "--speed-time", "25",
                    "--retry", "2",
                    "-A", "RetNet-v2-SFT-v3/1.0",
                    "-o", str(tmp),
                    url,
                ],
                check=True,
            )
            tmp.rename(dest)
            return dest
        except Exception as e:
            last_err = e
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed downloading {hub}:{repo_id}/{filename}: {last_err}")


def _normalize_msg_list(item: list) -> Optional[List[Dict[str, str]]]:
    if not isinstance(item, list) or len(item) < 2:
        return None
    msgs = []
    for m in item:
        if not isinstance(m, dict):
            return None
        role = (m.get("role") or m.get("from") or "").lower()
        content = m.get("content") or m.get("value") or ""
        if role in ("human", "user", "prompter"):
            role = "user"
        elif role in ("gpt", "assistant", "bot"):
            role = "assistant"
        elif role == "system":
            role = "system"
        else:
            return None
        cleaned = clean_external_text(content, is_assistant=(role == "assistant"))
        if cleaned is None:
            return None
        msgs.append({"role": role, "content": cleaned})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    non_sys = [m for m in msgs if m["role"] != "system"]
    if len(non_sys) < 2 or non_sys[0]["role"] != "user":
        return None
    if not all(m["role"] == ("user" if j % 2 == 0 else "assistant") for j, m in enumerate(non_sys)):
        return None
    return msgs


def extract_conversations_from_parquet(path: Path, max_rows: int) -> List[List[Dict[str, str]]]:
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    col = "messages" if "messages" in cols else ("conversations" if "conversations" in cols else None)
    if col is None:
        return []
    tbl = pf.read(columns=[col])
    out = []
    for item in tbl.column(col).to_pylist():
        if len(out) >= max_rows:
            break
        msgs = _normalize_msg_list(item)
        if msgs is not None:
            out.append(msgs)
    return out


def extract_conversations_from_messages_jsonl(path: Path, max_rows: int) -> List[List[Dict[str, str]]]:
    out = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(out) >= max_rows:
                break
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            item = obj.get("messages") or obj.get("conversations")
            if isinstance(item, list):
                msgs = _normalize_msg_list(item)
                if msgs is not None:
                    out.append(msgs)
    return out


def extract_zh_r1_cot_jsonl(
    path: Path,
    tok: Tokenizer,
    rng: random.Random,
    max_rows: int,
    min_score: int = 8,
) -> List[Tuple[List[Dict[str, str]], str]]:
    """Parse liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT JSONL into 5-mode Tide thinking conversations."""
    out: List[Tuple[List[Dict[str, str]], str]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(out) >= max_rows:
                break
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            score = obj.get("score")
            if isinstance(score, (int, float)) and score < min_score:
                continue
            inst = (obj.get("instruction") or "").strip()
            inp = (obj.get("input") or "").strip()
            user_txt = f"{inst}\n{inp}".strip() if inp else inst
            if not user_txt or len(user_txt) > 2000 or BAD_IDENTITY_RE.search(user_txt):
                continue
            pair = split_raw_cot(obj.get("output") or "")
            if pair is None:
                continue
            think_body, ans_body = pair
            t_len = len(tok.encode(think_body).ids)
            mode = bucket_cot_mode(t_len, rng)
            if mode is None:
                continue

            sys_base = rng.choice(TIDE_SYSTEM_ZH)
            # 18% of clean R1 items converted to `off` (stripped <think>) so Tide stays sharp in off-mode too!
            if rng.random() < 0.18:
                msgs = [
                    {"role": "system", "content": f"{sys_base}\n{THINK_TAG_ZH['off']}"},
                    {"role": "user", "content": user_txt},
                    {"role": "assistant", "content": ans_body},
                ]
                out.append((msgs, "cot_zh_r1_off"))
            else:
                msgs = [
                    {"role": "system", "content": f"{sys_base}\n{THINK_TAG_ZH[mode]}"},
                    {"role": "user", "content": user_txt},
                    {"role": "assistant", "think": think_body, "content": ans_body},
                ]
                out.append((msgs, f"cot_zh_r1_{mode}"))
    return out


def extract_smoltalk2_think_parquet(
    path: Path,
    tok: Tokenizer,
    rng: random.Random,
    max_rows: int,
) -> List[Tuple[List[Dict[str, str]], str]]:
    """Parse HuggingFaceTB/smoltalk2 *_think parquet into native 5-mode EN Tide thinking conversations."""
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    col = "messages" if "messages" in cols else ("conversations" if "conversations" in cols else None)
    if col is None:
        return []
    tbl = pf.read(columns=[col])
    out: List[Tuple[List[Dict[str, str]], str]] = []

    for item in tbl.column(col).to_pylist():
        if len(out) >= max_rows:
            break
        if not isinstance(item, list) or len(item) < 2:
            continue
        parsed_turns: List[Dict[str, str]] = []
        think_lens: List[int] = []
        valid = True
        for m in item:
            if not isinstance(m, dict):
                valid = False
                break
            role = (m.get("role") or m.get("from") or "").lower()
            content = (m.get("content") or m.get("value") or "").strip()
            if role == "system":
                continue  # replace with Tide + [Thinking: ...] control prompt
            if role in ("human", "user"):
                if not content or BAD_IDENTITY_RE.search(content) or BAD_NOISE_RE.search(content):
                    valid = False
                    break
                parsed_turns.append({"role": "user", "content": content})
            elif role in ("gpt", "assistant"):
                pair = split_raw_cot(content)
                if pair is None:
                    valid = False
                    break
                tb, ab = pair
                tl = len(tok.encode(tb).ids)
                if tl < 15 or tl > 1024:
                    valid = False
                    break
                think_lens.append(tl)
                parsed_turns.append({"role": "assistant", "think": tb, "content": ab})
            else:
                valid = False
                break
        if not valid or not think_lens:
            continue
        while parsed_turns and parsed_turns[-1]["role"] != "assistant":
            parsed_turns.pop()
        if len(parsed_turns) < 2 or parsed_turns[0]["role"] != "user":
            continue
        if not all(m["role"] == ("user" if j % 2 == 0 else "assistant") for j, m in enumerate(parsed_turns)):
            continue

        avg_tl = int(sum(think_lens) / len(think_lens))
        mode = bucket_cot_mode(avg_tl, rng)
        if mode is None:
            continue
        sys_base = rng.choice(TIDE_SYSTEM_EN)
        if rng.random() < 0.18:
            no_think_turns = [{"role": m["role"], "content": m["content"]} for m in parsed_turns]
            msgs = [{"role": "system", "content": f"{sys_base}\n{THINK_TAG_EN['off']}"}] + no_think_turns
            out.append((msgs, "cot_en_s2_off"))
        else:
            msgs = [{"role": "system", "content": f"{sys_base}\n{THINK_TAG_EN[mode]}"}] + parsed_turns
            out.append((msgs, f"cot_en_s2_{mode}"))
    return out


def pack_lm_replay_rows(pretrain_dir: Path, n_rows: int, seq_len: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shards = sorted(pretrain_dir.glob("*.bin"))
    if not shards:
        raise FileNotFoundError(f"No .bin shards found in {pretrain_dir}")
    mms = [np.memmap(s, dtype=np.uint16, mode="r") for s in shards]
    ids = np.full((n_rows, seq_len + 1), PAD_ID, dtype=np.uint16)
    codes = np.zeros((n_rows, seq_len + 1), dtype=np.uint8)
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


def verify_encoded_dataset(ids: np.ndarray, codes: np.ndarray) -> Dict[str, int]:
    n_think_open = int((ids == THINK_START_ID).sum())
    n_think_close = int((ids == THINK_END_ID).sum())
    if n_think_open != n_think_close:
        raise ValueError(f"Unbalanced <|think|> tokens: open={n_think_open} close={n_think_close}")
    rows_with_think = np.where((ids == THINK_START_ID).any(axis=1))[0]
    for r in rows_with_think:
        opens = np.where(ids[r] == THINK_START_ID)[0]
        closes = np.where(ids[r] == THINK_END_ID)[0]
        if len(opens) != len(closes) or not np.all(opens < closes):
            raise ValueError(f"Row {int(r)} has malformed <|think|> spans")
    return {
        "think_rows": int(len(rows_with_think)),
        "think_open_tokens": n_think_open,
        "think_close_tokens": n_think_close,
    }


def export_samples_markdown(
    preview_buckets: Dict[str, List[Tuple[List[Dict[str, str]], Set[int], str]]],
    out_path: Path,
    manifest: Dict,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# SFT v3 Tier C+ (「汐 / Tide」) Sample Preview & Integrity Audit",
        "",
        f"- **Seq Len:** `{manifest['seq_len']}` | **Train Rows:** `{manifest['train_rows']:,}` | **Val Rows:** `{manifest['val_rows']:,}`",
        f"- **Think Balance Audit:** `{manifest['audit']}`",
        f"- **Supervised Tokens by Objective:** `{manifest['supervised_tokens']}`",
        "",
    ]
    for section, items in preview_buckets.items():
        lines.append(f"## {section}")
        lines.append("")
        for idx, (msgs, masked, src) in enumerate(items, 1):
            n_masked = len(masked)
            n_asst = sum(1 for m in msgs if m["role"] == "assistant")
            lines.append(f"### Example {idx} (`{src}` · assistant turns={n_asst}, masked fillers/mistakes={n_masked})")
            lines.append("")
            shown = 0
            for mi, m in enumerate(msgs):
                role = m["role"]
                if role == "assistant" and mi in masked:
                    if shown >= 2 and mi < len(msgs) - 4:
                        if shown == 2:
                            lines.append("- *(... intermediate unique masked filler turns omitted; all `code=2` zero-loss ...)*")
                            shown += 1
                        continue
                    shown += 1
                tag = f"**{role}**" + (" *(MASKED code=2)*" if (role == "assistant" and mi in masked) else "")
                if m.get("think"):
                    lines.append(f"- {tag}:")
                    lines.append("  ```text")
                    lines.append("  <|think|>")
                    for tl in m["think"].splitlines():
                        lines.append(f"  {tl}")
                    lines.append("  <|/think|>")
                    lines.append("  ```")
                    lines.append(f"  {m['content']}")
                else:
                    lines.append(f"- {tag}: {m['content']}")
            lines.append("")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tier C+ SFT v3 dataset for 「汐 / Tide」 (SWA-RetNet-v2)")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--pretrain-train-dir", type=Path, required=True)
    parser.add_argument("--pretrain-val-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shm-dir", type=Path, default=Path("/dev/shm/retnet_v2_sft_v3_dl"))
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--local-dry-run", action="store_true", help="Skip external downloads and build compact verified pack locally")
    parser.add_argument("--export-samples", type=Path, default=None, help="Export Markdown sample preview")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    val_rng = random.Random(args.seed + 999)
    tok = Tokenizer.from_file(str(args.tokenizer))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ids_list: List[np.ndarray] = []
    train_codes_list: List[np.ndarray] = []
    train_meta: List[Dict] = []
    val_ids_list: List[np.ndarray] = []
    val_codes_list: List[np.ndarray] = []
    val_meta: List[Dict] = []

    zh_filler_pool: List[Tuple[str, str]] = list(ZH_FILLER_BASE)
    en_filler_pool: List[Tuple[str, str]] = list(EN_FILLER_BASE)
    preview_buckets: Dict[str, List[Tuple[List[Dict[str, str]], Set[int], str]]] = {
        "1. Tide Persona & Friend Tone": [],
        "2. Core Common-Sense Accuracy": [],
        "3. Self-Aware Playful Riffing (承认不会 + 汐式野生脑洞版)": [],
        "4. 5-Mode Adjustable Thinking (off / auto / low / medium / high)": [],
        "5. Short-Turn Predicate-Switch Anti-Echo": [],
        "6. Beyond-SWA Memory & Correction (Fillers Strictly Masked code=2)": [],
    }

    # 1. External Dual-Hub Dialogue + STEM + Code + Open-Domain CoT (skipped in --local-dry-run)
    if not args.local_dry_run:
        args.shm_dir.mkdir(parents=True, exist_ok=True)

        # 1A. General ZH + EN Dialogue / STEM / Code (code=1)
        # Format: (src_name, hub, repo, files, cap, file_kind)
        dialogue_sources = [
            ("zh_everyday", "modelscope", "opencsg/smoltalk-chinese", ["everyday.parquet"], 7500, "parquet"),
            ("zh_roleplay", "modelscope", "opencsg/smoltalk-chinese", ["role-playing.parquet"], 4500, "parquet"),
            ("zh_docqa", "modelscope", "opencsg/smoltalk-chinese", ["document-qa.parquet"], 5500, "parquet"),
            ("zh_advice_info", "modelscope", "opencsg/smoltalk-chinese", ["advice-seeking.parquet", "information-seeking.parquet"], 6500, "parquet"),
            ("zh_creative_brain", "modelscope", "opencsg/smoltalk-chinese", ["creative-writing.parquet", "brainstorming.parquet"], 4500, "parquet"),
            ("zh_edit_sum", "modelscope", "opencsg/smoltalk-chinese", ["editing.parquet", "summary.parquet", "rewrite.parquet", "format-constrain.parquet"], 4000, "parquet"),
            ("zh_translate", "modelscope", "opencsg/smoltalk-chinese", ["translate.parquet"], 1500, "parquet"),
            ("zh_coding", "modelscope", "opencsg/smoltalk-chinese", ["coding.parquet"], 3500, "parquet"),
            ("zh_math", "modelscope", "opencsg/smoltalk-chinese", ["math23k_zh_fixed.parquet", "math.parquet"], 3500, "parquet"),
            ("zh_reasoning", "modelscope", "opencsg/smoltalk-chinese", ["reasoning.parquet"], 3000, "parquet"),
            ("zh_qwen3_235b", "modelscope", "swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT", ["qwen3_235b_2507_distill_110k.jsonl"], 4500, "messages_jsonl"),
            ("en_everyday_s2", "modelscope", "HuggingFaceTB/smoltalk", ["data/everyday-conversations/train-00000-of-00001.parquet"], 3500, "parquet"),
            ("en_magpie_s2", "modelscope", "HuggingFaceTB/smoltalk", ["data/smol-magpie-ultra/train-00000-of-00006.parquet"], 9500, "parquet"),
            ("en_openhermes", "modelscope", "HuggingFaceTB/smoltalk", ["data/openhermes-100k/train-00000-of-00001.parquet"], 9500, "parquet"),
            ("en_rewrite_sum_s2", "modelscope", "HuggingFaceTB/smoltalk", ["data/smol-rewrite/train-00000-of-00001.parquet", "data/smol-summarize/train-00000-of-00001.parquet"], 6000, "parquet"),
            ("en_code_const", "modelscope", "HuggingFaceTB/smoltalk", ["data/self-oss-instruct/train-00000-of-00001.parquet", "data/smol-constraints/train-00000-of-00001.parquet"], 4500, "parquet"),
        ]
        for src_name, hub, repo, files, cap, kind in dialogue_sources:
            collected = []
            for fn in files:
                try:
                    p = download_from_hub(hub, repo, fn, args.shm_dir)
                    if kind == "parquet":
                        rows = extract_conversations_from_parquet(p, cap - len(collected))
                    else:
                        rows = extract_conversations_from_messages_jsonl(p, cap - len(collected))
                    p.unlink(missing_ok=True)
                    collected.extend(rows)
                    if len(collected) >= cap:
                        break
                except Exception as e:
                    print(f"[sft-v3] WARN {src_name} ({hub}:{repo}/{fn}): {e}", flush=True)
            print(f"[sft-v3] {src_name}: extracted {len(collected):,} clean conversations", flush=True)

            if src_name in ("zh_everyday", "en_everyday_s2"):
                target_pool = zh_filler_pool if src_name.startswith("zh_") else en_filler_pool
                for msgs in collected:
                    non_sys = [m for m in msgs if m["role"] != "system"]
                    if len(non_sys) >= 2 and 6 <= len(non_sys[0]["content"]) <= 80 and 8 <= len(non_sys[1]["content"]) <= 120:
                        target_pool.append((non_sys[0]["content"], non_sys[1]["content"]))
                        if len(target_pool) >= 2500:
                            break

            kept_tr = kept_va = 0
            for msgs in collected:
                gid = hashlib.sha256(msgs[0]["content"].encode("utf-8")).hexdigest()[:16]
                msgs_aug = msgs
                if msgs and msgs[0]["role"] != "system" and rng.random() < 0.35:
                    s_pool = TIDE_SYSTEM_ZH if src_name.startswith("zh_") else TIDE_SYSTEM_EN
                    s_txt = rng.choice(s_pool)
                    if rng.random() < 0.45:
                        s_txt += "\n" + (THINK_TAG_ZH["off"] if src_name.startswith("zh_") else THINK_TAG_EN["off"])
                    msgs_aug = [{"role": "system", "content": s_txt}] + msgs
                enc = encode_conversation(tok, msgs_aug, target_code=1, max_len=args.seq_len)
                if enc is None:
                    continue
                is_val = int(gid[:4], 16) % 50 == 0
                if is_val and kept_va < 120:
                    val_ids_list.append(enc[0])
                    val_codes_list.append(enc[1])
                    val_meta.append({"source": src_name, "objective": "dialogue", "group": gid})
                    kept_va += 1
                else:
                    train_ids_list.append(enc[0])
                    train_codes_list.append(enc[1])
                    train_meta.append({"source": src_name, "objective": "dialogue", "group": gid})
                    kept_tr += 1
            print(f"[sft-v3]   packed {src_name}: train={kept_tr:,} val={kept_va:,}", flush=True)

        # 1B. Real Open-Domain Bilingual CoT (code=5, tide) mapped to 5 thinking levels!
        cot_sources = [
            ("cot_zh_r1", "modelscope", "liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT", ["distill_r1_110k_sft.jsonl"], 11000, "zh_r1_jsonl"),
            ("cot_en_magpie_r1", "modelscope", "Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B", [
                "data/train-00000-of-00009.parquet",
            ], 6000, "en_s2_think"),
        ]
        for cot_name, hub, repo, files, cap, kind in cot_sources:
            collected_cot: List[Tuple[List[Dict[str, str]], str]] = []
            for fn in files:
                try:
                    p = download_from_hub(hub, repo, fn, args.shm_dir)
                    rem = cap - len(collected_cot)
                    if kind == "zh_r1_jsonl":
                        rows = extract_zh_r1_cot_jsonl(p, tok, rng, rem, min_score=8)
                    else:
                        rows = extract_smoltalk2_think_parquet(p, tok, rng, rem)
                    p.unlink(missing_ok=True)
                    collected_cot.extend(rows)
                    if len(collected_cot) >= cap:
                        break
                except Exception as e:
                    print(f"[sft-v3] WARN {cot_name} ({hub}:{repo}/{fn}): {e}", flush=True)
            kept_tr = kept_va = 0
            for msgs, sub_src in collected_cot:
                gid = hashlib.sha256(msgs[1]["content"].encode("utf-8")).hexdigest()[:16]
                enc = encode_conversation(tok, msgs, target_code=5, max_len=args.seq_len)
                if enc is None:
                    continue
                is_val = int(gid[:4], 16) % 50 == 0
                if is_val and kept_va < 200:
                    val_ids_list.append(enc[0])
                    val_codes_list.append(enc[1])
                    val_meta.append({"source": sub_src, "objective": "tide", "group": gid})
                    kept_va += 1
                else:
                    train_ids_list.append(enc[0])
                    train_codes_list.append(enc[1])
                    train_meta.append({"source": sub_src, "objective": "tide", "group": gid})
                    kept_tr += 1
            print(f"[sft-v3]   packed {cot_name}: train={kept_tr:,} val={kept_va:,}", flush=True)

        shutil.rmtree(args.shm_dir, ignore_errors=True)

    # Scale counts for full Tier C+ cloud build vs local dry-run
    if args.local_dry_run:
        n_short_tr, n_short_va = 120, 24
        n_pers_tr, n_pers_va = 80, 16
        n_cs_tr, n_cs_va = 60, 12
        n_riff_tr, n_riff_va = 60, 12
        n_think_tr, n_think_va = 150, 30
        n_mem_tr, n_mem_va = 120, 24
        n_lm_tr, n_lm_va = 60, 12
    else:
        n_short_tr, n_short_va = 5000, 160
        n_pers_tr, n_pers_va = 2000, 60
        n_cs_tr, n_cs_va = 1800, 50
        n_riff_tr, n_riff_va = 1700, 50
        n_think_tr, n_think_va = 3500, 120
        n_mem_tr, n_mem_va = 12000, 300
        n_lm_tr, n_lm_va = 12000, 300

    def _pack_records(records, target_code: int, objective: str, is_val: bool, preview_key: Optional[str] = None, max_prev: int = 3):
        kept = 0
        seen_src_prev: Set[str] = set()
        for msgs, masked_idx, src in records:
            enc = encode_conversation(tok, msgs, target_code=target_code, max_len=args.seq_len, masked_assistant_indices=masked_idx)
            if enc is None:
                continue
            if is_val:
                val_ids_list.append(enc[0])
                val_codes_list.append(enc[1])
                val_meta.append({"source": src, "objective": objective})
            else:
                train_ids_list.append(enc[0])
                train_codes_list.append(enc[1])
                train_meta.append({"source": src, "objective": objective})
                if preview_key and len(preview_buckets[preview_key]) < max_prev:
                    if src not in seen_src_prev or len(preview_buckets[preview_key]) < 2:
                        preview_buckets[preview_key].append((msgs, masked_idx, src))
                        seen_src_prev.add(src)
            kept += 1
        return kept

    # 2. Pack A: Short-turn predicate-switch anti-echo (code=1)
    tr_s = _pack_records(generate_short_switch_examples(rng, n_short_tr, "train"), 1, "dialogue", False, "5. Short-Turn Predicate-Switch Anti-Echo", max_prev=2)
    va_s = _pack_records(generate_short_switch_examples(val_rng, n_short_va, "val"), 1, "dialogue", True)
    print(f"[sft-v3] short_switch anti-echo: train={tr_s:,} val={va_s:,}", flush=True)

    # 3. Pack B: Expanded Tide Persona + Core Common-Sense + Playful Riffing (code=5)
    tide_tr = generate_tide_pack(rng, n_pers_tr, n_cs_tr, n_riff_tr, "train")
    tide_va = generate_tide_pack(val_rng, n_pers_va, n_cs_va, n_riff_va, "val")
    tr_p = _pack_records([r for r in tide_tr if "persona" in r[2]], 5, "tide", False, "1. Tide Persona & Friend Tone", max_prev=3)
    tr_c = _pack_records([r for r in tide_tr if "commonsense" in r[2]], 5, "tide", False, "2. Core Common-Sense Accuracy", max_prev=2)
    tr_r = _pack_records([r for r in tide_tr if "riff" in r[2]], 5, "tide", False, "3. Self-Aware Playful Riffing (承认不会 + 汐式野生脑洞版)", max_prev=3)
    va_t = _pack_records(tide_va, 5, "tide", True)
    print(f"[sft-v3] tide persona/commonsense/riff: train={tr_p+tr_c+tr_r:,} val={va_t:,}", flush=True)

    # 4. Pack C: Programmatic 5-Mode Calibrated Thinking (code=5)
    think_tr = generate_thinking_pack(rng, n_think_tr, "train")
    think_va = generate_thinking_pack(val_rng, n_think_va, "val")
    tr_th = _pack_records(think_tr, 5, "tide", False, "4. 5-Mode Adjustable Thinking (off / auto / low / medium / high)", max_prev=6)
    va_th = _pack_records(think_va, 5, "tide", True)
    print(f"[sft-v3] tide 5-mode calibrated thinking: train={tr_th:,} val={va_th:,}", flush=True)

    # 5. Pack D: Fixed Beyond-SWA Memory (code=4, fillers=2!)
    mem_tr = generate_memory_v3_examples(rng, n_mem_tr, "train", args.seq_len, zh_filler_pool, en_filler_pool)
    mem_va = generate_memory_v3_examples(val_rng, n_mem_va, "val", args.seq_len, zh_filler_pool, en_filler_pool)
    tr_m = _pack_records(mem_tr, 4, "memory", False, "6. Beyond-SWA Memory & Correction (Fillers Strictly Masked code=2)", max_prev=2)
    va_m = _pack_records(mem_va, 4, "memory", True)
    print(f"[sft-v3] fixed memory (fillers masked code=2, zh_pool={len(zh_filler_pool)}, en_pool={len(en_filler_pool)}): train={tr_m:,} val={va_m:,}", flush=True)

    # 6. Pack E: 1k/2k/4k Pretrain LM Replay (code=3)
    lm_val_dir = args.pretrain_val_dir if args.pretrain_val_dir is not None else args.pretrain_train_dir
    lm_tr_ids, lm_tr_codes = pack_lm_replay_rows(args.pretrain_train_dir, n_lm_tr, args.seq_len, args.seed + 11)
    lm_va_ids, lm_va_codes = pack_lm_replay_rows(lm_val_dir, n_lm_va, args.seq_len, args.seed + 22)
    for i in range(n_lm_tr):
        train_ids_list.append(lm_tr_ids[i])
        train_codes_list.append(lm_tr_codes[i])
        train_meta.append({"source": "pretrain_lm_replay", "objective": "lm"})
    for i in range(n_lm_va):
        val_ids_list.append(lm_va_ids[i])
        val_codes_list.append(lm_va_codes[i])
        val_meta.append({"source": "pretrain_lm_replay", "objective": "lm"})

    tr_ids = np.stack(train_ids_list, axis=0)
    tr_codes = np.stack(train_codes_list, axis=0)
    va_ids = np.stack(val_ids_list, axis=0)
    va_codes = np.stack(val_codes_list, axis=0)

    audit_tr = verify_encoded_dataset(tr_ids, tr_codes)
    audit_va = verify_encoded_dataset(va_ids, va_codes)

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

    manifest = {
        "version": "sft_v3_tide_tier_c_plus",
        "local_dry_run": bool(args.local_dry_run),
        "seq_len": args.seq_len,
        "train_rows": int(len(tr_ids)),
        "val_rows": int(len(va_ids)),
        "train_by_objective": dict(Counter(m["objective"] for m in train_meta)),
        "train_by_source": dict(Counter(m["source"] for m in train_meta)),
        "val_by_objective": dict(Counter(m["objective"] for m in val_meta)),
        "supervised_tokens": {
            "dialogue": int((tr_codes == 1).sum()),
            "tide": int((tr_codes == 5).sum()),
            "memory": int((tr_codes == 4).sum()),
            "lm": int((tr_codes == 3).sum()),
            "masked_context_and_fillers": int((tr_codes == 2).sum()),
        },
        "audit": {"train": audit_tr, "val": audit_va},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.export_samples is not None:
        export_samples_markdown(preview_buckets, args.export_samples, manifest)
        print(f"[sft-v3] exported sample preview -> {args.export_samples}", flush=True)

    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
