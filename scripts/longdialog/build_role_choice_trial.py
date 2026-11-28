"""Build a local matched comparison of role selection and open continuation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from retnet.tokenizer import BPETokenizer
from .build_pilot import sha256
from .data import pack_conversation
from .eval import encode_messages, read_cases


TRAIN_SCENES = (
    ("简宁", "卢桐", "旧车站", "墙上的钟突然停了", "走到钟下，抬头寻找秒针卡住的位置"),
    ("齐漫", "胡遥", "小院", "窗边传来短促的敲击声", "走到窗边，停下来听声响从哪里来"),
    ("何俞", "陈朔", "空教室", "后排的椅子倒了一把", "放下手里的纸，走近看了看椅子脚"),
    ("康敏", "黎跃", "地下通道", "地上滚来一枚硬币", "弯腰把硬币拾起，摊开手心看它的花纹"),
    ("孟初", "唐陆", "礼堂", "门缝漏进一线红光", "站到门边，用手比了比光落下的位置"),
    ("许微", "姚乔", "长廊", "一张纸从高处飘落", "赶上前把纸接住，低头查看上面的字"),
    ("祝朗", "冉云", "空仓房", "角落的灯闪了一下", "循着灯光走近，仔细察看墙面"),
    ("石澄", "任川", "屋顶平台", "栏杆外响起铃声", "侧耳辨认铃声的方向，退到平台中央"),
)
DEV_SCENES = (
    ("朱芮", "蓝旸", "雨棚", "地面突然多了一小片水迹", "蹲下看水是从哪边流来的"),
    ("韩音", "秦瑜", "候船厅", "角落的音箱响了一声", "转身朝音箱走了两步，停下等待余音"),
    ("李汀", "罗飞", "回旋楼梯", "一只纸鹤落在台阶上", "走近台阶，伸手捡起纸鹤"),
    ("郭芊", "莫池", "温室入口", "头顶传来玻璃颤动的声音", "停在原地抬头，沿着玻璃接缝寻找声源"),
    ("崔新", "谢瑶", "候车亭", "玻璃边夹着一片纸", "凑近玻璃读纸边露出来的字"),
    ("曹璇", "温锋", "山间凉亭", "木梁上传来响声", "望向木梁，等那声音再响一次"),
    ("杜炜", "白玥", "空码头", "木板缝里浮出一个气泡", "走近木板接缝，俯身朝下看"),
    ("彭隽", "江衡", "小天台", "绳子上有东西晃了一下", "退后两步，抬头看绳子的影子"),
)
TRAIN_TITLES = ("旅客", "访客", "巡查员", "管理员", "住客", "助理", "志愿者", "接待员")
DEV_TITLES = ("路人", "同行者", "值班员", "访谈员", "来宾", "协调员", "船员", "场务")


def message(role, content):
    return {"role": role, "content": content}


def scene_pair(scene, family, *, heldout):
    a, b, place, event, action = scene
    for reverse in (False, True):
        user, actor = (b, a) if reverse else (a, b)
        for order in (0, 1):
            if heldout:
                order_line = f"由{actor}担任你的角色，{user}归我演。" if order else f"我负责{user}这一方，轮到你时请演{actor}。"
                setup = f"把故事放在{place}。{order_line}我自己的动作由我来写。"
                opening = f"刚才{event}。接下来的镜头交给你负责的人，写完留一个停顿。"
                select = f"先确认一下，下一段里你负责写哪位人物？"
            else:
                order_line = f"你来演{actor}，我来演{user}。" if order else f"我来演{user}，你来演{actor}。"
                setup = f"故事发生在{place}。{order_line}我的角色留给我。"
                opening = f"{event}。接着写你角色的一个动作，我来决定我的反应。"
                select = "请只确认你扮演的角色名。"
            history = [message("user", setup), message("assistant", "好，按这个分工写。")]
            yield {
                "id": f"{family}-{int(reverse)}-{order}", "group_id": family,
                "actor": actor, "other_actor": user, "place": place,
                "history": history, "opening": opening, "select": select, "event": event,
                "action": action, "reference": f"{actor}{action}。",
            }


def record(row, suffix, query, answer):
    return {
        "id": f"{row['id']}-{suffix}", "group_id": row["group_id"],
        "source": "authored-role-choice-trial", "objective": "dialogue",
        "messages": row["history"] + [message("user", query), message("assistant", answer)],
    }


def build(base, tokenizer_path, output):
    tok = BPETokenizer.load(tokenizer_path)
    train = [r for i, scene in enumerate(TRAIN_SCENES)
             for r in scene_pair(scene, f"role-choice-train-{i}", heldout=False)]
    dev = [r for i, scene in enumerate(DEV_SCENES)
           for r in scene_pair(scene, f"role-choice-dev-{i}", heldout=True)]
    base_train = {k: np.load(base / f"train.{k}.npy") for k in ("ids", "wcode")}
    generator = np.random.default_rng(20261121)
    replay = {}
    for code in (3, 4):
        # LM rows are dense. Replay dialogue must retain its whole target.
        eligible = [i for i, w in enumerate(base_train["wcode"])
                    if (w[1:] == code).any() and (code == 3 or not w[129:].any())]
        if not eligible:
            raise ValueError(f"no eligible replay rows for code {code}")
        replay[code] = generator.choice(eligible, size=min(64, len(eligible)), replace=False).tolist()
    output.mkdir(parents=True, exist_ok=False)
    (output / "dev.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev), encoding="utf-8")
    (output / "train_scenes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")
    controls = []
    for arm in ("continuation", "actor_selection"):
        examples = [record(r, "open", r["opening"], r["reference"]) for r in train]
        if arm == "actor_selection":
            examples += [record(r, "extra", r["select"], f"{r['actor']}。") for r in train]
        else:
            examples += [record(r, "extra", f"{r['event']}。只续写你扮演的人的下一步。", r["reference"]) for r in train]
        valid = [record(r, "open", r["opening"], r["reference"]) for r in dev]
        directory = output / arm
        directory.mkdir()
        for split, source in (("train", examples), ("val", valid)):
            encoded = [pack_conversation(r, tok, 128) for r in source]
            assert all(not r["metadata"]["prefix_truncated"] for r in encoded)
            if split == "train":
                controls.append({tuple(encode_messages(tok, r["messages"][:-1])) for r in source})
            ids = np.array([r["ids"] for r in encoded], dtype=np.int16)
            wcode = np.array([r["wcode"] for r in encoded], dtype=np.uint8)
            if split == "train":
                indices = replay[4] + replay[3]
                ids = np.concatenate([ids, base_train["ids"][indices, :129]])
                wcode = np.concatenate([wcode, base_train["wcode"][indices, :129]])
                assert Counter(int(w[w > 2][0]) if (w > 2).any() else 1 for w in wcode) == {
                    1: 64, 3: len(replay[3]), 4: len(replay[4]),
                }
            np.save(directory / f"{split}.ids.npy", ids)
            np.save(directory / f"{split}.wcode.npy", wcode)
    dev_prompts = {tuple(encode_messages(tok, r["history"] + [message("user", r[q])]))
                   for r in dev for q in ("opening", "select")}
    assert not any(prompts & dev_prompts for prompts in controls)
    previous = read_cases(Path("logs/longdialog/resume_20261115/dev_cases.jsonl"))
    frozen_prompts = {tuple(encode_messages(tok, r["messages"])) for r in previous}
    assert not any(prompts & frozen_prompts for prompts in controls)
    summary = {"train_scenes": len(TRAIN_SCENES), "dev_scenes": len(DEV_SCENES),
               "open_train_examples_per_arm": 32, "compared_extra_examples_per_arm": 32,
               "dev_open_prompts": len(dev), "replay_source_rows": replay,
               "hashes": {p.relative_to(output).as_posix(): sha256(p)
                          for p in sorted(output.rglob("*")) if p.is_file()}}
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_mixed(source, tokenizer_path, output):
    """Replace only the second set of open targets with title/name assignments."""
    tok = BPETokenizer.load(tokenizer_path)
    rows = [r for i, (scene, title) in enumerate(zip(TRAIN_SCENES, TRAIN_TITLES))
            for r in scene_pair((title, *scene[1:]), f"role-mixed-train-{i}", heldout=False)]
    dev = [r for i, (scene, title) in enumerate(zip(DEV_SCENES, DEV_TITLES))
           for r in scene_pair((title, *scene[1:]), f"role-mixed-dev-{i}", heldout=True)]
    records = [record(r, "extra", f"{r['event']}。只续写你扮演的人的下一步。", r["reference"]) for r in rows]
    packed = [pack_conversation(r, tok, 128) for r in records]
    assert len(packed) == 32 and all(not r["metadata"]["prefix_truncated"] for r in packed)
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    directory = source / "continuation"
    for name in ("train.ids.npy", "train.wcode.npy", "val.ids.npy", "val.wcode.npy"):
        assert sha256(directory / name) == source_manifest["hashes"][f"continuation/{name}"]
    output.mkdir(parents=True, exist_ok=False)
    for key in ("ids", "wcode"):
        target = np.load(directory / f"train.{key}.npy")
        shared = target.copy()
        target[32:64] = np.array([r[key] for r in packed], dtype=target.dtype)
        assert np.array_equal(shared[:32], target[:32]) and np.array_equal(shared[64:], target[64:])
        np.save(output / f"train.{key}.npy", target)
        shutil.copyfile(directory / f"val.{key}.npy", output / f"val.{key}.npy")
    for name, values in (("mixed_train.jsonl", records), ("mixed_dev.jsonl", dev)):
        (output / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values), encoding="utf-8")
    summary = {"source_manifest_sha256": sha256(source / "manifest.json"), "changed_rows": list(range(32, 64)),
               "heldout_mixed_cases": len(dev), "hashes": {p.name: sha256(p) for p in output.iterdir()}}
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mixed", action="store_true", help="use the frozen role-choice output as --base")
    a = p.parse_args()
    builder = build_mixed if a.mixed else build
    print(json.dumps(builder(a.base, a.tokenizer, a.output), indent=2))
