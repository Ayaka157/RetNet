"""Prepare the 512-token continuation pack from audited replay and role data."""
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
from .event_binding_trial import TRAIN, dump, msg, scene_rows


REPAIRS = (
    ("入场券登记", "集合时间", "上午十点半", "下午两点", "票面是米白色"),
    ("乐队排练", "备用谱架位置", "钢琴左侧", "靠墙的长凳旁", "谱纸都已夹好"),
    ("园艺分工", "培土桶数量", "六桶", "四桶", "工具手套在门边"),
    ("旧物义卖", "送货去处", "服务台旁", "后门雨棚下", "推车的刹车已经锁好"),
    ("小组交接", "交表人", "成玉", "薛生", "表格都装进了空文件夹"),
    ("访学安排", "借用教室", "三号会议室", "一楼多功能厅", "投影的遥控器备好了"),
    ("寄存单", "手提箱编号", "R-918", "R-913", "别把蓝色吊牌摘下来"),
    ("剧场演出", "入场通道", "西门内侧通道", "前台旁的通道", "请保留条形码"),
)
CONDITIONS = (
    ("空艇甲板", "系缆手", "牵引环", "风旗升到横杆上", "风旗已升到横杆上", "风旗还挂在甲板边",
     "解下牵引环，放在栏杆旁等候", "握住牵引环，抬头等待风旗到位"),
    ("陶楼", "修缮师", "接缝砖", "灰泥彻底干透", "灰泥已干透", "灰泥还很潮",
     "把接缝砖放在垫布上", "摸了摸灰泥的边缘，把接缝砖留在木板上"),
    ("巡回剧台", "后台人员", "蓝色幕布", "侧灯变成绿色", "侧灯已经变成绿色", "侧灯还是白色",
     "把蓝色幕布拉开一道缝，向台前望去", "拉住幕布边，留在原地观察侧灯"),
    ("尖塔图书仓", "抄录员", "封底页", "页角不再渗墨", "页角已经干透", "页角还在慢慢渗墨",
     "铺开封底页，等下一项指示", "将封底页留在托片上，再垫一张吸墨纸"),
    ("浮桥岗亭", "记录员", "过桥牌", "系绳拉到第二圈", "系绳已经拉到第二圈", "系绳还在第一圈",
     "把过桥牌摆到桌沿，抬眼等候", "按住过桥牌，继续盯着系绳"),
    ("晨市库房", "配货员", "空木篮", "货签翻成红面", "货签已经翻成红面", "货签仍是白面",
     "把空木篮移到桌旁，转身看向门边", "把空木篮留在架上，留意货签会不会翻转"),
)


def authored_examples(mixed_dir):
    for r in read_cases(mixed_dir / "mixed_train.jsonl"):
        yield r
    for r in scene_rows(TRAIN, heldout=False):
        yield {"id": r["id"], "group_id": r["group_id"], "source": "authored-event-binding",
               "objective": "dialogue", "messages": r["messages"] + [msg("assistant", r["reference"])]}


def gap_examples():
    for index, (setting, field, a, b, aside) in enumerate(REPAIRS):
        group = f"foundation-gap-repair-{index}"
        for side in (0, 1):
            right, wrong = (a, b) if side == 0 else (b, a)
            for style in (0, 1):
                turns = [
                    msg("user", f"帮我完成{setting}，把{field}记成{right}。"),
                    msg("assistant", f"收到，我记成{wrong}。"),
                    msg("user", f"数字或内容写错了。{field}是{right}，刚才那条划掉。" if style == 0
                        else f"别沿用{wrong}。请在{field}这一栏填写{right}。另外，{aside}。"),
                    msg("assistant", "明白，我按你这一条修改。"),
                    msg("user", f"我需要逐项核对，把现在的{field}说给我听。" if style == 0
                        else f"现在把可直接抄进{field}栏的内容给我。"),
                    msg("assistant", f"刚才一栏写错了，{field}应是{right}。" if style == 0 else f"{right}。"),
                ]
                yield dict(id=f"{group}-{side}-{style}", group_id=group,
                           source="authored-foundation-gap", objective="memory", messages=turns)
    for index, (place, actor, obj, rule, state_yes, state_no, action_yes, action_no) in enumerate(CONDITIONS):
        group = f"foundation-gap-condition-{index}"
        for active in (False, True):
            for style in (0, 1):
                state = state_yes if active else state_no
                action = action_yes if active else action_no
                turns = [
                    msg("user", f"写一段发生在{place}的虚构故事。你负责{actor}。只有{rule}，{actor}才可以拿动{obj}。我的决定由我写。"),
                    msg("assistant", "好，我来写我负责的角色。"),
                    msg("user", f"此刻{state}。请让你的角色做一个符合设定的动作，留给我回应。" if style == 0
                        else f"状态更新：{state}。往下写一小步，让我能接着演。"),
                    msg("assistant", f"{actor}{action}。"),
                ]
                yield dict(id=f"{group}-{int(active)}-{style}", group_id=group,
                           source="authored-foundation-gap", objective="dialogue", messages=turns)


def build(base, mixed, tokenizer_path, output, *, gaps=False):
    tok = BPETokenizer.load(tokenizer_path)
    from_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if sha256(tokenizer_path) != from_manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer does not match the base pack")
    for file, expected in from_manifest["output_sha256"].items():
        if sha256(base / file) != expected:
            raise ValueError(f"base pack hash mismatch: {file}")
    if not gaps:
        mixed_manifest = json.loads((mixed / "manifest.json").read_text(encoding="utf-8"))
        if sha256(mixed / "mixed_train.jsonl") != mixed_manifest["hashes"]["mixed_train.jsonl"]:
            raise ValueError("source role records changed")
    train_meta = read_cases(base / "train.rows.jsonl")
    val_meta = read_cases(base / "val.rows.jsonl")
    existing = np.load(base / "train.ids.npy", mmap_mode="r")
    codes = np.load(base / "train.wcode.npy", mmap_mode="r")
    if len(train_meta) != len(existing) or existing.shape != codes.shape or existing.shape[1] != 513:
        raise ValueError("base train pack shape mismatch")
    # Recover the exact final-user prompts from the packed training rows.
    existing_prompts = set()
    for ids, row, meta in zip(existing, codes, train_meta):
        for end in meta.get("assistant_end_positions", []):
            start = int(end) - 1
            while start >= 0 and row[start] in (1, 4):
                start -= 1
            if start < int(end) - 1:
                existing_prompts.add(tuple(ids[:start + 1].tolist()))
    holdout_paths = [
        Path("logs/longdialog/resume_20261115/dev_cases.jsonl"),
        Path("logs/longdialog/resume_20261115/natural_dev_qual_v5.jsonl"),
    ]
    holdout = [row for f in holdout_paths for row in read_cases(f)]
    holdout_prompts = {tuple(encode_messages(tok, r["messages"])) for r in holdout}
    evaluation_groups = {r["group_id"] for r in val_meta + holdout}
    records = list(gap_examples() if gaps else authored_examples(mixed))
    new_prompts = [tuple(encode_messages(tok, r["messages"][:-1])) for r in records]
    if len(new_prompts) != len(set(new_prompts)) or set(new_prompts) & (existing_prompts | holdout_prompts):
        raise ValueError("duplicate added prompt")
    if evaluation_groups & {r["group_id"] for r in train_meta + records}:
        raise ValueError("train/evaluation group collision")
    packed = [pack_conversation(r, tok, 512) for r in records]
    if any(p["metadata"]["prefix_truncated"] for p in packed):
        raise ValueError("a role target was truncated")
    for p, r in zip(packed, records):
        full_answer = tok.encode(r["messages"][-1]["content"]) + [tok.eos_id]
        end = p["metadata"]["valid_positions"]
        code = 4 if r["objective"] == "memory" else 1
        if p["ids"][end-len(full_answer):end] != full_answer or any(x != code for x in p["wcode"][end-len(full_answer):end]):
            raise ValueError(f"role answer is missing supervised tokens: {r['id']}")
    output.mkdir(parents=True, exist_ok=False)
    out_codes = np.concatenate((codes, np.asarray([p["wcode"] for p in packed], dtype=codes.dtype)))
    np.save(output / "train.wcode.npy", out_codes)
    np.save(output / "train.ids.npy",
            np.concatenate((existing, np.asarray([p["ids"] for p in packed], dtype=existing.dtype))))
    all_metadata = train_meta + [p["metadata"] for p in packed]
    dump(output / "train.rows.jsonl", all_metadata)
    dump(output / "authored_additions.jsonl", records)
    for file in ("val.ids.npy", "val.wcode.npy", "val.rows.jsonl"):
        shutil.copyfile(base / file, output / file)
    info = {
        "seq_len": 512, "parent_pack": str(base), "kept_original_rows": len(train_meta),
        "added_authored_rows": len(records), "added_authored_groups": len({r["group_id"] for r in records}),
        "natural_train_rows": sum(row["objective"] == "dialogue" and
                                  not row["id"].startswith(("skill-", "binding-", "role-", "event-", "foundation-gap-"))
                                  for row in train_meta),
        "objective_rows": dict(Counter(row["objective"] for row in all_metadata)),
        "supervised_tokens": {k: int(np.count_nonzero(out_codes[:, 1:] == code))
                              for k, code in (("dialogue", 1), ("memory", 4), ("lm", 3))},
        "tokenizer_sha256": sha256(tokenizer_path),
        "frozen_development_sha256": {str(f): sha256(f) for f in holdout_paths},
        "output_sha256": {p.name: sha256(p) for p in sorted(output.iterdir())},
    }
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--mixed", type=Path)
    p.add_argument("--gaps", action="store_true")
    a = p.parse_args()
    if not a.gaps and a.mixed is None:
        p.error("--mixed is required for a role/event continuation pack")
    build(a.base, a.mixed, a.tokenizer, a.output, gaps=a.gaps)
