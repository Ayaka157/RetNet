"""Prepare matched V4 arms for a short role-binding and repair experiment."""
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


ROLE_SCENES = (
    ("收音师", "剪辑师", "录音棚", "耳机里出现三声短响",
     "把监听音量调低，指向正在跳动的右声道"),
    ("陶艺师", "插画师", "陶坊", "桌沿的一只空杯开始晃动",
     "把软垫推到杯子旁边，低声说：“先听听桌下的动静。”"),
    ("灯光师", "道具师", "黑匣子剧场", "后台的信号灯突然亮起",
     "从帘边探出半个身子，举起一张写着‘信号已收到’的纸条"),
    ("前台接待", "楼层巡检员", "旅馆洗衣房", "墙外传来断断续续的水声",
     "站到窗边仔细辨认声音的方向，轻声说：“像是从排水管传来的。”"),
)
REPAIR_SCENES = (
    ("发货日期", "周三上午", "周五下午", "纸箱外贴黄色胶带", "运输单上该填哪一天？"),
    ("密码箱标签", "P-402", "P-407", "箱子是不锈钢的", "给我一行可直接抄到取件单上的编号。"),
    ("配料用量", "三勺", "两勺", "量勺放在杯子右边", "最后要加多少？"),
    ("交接对象", "周遥", "林知", "文件夹封面是深红色", "那份文件究竟交给哪位？"),
)


def turn(role, content):
    return {"role": role, "content": content}


def authored_records():
    for index, (a, b, scene, event, action) in enumerate(ROLE_SCENES):
        group = f"binding-trial-role-{index}"
        for actor_side in (0, 1):
            user, assistant = (a, b) if actor_side == 0 else (b, a)
            for variant in (0, 1):
                setup = (
                    f"我们写个发生在{scene}的小场景。我演{user}，你演{assistant}，我自己决定我的角色做什么。"
                    if variant == 0 else
                    f"分配一下这段戏：{assistant}归你，{user}归我。舞台是{scene}。我的那一段等我自己来写。"
                )
                query = (
                    f"{event}。写你负责的角色下一刻怎么做，停在我回应之前。"
                    if variant == 0 else
                    f"{event}。镜头先跟着你的角色走一步，下一拍留给我。"
                )
                yield {
                    "id": f"{group}-{actor_side}-{variant}", "group_id": group,
                    "source": "authored-binding-trial", "objective": "dialogue",
                    "skill": "role_boundary",
                    "messages": [
                        turn("user", setup), turn("assistant", "好，我只写我负责的部分。"),
                        turn("user", query), turn("assistant", f"{assistant}{action}。"),
                    ],
                }
    for index, (field, a, b, aside, query) in enumerate(REPAIR_SCENES):
        group = f"binding-trial-repair-{index}"
        for value_side in (0, 1):
            correct, wrong = (a, b) if value_side == 0 else (b, a)
            for variant in (0, 1):
                correction = (
                    f"你记录反了，{field}用{correct}，不用{wrong}。"
                    if variant == 0 else
                    f"把刚写的{wrong}划掉。我确认的是{correct}。"
                )
                messages = [
                    turn("user", f"帮我记下这项：{field}为{correct}。"),
                    turn("assistant", f"记好了，{field}为{wrong}。"),
                    turn("user", correction), turn("assistant", "明白，我来改。"),
                ]
                if variant:
                    messages += [
                        turn("user", f"另外备注一下，{aside}。"),
                        turn("assistant", "好的，另写一条备注。"),
                    ]
                messages += [
                    turn("user", query), turn("assistant", f"刚才写错了，{field}以{correct}为准。"),
                ]
                yield {
                    "id": f"{group}-{value_side}-{variant}", "group_id": group,
                    "source": "authored-binding-trial", "objective": "memory",
                    "skill": "repair", "messages": messages,
                }


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build(base, validation, tokenizer_path, output):
    manifest_path = base / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seq_len = manifest["seq_len"]
    if sha256(tokenizer_path) != manifest["tokenizer_sha256"]:
        raise ValueError("V4 tokenizer hash does not match")
    for name, expected in manifest["output_sha256"].items():
        if sha256(base / name) != expected:
            raise ValueError(f"V4 pack changed: {name}")
    val_metadata = validation / "val.rows.jsonl"
    for name in ("val.ids.npy", "val.wcode.npy"):
        if sha256(base / name) != sha256(validation / name):
            raise ValueError(f"validation does not match V4: {name}")
    ids = np.load(base / "train.ids.npy", mmap_mode="r")
    codes = np.load(base / "train.wcode.npy", mmap_mode="r")
    rows = read_rows(base / "train.rows.jsonl")
    val_groups = {r["group_id"] for r in read_rows(val_metadata)}
    if val_groups & {r["group_id"] for r in rows}:
        raise ValueError("V4 train/validation overlap")
    old = {
        skill: [i for i, row in enumerate(rows) if row["id"].startswith(f"skill-train-{skill}-")]
        for skill in ("role_boundary", "repair")
    }
    if any(len(indices) != 4 for indices in old.values()):
        raise ValueError("unexpected V4 target-row count")
    removed = {i for indices in old.values() for i in indices}
    keep = [i for i in range(len(rows)) if i not in removed]
    records = list(authored_records())
    tokenizer = BPETokenizer.load(tokenizer_path)
    packed = [pack_conversation(r, tokenizer, seq_len) for r in records]
    if any(p["metadata"]["prefix_truncated"] for p in packed):
        raise ValueError("authored row exceeds complete-conversation capacity")
    if val_groups & {r["group_id"] for r in records}:
        raise ValueError("authored group overlaps validation")
    if len({tuple(p["ids"]) for p in packed}) != len(packed):
        raise ValueError("authored examples must be distinct")
    seen = Counter()
    control_indices = []
    for record in records:
        skill = record["skill"]
        control_indices.append(old[skill][seen[skill] % len(old[skill])])
        seen[skill] += 1
    output.mkdir(parents=True, exist_ok=False)
    provenance = output / "authored_train.jsonl"
    provenance.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    summary = {
        "source_manifest_sha256": sha256(manifest_path), "tokenizer_sha256": sha256(tokenizer_path),
        "authored_sha256": sha256(provenance), "replaced_original_rows": len(removed),
        "target_slots_per_arm": dict(seen), "unchanged_rows": len(keep),
        "scope": "Targeted short-context comparison with matched sample slots and unchanged replay. Control reuses only its four original prompts per target skill.",
        "arms": {},
    }
    for name in ("control", "candidate"):
        dest = output / name
        dest.mkdir()
        if name == "control":
            extra_ids, extra_codes = ids[control_indices], codes[control_indices]
            extra_meta = [
                {**rows[i], "id": f"binding-control-slot-{slot}", "original_id": rows[i]["id"]}
                for slot, i in enumerate(control_indices)
            ]
        else:
            extra_ids = np.asarray([p["ids"] for p in packed], dtype=ids.dtype)
            extra_codes = np.asarray([p["wcode"] for p in packed], dtype=codes.dtype)
            extra_meta = [p["metadata"] for p in packed]
        np.save(dest / "train.ids.npy", np.concatenate((ids[keep], extra_ids)))
        np.save(dest / "train.wcode.npy", np.concatenate((codes[keep], extra_codes)))
        metadata = [rows[i] for i in keep] + extra_meta
        (dest / "train.rows.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in metadata), encoding="utf-8"
        )
        for name_in in ("val.ids.npy", "val.wcode.npy"):
            shutil.copyfile(base / name_in, dest / name_in)
        shutil.copyfile(val_metadata, dest / "val.rows.jsonl")
        full_codes = np.concatenate((codes[keep], extra_codes))
        detail = {
            "seq_len": seq_len, "rows": len(metadata), "tokenizer_sha256": manifest["tokenizer_sha256"],
            "objective_rows": dict(Counter(r["objective"] for r in metadata)),
            "supervised_tokens": {kind: int((full_codes[:, 1:] == code).sum())
                                  for kind, code in (("dialogue", 1), ("memory", 4), ("lm", 3))},
            "group_count": len({r["group_id"] for r in metadata}),
            "validation_group_count": len(val_groups),
            "output_sha256": {p.name: sha256(p) for p in sorted(dest.iterdir())},
        }
        (dest / "manifest.json").write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
        summary["arms"][name] = detail
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.base, args.validation, args.tokenizer, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
