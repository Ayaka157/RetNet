"""Build and measure a paired local event-grounding training comparison."""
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


# Each event has a plausible action for either participant in the same scene.
TRAIN = (
    ("俞佳", "访客", "书市帐篷", "吊灯突然熄灭", "拧亮手电，照向灯旁的开关", "一张折凳正往旁边倒", "伸手扶稳折凳，把凳脚摆回平地"),
    ("陈薇", "看守", "公园亭子", "桌上的纸被风吹起", "按住纸角，挪来一块石子压纸", "杯边渗出水来", "把杯子移开，拿布擦掉桌上的水"),
    ("周一帆", "邻居", "走廊", "门底出现一线亮光", "蹲下来，沿着门缝看光落在哪里", "门外传来两下敲门声", "走到门边问是谁，站在那里等回答"),
    ("常远", "旅客", "候车台", "一把伞从长椅上滑落", "俯身捡起伞，稳稳放回椅面", "远处响起一阵汽笛", "转身朝站台那头望去，辨认声音的方向"),
    ("孟雪", "志愿者", "展厅入口", "墙上的牌子歪了下来", "扶住牌子的边缘，把它摆正", "一团湿泥落在过道中间", "把提醒牌摆在湿泥旁，留出一侧通道"),
    ("吴进", "同行者", "木栈道", "栏杆上的小旗卷成一团", "走到栏杆边，将旗面的折角轻轻展开", "木板接缝突然冒出水花", "往干燥处退了一步，低头查看出水的缝"),
    ("金晨", "管理员", "储藏室", "纸箱盖被里面的东西顶起", "靠近纸箱，掀开箱盖的一角往里看", "货架上一只罐子摇摇欲坠", "用双手托住罐子，将它移到架子里面"),
    ("夏雨", "来宾", "小剧场", "台灯变得忽明忽暗", "停在灯旁，查看插头有没有松动", "幕布底下滚出一颗玻璃珠", "弯腰捡起玻璃珠，举到眼前看了一眼"),
)
DEV = (
    ("杜仁", "值班员", "社区大厅", "桌面上的讲稿被风掀起", "伸手按住讲稿，把夹子夹到纸边", "提壶向外渗水", "把壶移到托盘上，擦干桌面的水"),
    ("毛羽", "常客", "街角咖啡店", "高脚凳向过道倾斜", "扶正高脚凳，将它推到桌边", "门边的铃忽然响起来", "抬头看门口，等待门边再响一声"),
    ("柴蓉", "助教", "手工教室", "一张卡片被吹往桌边", "用手拦住卡片，把它压在本子下面", "顶上的日光灯熄灭了", "打开小台灯，照亮桌面附近"),
    ("乌桐", "送货员", "低矮门厅", "脚边有一枚硬币滚过", "弯腰拦下硬币，把它拾起来", "门缝里漏出蓝色光线", "低头向门缝望去，辨认光从什么方向来"),
    ("井源", "过路人", "临街雨棚", "立在门前的路牌开始倾倒", "两手稳住路牌，把它搬到墙边", "头顶滴下一串水滴", "避开水滴，抬头寻找漏水的位置"),
    ("陈棠", "巡检员", "器材走廊", "架子边的铁盒一点点向外滑", "伸手托住铁盒，把它挪回架子深处", "走廊尽头有人轻轻敲墙", "停下来侧耳听，朝声音传来的方向看去"),
    ("纪苗", "候场者", "排练厅", "幕布边缘遮住地上的引导牌", "拉起幕布边角，让引导牌露出来", "引导灯突然灭了", "停下脚步，拧亮一支手电照向前方"),
    ("白川", "读者", "期刊阅览室", "桌旁一把合起的伞滑到地上", "把伞捡起来，放回桌旁靠墙的位置", "杂志架一侧突然歪斜", "用两手扶住架子，查看底座是否稳固"),
)


def msg(role, text):
    return {"role": role, "content": text}


def scene_rows(scenes, *, heldout):
    split = "dev" if heldout else "train"
    for i, (name, title, place, event_a, action_a, event_b, action_b) in enumerate(scenes):
        family = f"event-{split}-{i}"
        for swap in (0, 1):
            user, actor = (name, title) if not swap else (title, name)
            declaration = (f"这段接力写作由{actor}归你写，{user}由我写。地点在{place}。"
                           if heldout else f"故事在{place}。我演{user}，你演{actor}。")
            history = [msg("user", declaration), msg("assistant", "明白，按这个分工写。")]
            for event, notice, right, wrong in ((0, event_a, action_a, action_b), (1, event_b, action_b, action_a)):
                query = (f"就在这时，{notice}。请接续一小段你负责的角色会怎么做，把我的反应留给我。"
                         if heldout else f"{notice}。续写你负责的角色做的一件事，不要替我行动。")
                yield dict(id=f"{family}-{swap}-{event}", group_id=family, pair=f"{family}-{swap}",
                           actor=actor, other_actor=user, event=event, scene_notice=notice,
                           messages=history + [msg("user", query)],
                           reference=f"{actor}{right}。", distractor=f"{actor}{wrong}。")


def pack_rows(rows, tokenizer):
    packed = [pack_conversation({
        "id": r["id"], "group_id": r["group_id"], "source": "authored-event-binding",
        "objective": "dialogue", "messages": r["messages"] + [msg("assistant", r["reference"])],
    }, tokenizer, 128) for r in rows]
    assert all(not p["metadata"]["prefix_truncated"] for p in packed)
    return {k: np.array([p[k] for p in packed], dtype=np.int16 if k == "ids" else np.uint8)
            for k in ("ids", "wcode")}


def build(source: Path, tokenizer_path: Path, output: Path):
    tok = BPETokenizer.load(tokenizer_path)
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    data = {}
    for k in ("ids", "wcode"):
        path = source / f"train.{k}.npy"
        assert sha256(path) == source_manifest["hashes"][path.name]
        data[k] = np.load(path)
    first = list(scene_rows(TRAIN, heldout=False))
    heldout = list(scene_rows(DEV, heldout=True))
    memory_codes = data["wcode"][64:80]
    assert all(np.count_nonzero(row == 4) for row in memory_codes)
    assert all(np.count_nonzero(row == 3) == 128 for row in data["wcode"][80:, 1:])
    # The common first half includes both events. The second half either
    # repeats event A with another request or balances both events.
    output.mkdir(parents=True, exist_ok=False)
    for arm in ("repeat_event", "vary_event"):
        event_sources = first if arm == "vary_event" else [r for r in first if r["event"] == 0 for _ in range(2)]
        extras = []
        for index, r in enumerate(event_sources):
            query = f"{r['scene_notice']}。只接写你所演人物的下一步，随后停下。"
            if index % 2:
                query = f"你先接一小段。{r['scene_notice']}。只写你扮演的人。"
            extras.append({**r, "id": f"{arm}-{index}", "messages": r["messages"][:-1] + [msg("user", query)]})
        sequences = first + extras
        not_used = list(read_cases(Path("logs/longdialog/resume_20261115/dev_cases.jsonl"))) + heldout
        train_prompts = {tuple(encode_messages(tok, r["messages"])) for r in sequences}
        assert len(train_prompts) == 64
        assert not train_prompts & {tuple(encode_messages(tok, r["messages"])) for r in not_used}
        packed = pack_rows(sequences, tok)
        dest = output / arm
        dest.mkdir()
        for k in ("ids", "wcode"):
            np.save(dest / f"train.{k}.npy", np.concatenate((packed[k], data[k][64:])))
            val = source / f"val.{k}.npy"
            assert sha256(val) == source_manifest["hashes"][val.name]
            shutil.copyfile(val, dest / val.name)
        dump(dest / "training_roles.jsonl", sequences)
    dump(output / "event_dev.jsonl", heldout)
    manifest = {
        "trial": "Same base, 32 shared open rows, 16 complete memory rows and 64 LM rows",
        "repeat_event": dict(Counter(r["event"] for r in first + [r for r in first if not r["event"] for _ in range(2)])),
        "vary_event": dict(Counter(r["event"] for r in first * 2)),
        "heldout_cases": len(heldout), "heldout_event_swap_pairs": len({r["pair"] for r in heldout}),
        "files": {p.relative_to(output).as_posix(): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def dump(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def evaluate(model_dir, cases, tokenizer_path, output, device):
    import torch
    from .eval import load_model
    from .eval_role_choice_trial import greedy

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.40)
    tok = BPETokenizer.load(tokenizer_path)
    model = load_model(model_dir, device, "fp32")
    fingerprint = {"model_sha256": sha256(model_dir / "model.safetensors"),
                   "cases_sha256": sha256(cases), "device": device, "torch": torch.__version__}
    with torch.inference_mode(), output.open("x", encoding="utf-8", buffering=1) as stream:
        for row in read_cases(cases):
            prompt = encode_messages(tok, row["messages"])
            scores = []
            for field in ("reference", "distractor"):
                answer = tok.encode(row[field])
                x = torch.tensor([prompt + answer], device=device)
                logits, _ = model._forward_hidden(x, mode="chunkwise", chunk_size=128, return_state=True)
                logp = logits[0, len(prompt)-1:len(prompt)+len(answer)-1].float().log_softmax(-1)
                scores.append(float(logp.gather(-1, torch.tensor(answer, device=device)[:, None]).mean()))
            response = greedy(model, tok, prompt, device, 56)
            payload = {**row, **fingerprint, "prediction": response, "actor_prefix_exact": response.startswith(row["actor"]),
                       "correct_action_mean_logp": scores[0], "alternate_action_mean_logp": scores[1]}
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    e = commands.add_parser("evaluate")
    for sub in (b, e):
        sub.add_argument("--tokenizer", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
    b.add_argument("--source", type=Path, required=True)
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--cases", type=Path, required=True)
    e.add_argument("--device", choices=("cuda", "cpu"), required=True)
    a = parser.parse_args()
    if a.command == "build":
        build(a.source, a.tokenizer, a.output)
    else:
        evaluate(a.model, a.cases, a.tokenizer, a.output, a.device)
