#!/usr/bin/env python3
"""Build the chat/instruction-following SFT pack for the 2026-11 post-training round.

Motivation (docs/ANALYSIS.md §3): the served model's chat failure is dominated by data composition:
48.4 % of chat_pack_v13 rows are arbitrary continuation windows, 23.7 % of reply tokens are inside
``<think>`` blocks, and replies are long.  This builder:

  1. keeps only **fresh** rows (first token is BOS) from chat_pack_v13, so every source document has a
     real prompt -> reply structure;
  2. splits each fresh row into its individual dialogues, strips ``<think>...</think>`` (and unclosed
     think blocks), and keeps a concise first/answer-first reply (max ~96 reply tokens);
  3. re-encodes each dialogue with varied system prompts (none / concise / teacher) so the model sees
     explicit instruction-following at training time;
  4. packs the resulting samples into 2,049-wide rows (BOS at sample starts, wcode 2 prompt / 1
     reply / 0 pad), with an optional fraction of untouched fresh rows as replay;
  5. writes a meta.json with the exact counts, so the run config and report can cite data surgery.

Usage:
    python scripts/posttrain/build_chat_if.py --limit-rows 200 --out /tmp/chat_if_smoke
    python scripts/posttrain/build_chat_if.py --out data_cache/posttrain/chat_if
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from retnet.chat import encode_dialogue  # noqa: E402
from retnet.tokenizer import BPETokenizer  # noqa: E402

BOS_MARK = "<bos>"
EOS_MARK = "<eos>"
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
THINK_OPEN_RE = re.compile(r"<think>.*$", re.S)
USER_RE = re.compile(r"(?:^|\n)用户：")
ASSIST_RE = re.compile(r"\n助手：")
SYS_RE = re.compile(r"^设定：(.*?)\n", re.S)

CONCISE_SYS = "你是一个说话简短直接的助手：先给结论，控制在一两句话内，不展示推理过程，不列清单。"
TEACHER_SYS = "你是一个耐心的老师：先给出答案，再用一两句话解释关键原因。"
PLAIN_SYS = "你是一个可靠的中文助手，直接回答用户的问题。"

SYSTEMS = [None, CONCISE_SYS, TEACHER_SYS, PLAIN_SYS]
SYSTEM_WEIGHTS = [0.30, 0.40, 0.15, 0.15]
MAX_REPLY_TOKENS = 96
MAX_PROMPT_TOKENS = 1200


def clean_text(s: str) -> str:
    s = s.replace("\u3000", " ").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def strip_think(text: str) -> str:
    text = THINK_RE.sub("", text)
    text = THINK_OPEN_RE.sub("", text)
    # stray markers and common chat-template tokens
    for tok in ("<think>", "</think>", "<|endoftext|>", "<pad>", "<unk>"):
        text = text.replace(tok, "")
    return clean_text(text)


def truncate_reply(text: str, tok: BPETokenizer, max_tokens: int = MAX_REPLY_TOKENS) -> str:
    text = clean_text(text)
    if not text:
        return ""
    ids = tok.encode(text)
    if len(ids) <= max_tokens:
        return text
    # cut at the last sentence end before the token budget, else hard token cut
    cut = text
    while cut:
        ids = tok.encode(cut)
        if len(ids) <= max_tokens:
            return cut.strip()
        best = -1
        for ch in "。！？!?…\n":
            i = cut.rfind(ch, 0, max(1, len(cut) * 3 // 4))
            best = max(best, i)
        if best > 0:
            cut = cut[: best + 1]
        else:
            cut = cut[: max(1, int(len(cut) * 0.85))].rstrip()
    ids = tok.encode(cut)[:max_tokens]
    return tok.decode(ids, skip_special_tokens=True).strip()


def split_dialogues(row_text: str):
    """Return (system, user, assistant) candidates from a decoded fresh row.

    Chat-pack rows can contain several BOS-delimited samples; each sample is one dialogue in the
    simple ``设定：... 用户：... 助手：...`` format.  We only keep the first user/assistant pair of
    each sample; this is the cleanest prompt->reply signal.
    """
    out = []
    for chunk in row_text.split(BOS_MARK):
        chunk = chunk.split(EOS_MARK)[0]
        # drop the marker itself and leading whitespace; a fresh sample with no system prompt then
        # starts exactly with 用户：, which the USER_RE ^ anchor can match.
        chunk = clean_text(chunk.replace(BOS_MARK, ""))
        if "用户：" not in chunk or "助手：" not in chunk:
            continue
        system = None
        m = SYS_RE.match(chunk)
        if m:
            system = clean_text(m.group(1))
            chunk = chunk[m.end():].lstrip()
        m = USER_RE.search(chunk)
        if not m:
            continue
        after_user = chunk[m.end():]
        a = ASSIST_RE.search(after_user)
        if not a:
            continue
        user = clean_text(after_user[: a.start()])
        assistant = clean_text(after_user[a.end():])
        if user and assistant:
            out.append((system, user, assistant))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_cache/chat_pack_v13")
    ap.add_argument("--tokenizer", default="data_cache/chat_pack_v13/bpe_tokenizer.json")
    ap.add_argument("--out", default="data_cache/posttrain/chat_if")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--limit-rows", type=int, default=0, help="debug: only scan N fresh rows")
    ap.add_argument("--max-samples", type=int, default=120_000)
    ap.add_argument("--replay-frac", type=float, default=0.20,
                    help="fraction of packed rows filled with untouched fresh rows (with think masks kept)")
    ap.add_argument("--pack-samples", action="store_true",
                    help="pack multiple samples per 2,049-token row (default: one sample per row, "
                         "so 120k samples = 120k examples and 8k steps at 32 rows/step is ~2 epochs)")
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    tok = BPETokenizer.load(args.tokenizer)
    src = ROOT / args.src
    ids = np.load(src / "train.ids.npy", mmap_mode="r")
    codes = np.load(src / "train.wcode.npy", mmap_mode="r")
    fresh_idx = np.flatnonzero(np.asarray(ids[:, 0]) == tok.bos_id)
    if args.limit_rows:
        fresh_idx = fresh_idx[: args.limit_rows]
    print(f"[chat_if] fresh rows: {len(fresh_idx):,} / {ids.shape[0]:,}", flush=True)

    rng = random.Random(args.seed)
    samples = []            # (ids, codes, source_tag)
    think_reply_tokens = 0
    total_reply_tokens = 0
    skipped = 0
    row_width = args.seq_len + 1

    for n, ridx in enumerate(fresh_idx):
        row = np.asarray(ids[ridx], dtype=np.int16)
        text = tok.decode(row.tolist(), skip_special_tokens=False)
        for system, user, assistant in split_dialogues(text):
            if len(user) < 2 or len(assistant) < 2:
                skipped += 1
                continue
            raw_reply_ids = tok.encode(assistant)
            if not raw_reply_ids:
                skipped += 1
                continue
            total_reply_tokens += len(raw_reply_ids)
            think_reply_tokens += max(0, len(raw_reply_ids) - len(tok.encode(strip_think(assistant))))
            assistant = strip_think(assistant)
            if not assistant:
                skipped += 1
                continue
            assistant = truncate_reply(assistant, tok)
            user_ids = tok.encode(user)
            if len(user_ids) > MAX_PROMPT_TOKENS:
                user_ids = user_ids[:MAX_PROMPT_TOKENS]
                user = tok.decode(user_ids, skip_special_tokens=True)
            # choose a system condition
            sys_text = SYSTEMS[rng.choices(range(len(SYSTEMS)), weights=SYSTEM_WEIGHTS, k=1)[0]]
            try:
                enc_ids, enc_codes = encode_dialogue(tok, [(user, assistant)], system=sys_text,
                                                      max_len=row_width - 1)
            except Exception:
                skipped += 1
                continue
            if len(enc_ids) < 8:
                skipped += 1
                continue
            samples.append((np.asarray(enc_ids, dtype=np.int16),
                            np.asarray(enc_codes, dtype=np.uint8)))
            if len(samples) >= args.max_samples:
                break
        if len(samples) >= args.max_samples:
            break
        if (n + 1) % 5000 == 0:
            print(f"[chat_if] scanned {n+1:,} rows, samples={len(samples):,}", flush=True)

    rng.shuffle(samples)
    print(f"[chat_if] usable samples: {len(samples):,}; skipped={skipped:,}", flush=True)
    if not samples:
        raise SystemExit("no usable samples; check decoding/parsing")

    # ---- pack samples into fixed-width rows ------------------------------------------------
    pack = []
    if args.pack_samples:
        i = 0
        while i < len(samples):
            ids_buf = []
            codes_buf = []
            while i < len(samples) and len(ids_buf) + len(samples[i][0]) <= row_width:
                a, b = samples[i]
                ids_buf.extend(a.tolist())
                codes_buf.extend(b.tolist())
                i += 1
            if not ids_buf:
                i += 1
                continue
            pad = row_width - len(ids_buf)
            if pad:
                ids_buf.extend([0] * pad)
                codes_buf.extend([0] * pad)
            pack.append((np.asarray(ids_buf[:row_width], dtype=np.int16),
                         np.asarray(codes_buf[:row_width], dtype=np.uint8)))
    else:
        for a, b in samples:
            pad = row_width - len(a)
            ids_buf = a.tolist() + [0] * pad
            codes_buf = b.tolist() + [0] * pad
            pack.append((np.asarray(ids_buf[:row_width], dtype=np.int16),
                         np.asarray(codes_buf[:row_width], dtype=np.uint8)))

    # ---- replay rows: untouched fresh rows, but think tokens masked out --------------------
    n_replay = int(len(pack) * args.replay_frac / max(1e-9, 1 - args.replay_frac))
    n_replay = min(n_replay, len(fresh_idx))
    replay_rows = []
    think_masks = 0
    if n_replay:
        for ridx in rng.sample(list(fresh_idx), n_replay):
            row = np.asarray(ids[ridx], dtype=np.int16)
            code = np.asarray(codes[ridx], dtype=np.uint8).copy()
            text = tok.decode(row.tolist(), skip_special_tokens=False)
            # mask tokens inside think blocks by scanning decoded offsets is hard; use token-id
            # markers: encode <think> and </think> and mask between them on the token sequence.
            th = tok.encode("<think>")
            te = tok.encode("</think>")
            positions = []
            j = 0
            while j <= len(row) - len(th):
                if np.array_equal(row[j:j + len(th)], np.asarray(th, dtype=row.dtype)):
                    positions.append(j)
                    j += len(th)
                else:
                    j += 1
            for start in positions:
                end = start
                k = start + len(th)
                while k <= len(row) - len(te):
                    if np.array_equal(row[k:k + len(te)], np.asarray(te, dtype=row.dtype)):
                        end = k + len(te)
                        break
                    k += 1
                if end == start:        # unclosed think: drop to EOS/end
                    end = len(row)
                code[start:end] = 0
                think_masks += 1
            replay_rows.append((row, code))

    all_rows = pack + replay_rows
    rng.shuffle(all_rows)
    out_ids = np.stack([r[0] for r in all_rows])
    out_codes = np.stack([r[1] for r in all_rows])
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.ids.npy", out_ids)
    np.save(out / "train.wcode.npy", out_codes)
    meta = {
        "seq_len": args.seq_len,
        "rows": int(out_ids.shape[0]),
        "samples": len(samples),
        "replay_rows": len(replay_rows),
        "fresh_rows_scanned": int(len(fresh_idx)),
        "skipped_samples": skipped,
        "max_reply_tokens": MAX_REPLY_TOKENS,
        "system_mix": {"none": SYSTEM_WEIGHTS[0], "concise": SYSTEM_WEIGHTS[1],
                       "teacher": SYSTEM_WEIGHTS[2], "plain": SYSTEM_WEIGHTS[3]},
        "reply_tokens_before": int(total_reply_tokens),
        "reply_tokens_inside_think_removed": int(think_reply_tokens),
        "replay_think_spans_masked": int(think_masks),
        "build_cmd": "python scripts/posttrain/build_chat_if.py",
        "source": str(Path(args.src).as_posix()),
        "seed": args.seed,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[chat_if] wrote {out}: rows={out_ids.shape[0]:,} samples={len(samples):,} "
          f"replay={len(replay_rows):,} think_removed={think_reply_tokens:,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
