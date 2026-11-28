"""Acquire bounded, provenance-pinned WildChat candidates; no quality claim.

Reads only content/roles and selection metadata from parquet row groups. Public
user/network metadata is neither projected nor copied. Selected conversations
still require content review before they can enter a training release.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

from retnet.chat import turn_prefix


REPO = "allenai/WildChat-4.8M"
COLUMNS = ["conversation_hash", "language", "model", "turn", "toxic", "redacted",
           "conversation.list.element.content", "conversation.list.element.role"]


def select_candidate(row, tokenizer, *, min_turns=4, min_tokens=4096,
                     max_tokens=32768, max_message_share=0.4):
    """Return (normalized candidate or None, machine-readable selection reason)."""
    if row.get("toxic") or row.get("redacted"):
        return None, "source_flagged"
    messages = []
    for message in row.get("conversation", []):
        role, content = message.get("role"), message.get("content")
        if not isinstance(content, str) or not content.strip():
            return None, "empty_or_nontext_message"
        messages.append({"role": role, "content": content})
    if not messages or [m["role"] for m in messages] != ["user", "assistant"] * (len(messages) // 2):
        return None, "incomplete_or_invalid_roles"
    if len(messages) // 2 < min_turns:
        return None, "too_few_turns"
    if sum(len(m["content"]) for m in messages) > 250000:
        return None, "oversize_text"
    content_lengths = [len(t) for t in tokenizer.encode_batch([m["content"] for m in messages])]
    largest = max(content_lengths) / max(sum(content_lengths), 1)
    if largest > max_message_share:
        return None, "single_message_dominated"
    chunks = [turn_prefix(m["content"], first=i == 0) if m["role"] == "user" else m["content"]
              for i, m in enumerate(messages)]
    token_count = 2 + sum(len(t) for t in tokenizer.encode_batch(chunks))
    if token_count < min_tokens:
        return None, "too_short"
    if token_count > max_tokens:
        return None, "too_long"
    canonical = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    first_turn = json.dumps(messages[:2], ensure_ascii=False, separators=(",", ":"))
    ident = hashlib.sha256(canonical.encode()).hexdigest()
    parent = hashlib.sha256(first_turn.encode()).hexdigest()
    assistant_text = "\n".join(m["content"] for m in messages if m["role"] == "assistant")
    flags = []
    if "```" in assistant_text:
        flags.append("contains_code")
    if re.search(r"我是\s*(?:ChatGPT|DeepSeek)|as an ai language model", assistant_text, flags=re.I):
        flags.append("model_identity_text")
    return {
        "id": "wildchat:" + ident,
        "group_id": "wildchat-first-turn:" + parent,
        "source": REPO,
        "objective": "dialogue",
        "messages": messages,
        "language": row.get("language"),
        "source_model": row.get("model"),
        "source_conversation_hash": row.get("conversation_hash"),
        "token_count": token_count,
        "assistant_turns": len(messages) // 2,
        "largest_message_share": largest,
        "qa_flags": flags,
        "qualification": "unreviewed_candidate",
    }, "accepted_candidate"


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Pinned source commit, never a moving branch")
    parser.add_argument("--files", required=True, help="Comma-separated parquet file indices")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer", default="data_cache/chat_pack_v13/bpe_tokenizer.json")
    parser.add_argument("--languages", default="Chinese,English")
    parser.add_argument("--min-turns", type=int, default=4)
    parser.add_argument("--min-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--max-source-bytes", type=int, default=512 * 1024 * 1024)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("revision must be a full commit hash")
    if args.min_turns < 1 or args.min_tokens < 1 or args.max_tokens < args.min_tokens:
        parser.error("invalid selection bounds")
    selected = sorted({int(v) for v in args.files.split(",")})
    files = fetch_json(f"https://huggingface.co/api/datasets/{REPO}/tree/{args.revision}/data?recursive=false&expand=false")
    by_name = {f["path"]: f for f in files if f.get("type") == "file"}
    chosen = [by_name[f"data/train-{i:05d}-of-00086.parquet"] for i in selected]
    source_bound = sum(f["size"] for f in chosen)
    if source_bound > args.max_source_bytes:
        parser.error("selected source file sizes exceed transfer bound")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing nonempty candidate directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    from retnet.tokenizer import BPETokenizer
    import fsspec
    import pyarrow.parquet as pq
    tok = BPETokenizer.load(args.tokenizer)
    allowed = set(args.languages.split(","))
    counts = Counter()
    accepted = Counter()
    by_length = Counter()
    seen = set()
    start = time.time()
    manifest = {"repo": REPO, "revision": args.revision,
                "tokenizer_sha256": hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest(),
                "selection": vars(args), "files": [{"path": f["path"], "size": f["size"]} for f in chosen],
                "source_file_size_upper_bound": source_bound,
                "projection": COLUMNS, "qualification": "unreviewed_candidate", "complete": False}
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for file_info in chosen:
        path = file_info["path"]
        output_path = out / (Path(path).stem + ".jsonl")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{args.revision}/{path}"
        with output_path.open("w", encoding="utf-8") as sink, fsspec.open(url, "rb", block_size=262144) as handle:
            parquet = pq.ParquetFile(handle)
            for group in range(parquet.num_row_groups):
                metadata = parquet.read_row_group(group, columns=["language", "turn", "toxic", "redacted"]).to_pylist()
                eligible = [i for i, row in enumerate(metadata) if row["language"] in allowed and row["turn"] >= args.min_turns
                            and not row["toxic"] and not row["redacted"]]
                counts["source_rows"] += len(metadata)
                if not eligible:
                    continue
                rows = parquet.read_row_group(group, columns=COLUMNS).take(eligible).to_pylist()
                for i, row in zip(eligible, rows):
                    record, reason = select_candidate(row, tok, min_turns=args.min_turns,
                                                       min_tokens=args.min_tokens, max_tokens=args.max_tokens)
                    counts[reason] += 1
                    if record is None:
                        continue
                    if record["id"] in seen:
                        counts["exact_duplicates"] += 1
                        continue
                    seen.add(record["id"])
                    record["provenance"] = {"repo": REPO, "revision": args.revision,
                                            "path": path, "row_group": group, "index_in_group": i}
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    accepted[record["language"]] += 1
                    by_length["16k+" if record["token_count"] >= 16384 else "8k+" if record["token_count"] >= 8192 else "4k+"] += 1
                sink.flush()
                print(json.dumps({"file": path, "row_group": group, "counts": dict(counts), "accepted_languages": dict(accepted)}, ensure_ascii=False), flush=True)
    manifest.update({"complete": True, "seconds": time.time() - start, "counts": dict(counts),
                     "accepted_languages": dict(accepted), "accepted_length_buckets": dict(by_length),
                     "distinct_complete_conversations": len(seen)})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
