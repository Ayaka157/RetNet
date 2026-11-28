"""Assemble a small, auditable three-objective packed pilot.

Inputs are already-packed train splits with a common ``seq_len``. The dialogue,
memory, and LM inputs must contain only their corresponding supervised code.
This builder does not select or qualify source conversations; provenance stays
in each input's ``train.rows.jsonl`` sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


OBJECTIVES = (("dialogue", 1), ("memory", 4), ("lm", 3))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"{label} provenance sidecar is required: {path}")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or any(not isinstance(row, dict) or not row.get("group_id") for row in rows):
        raise ValueError(f"{label} sidecar rows must all carry group_id: {path}")
    return rows


def _tokenizer_sha(directory: Path, label: str) -> str:
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{label} tokenizer manifest is required: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = manifest.get("tokenizer_sha256")
    if digest is None and isinstance(manifest.get("tokenizer"), dict):
        digest = manifest["tokenizer"].get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"{label} manifest must record tokenizer SHA256")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError(f"{label} tokenizer SHA256 is not hexadecimal") from exc
    return digest.lower()


def _load_source(directory: Path, name: str, expected_code: int):
    ids_path, codes_path = directory / "train.ids.npy", directory / "train.wcode.npy"
    if not ids_path.is_file() or not codes_path.is_file():
        raise FileNotFoundError(f"{name} source needs train.ids.npy and train.wcode.npy: {directory}")
    ids = np.load(ids_path, mmap_mode="r")
    codes = np.load(codes_path, mmap_mode="r")
    if ids.ndim != 2 or ids.shape != codes.shape or ids.shape[0] == 0:
        raise ValueError(f"{name} source arrays must be nonempty matching 2-D arrays")
    metadata = _read_rows(directory / "train.rows.jsonl", f"{name} train")
    if len(metadata) != len(ids):
        raise ValueError(f"{name} sidecar row count does not match ids")
    picked = []
    for index, row in enumerate(codes):
        targets = set(int(code) for code in np.unique(row[1:]) if code in (1, 3, 4))
        if targets == {expected_code}:
            picked.append(index)
        elif targets:
            raise ValueError(f"{name} row {index} mixes supervised objective codes {sorted(targets)}")
    if not picked:
        raise ValueError(f"{name} source contains no rows supervised with code {expected_code}")
    return ids, codes, metadata, picked, ids_path, codes_path, _tokenizer_sha(directory, name)


def build_pilot(dialogue_dir, memory_dir, lm_dir, output_dir, *, val_dir=None, expected_seq_len=512):
    if val_dir is None:
        raise ValueError("a held-out --val-dir is required; training data is never reused for evaluation")
    output = Path(output_dir)
    input_dirs = [Path(dialogue_dir), Path(memory_dir), Path(lm_dir), Path(val_dir)]
    resolved = [path.resolve() for path in [*input_dirs, output]]
    if len(set(resolved)) != len(resolved):
        raise ValueError("dialogue, memory, LM, validation, and output paths must be distinct")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing nonempty output directory: {output}")
    sources = {}
    for name, code, directory in (("dialogue", 1, dialogue_dir),
                                  ("memory", 4, memory_dir),
                                  ("lm", 3, lm_dir)):
        source = _load_source(Path(directory), name, code)
        if source[0].shape[1] != expected_seq_len + 1:
            raise ValueError(f"{name} row width {source[0].shape[1]} != {expected_seq_len + 1}")
        sources[name] = source
    width = expected_seq_len + 1
    validation = Path(val_dir)
    val_ids_path, val_codes_path = validation / "val.ids.npy", validation / "val.wcode.npy"
    if not val_ids_path.is_file() or not val_codes_path.is_file():
        raise FileNotFoundError(f"validation source needs val.ids.npy and val.wcode.npy: {validation}")
    val_ids, val_codes = np.load(val_ids_path, mmap_mode="r"), np.load(val_codes_path, mmap_mode="r")
    if val_ids.ndim != 2 or val_ids.shape != val_codes.shape or val_ids.shape[1] != width:
        raise ValueError("validation arrays must be matching 2-D arrays with the pilot row width")
    val_metadata = _read_rows(validation / "val.rows.jsonl", "validation")
    if len(val_metadata) != len(val_ids):
        raise ValueError("validation sidecar row count does not match arrays")
    val_tokenizer_sha = _tokenizer_sha(validation, "validation")
    tokenizer_shas = {sources[name][6] for name, _ in OBJECTIVES} | {val_tokenizer_sha}
    if len(tokenizer_shas) != 1:
        raise ValueError("training and validation packs have different tokenizer SHA256 values")
    train_groups = {str(row["group_id"]) for name, _ in OBJECTIVES
                    for row in sources[name][2]}
    val_groups = {str(row["group_id"]) for row in val_metadata}
    overlap = train_groups & val_groups
    if overlap:
        raise ValueError(f"train/validation group leakage ({len(overlap)} shared groups): "
                         f"{sorted(overlap)[:5]}")
    count = sum(len(sources[name][3]) for name, _ in OBJECTIVES)
    max_dtype = max((sources[name][0].dtype for name, _ in OBJECTIVES),
                    key=lambda item: item.itemsize)
    dtype = np.int16 if max_dtype.itemsize <= 2 else np.int32
    output.mkdir(parents=True, exist_ok=True)
    ids_out = np.lib.format.open_memmap(output / "train.ids.npy", mode="w+", dtype=dtype,
                                       shape=(count, width))
    codes_out = np.lib.format.open_memmap(output / "train.wcode.npy", mode="w+", dtype=np.uint8,
                                         shape=(count, width))
    sidecar = (output / "train.rows.jsonl").open("x", encoding="utf-8", newline="\n")
    cursor = 0
    try:
        for name, code in OBJECTIVES:
            ids, codes, metadata, selected, ids_path, codes_path, tokenizer_sha = sources[name]
            ids_digest, codes_digest = sha256(ids_path), sha256(codes_path)
            for index in selected:
                ids_out[cursor] = ids[index]
                codes_out[cursor] = codes[index]
                row_meta = metadata[index] if metadata else {"source_row": index}
                sidecar.write(json.dumps({**row_meta, "objective": name,
                                          "source_pack": str(Path(ids_path).parent),
                                          "tokenizer_sha256": tokenizer_sha,
                                          "source_ids_sha256": ids_digest,
                                          "source_wcode_sha256": codes_digest},
                                         ensure_ascii=False) + "\n")
                cursor += 1
    finally:
        sidecar.close()
        ids_out.flush(); codes_out.flush()
    manifest = {
        "purpose": "bounded short-dialogue pilot input; source quality is not inferred",
        "seq_len": expected_seq_len,
        "rows": count,
        "objective_rows": {name: len(sources[name][3]) for name, _ in OBJECTIVES},
        "supervised_tokens": {name: int(sum((sources[name][1][i, 1:] == code).sum()
                                             for i in sources[name][3]))
                              for name, code in OBJECTIVES},
        "row_policy": "one conversation/packed row; source records and group IDs kept in sidecar",
        "wcode": {"dialogue": 1, "context": 2, "lm": 3, "memory": 4, "pad": 0},
        "tokenizer_sha256": next(iter(tokenizer_shas)),
        "train_group_count": len(train_groups),
        "validation_group_count": len(val_groups),
        "inputs": {name: {"directory": str(Path(directory)),
                          "ids_sha256": sha256(Path(directory) / "train.ids.npy"),
                          "wcode_sha256": sha256(Path(directory) / "train.wcode.npy")}
                   for name, _, directory in (("dialogue", 1, dialogue_dir),
                                              ("memory", 4, memory_dir), ("lm", 3, lm_dir))},
    }
    np.save(output / "val.ids.npy", val_ids)
    np.save(output / "val.wcode.npy", val_codes)
    manifest["validation"] = {"directory": str(validation), "rows": int(val_ids.shape[0]),
                              "ids_sha256": sha256(val_ids_path),
                              "wcode_sha256": sha256(val_codes_path),
                              "provenance": "separate caller-supplied held-out pack"}
    manifest["output_sha256"] = {name: sha256(output / name) for name in
                                 ("train.ids.npy", "train.wcode.npy", "train.rows.jsonl",
                                  "val.ids.npy", "val.wcode.npy")}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dialogue-dir", required=True, help="packed train split, code 1")
    parser.add_argument("--memory-dir", required=True, help="packed train split, code 4")
    parser.add_argument("--lm-dir", required=True, help="packed train split, code 3")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-dir", required=True, help="held-out pack with val.ids.npy/wcode.npy")
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args(argv)
    print(json.dumps(build_pilot(args.dialogue_dir, args.memory_dir, args.lm_dir,
                                  args.output_dir, val_dir=args.val_dir,
                                  expected_seq_len=args.seq_len),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
