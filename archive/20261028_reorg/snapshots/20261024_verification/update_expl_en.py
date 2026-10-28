"""Update the four English doc explanations that the round-3 fixes touch."""
import json
from pathlib import Path

P = Path(r"E:\Workspaces\RetNet\20261024_Submit_pre-audit\code\scripts\doc_i18n\expl_en.json")
d = json.loads(P.read_text(encoding="utf-8"))

d["retnet_hf/data.py::StagePackedDataset.gc_stage"] = {"text": (
    "Deletes stage i's data files and returns the freed byte count. All four safety "
    "constraints are executed in the body, not merely promised by the docstring: only "
    "files registered by this stage are deleted; a directory referenced by another stage "
    "is skipped; a directory registered through protect() as the validation set is "
    "skipped; and the directory must contain meta.json or manifest.json that proves "
    "rebuildability. Four proofs are accepted: rebuild_cmd (the full argv), source_ids, "
    "the legacy producer's sources+text_fields, and - new on 2026-10-24 - the "
    "prepare_pretrain_v2 manifest.json (the real pretrain_v2 has no meta.json at all, so "
    "the old check always freed 0 bytes). The two proofs have different deletion scopes: "
    "meta.json is a directory-level declaration and deletes every file registered by the "
    "stage, while manifest.json only proves the sources it lists, so only shards whose "
    "name starts with a declared <source>_ prefix are deleted through "
    "_manifest_shard_partition; unattributable files are kept and printed, and deletion "
    "is refused when not a single shard is attributable. There is no 'rebuildable within "
    "two hours' time bound."), "refs": ["E13"]}

d["retnet_hf/data.py::_proves_rebuildable"] = {"text": (
    "Decides whether a meta.json / manifest.json is sufficient proof that the data can be "
    "rebuilt (E13): rebuild_cmd or source_ids is accepted directly; the legacy producer's "
    "sources+text_fields is also accepted because the field names and globs are there and "
    "the same recipe can be rerun; since 2026-10-24 the prepare_pretrain_v2 manifest.json "
    "is accepted too, and when shard_names is given **every** shard must match a declared "
    "source prefix. The function deliberately stays strict: partial deletion is done by "
    "_manifest_shard_partition from gc_stage, and this predicate must not be relaxed to "
    "make deletion possible, otherwise a directory with unattributable files would pass "
    "unnoticed. The old implementation accepted only the first two keys while the "
    "production pipeline wrote neither, so GC always refused and the six gc:true stages "
    "of the plan freed 0 bytes; the real pretrain_v2 has only manifest.json."),
    "refs": ["E13"]}

d["retnet_hf/data.py::_manifest_shard_partition"] = {"text": (
    "Splits the shards being deleted into manifest-attributable and unattributable groups "
    "(E13). The prepare_pretrain_v2 manifest proves that the sources it lists (file prefix "
    "<source>_) can be rebuilt, not that the whole directory can: the real "
    "data_cache/pretrain_v2 also contains poetry_zh.npy. The old implementation required "
    "every shard to be attributable and otherwise refused the whole directory, so all 45 "
    "provable shards (4.55 GB) stayed on disk and the plan's gc:true still freed 0. This "
    "helper only partitions and does not change the proof standard: a malformed manifest "
    "returns None; gc_stage deletes only the attributable shards and keeps/prints the "
    "rest; and it still refuses when no shard is attributable. _proves_rebuildable keeps "
    "requiring every shard to be attributable, so the strict predicate is not silently "
    "weakened."), "refs": ["E13"]}

dead = d["retnet_hf/train.py::GradCoverageCallback.dead_stats"]
dead["text"] += (
    " **Known limitation**: the subtraction is by count, not an element-wise intersection "
    "- if a tensor's zero-weight elements and its non-zero-weight-but-unsignalled "
    "elements happen to be disjoint, it can still under-report. An element-wise mask "
    "probe on v21 gave the same 24,768, but a contrived tensor can defeat the count "
    "method; the exact version would need a per-element liveness mask for the whole "
    "model (about 0.5 GB here) and was rejected for the 8 GiB target.")
d["retnet_hf/train.py::GradCoverageCallback.dead_stats"] = dead

P.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
print("updated", P, "entries:", len(d))
