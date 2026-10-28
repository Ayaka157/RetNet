#!/usr/bin/env python3
"""Build the final download plan (payload from A + ep4) and cross-check hashes."""
import hashlib
import json
import os
import sys

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "archive", "20261028_recover")


def read_sizes(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            continue
        size, rel = line.split(" ", 1)
        out[rel.lstrip("./")] = int(size)
    return out


def read_md5(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or "  " not in line:
            continue
        h, rel = line.split("  ", 1)
        out[rel.lstrip("./")] = h.strip()
    return out


def main():
    sizes = read_sizes(os.path.join(BASE, "remote_A_sizes.txt"))
    a_md5 = read_md5(os.path.join(BASE, "remote_A_md5.txt"))
    b_md5 = read_md5(os.path.join(BASE, "remote_B_md5.txt"))
    print(f"A sizes: {len(sizes)}, A md5: {len(a_md5)}, B md5: {len(b_md5)}")
    missing = [p for p in sizes if p not in a_md5]
    print("paths without A md5:", missing[:5])
    diff = [p for p in a_md5 if p in b_md5 and a_md5[p] != b_md5[p]]
    print("A-vs-B md5 mismatches:", diff[:5])
    no_b = [p for p in sizes if p not in b_md5]
    print("paths not in B md5 list:", no_b)
    total = sum(sizes.values())
    print(f"payload: {len(sizes)} files, {total/1e9:.2f} GB")
    rows = []
    for rel, size in sorted(sizes.items()):
        if rel not in a_md5:
            continue
        rows.append(("/root/autodl-tmp/B_payload/" + rel, "B/" + rel, size, a_md5[rel]))
    rows.append(("/root/autodl-tmp/RetNet/checkpoints/retnet_500m_v15b_ep4/model.safetensors",
                 "A/checkpoints/retnet_500m_v15b_ep4/model.safetensors", 2016755680,
                 "ac38b2d2943db2151dc7c58ebf53a23d"))
    rows.append(("/root/autodl-tmp/RetNet/checkpoints/retnet_500m_v15b_ep4/config.json",
                 "A/checkpoints/retnet_500m_v15b_ep4/config.json", 552,
                 "07037392f31bb7f6c3b6d83859187f40"))
    with open(os.path.join(BASE, "download_plan.tsv"), "w", encoding="utf-8") as fh:
        for remote, local, size, md5 in rows:
            fh.write(f"{remote}\t{local}\t{size}\t{md5}\n")
    print(f"plan written: {len(rows)} files, {sum(r[2] for r in rows)/1e9:.2f} GB")
    json.dump({"verify": {"A_files": len(sizes), "A_md5": len(a_md5), "B_md5": len(b_md5),
                          "md5_mismatch": diff, "missing_A_md5": missing},
               "plan_files": len(rows)},
              open(os.path.join(BASE, "plan_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
