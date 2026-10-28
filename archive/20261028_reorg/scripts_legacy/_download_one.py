#!/usr/bin/env python3
"""Download a list of files from the old machine A (fast one) with parallel scp + md5 verification.

Input: archive/20261028_recover/download_plan_one.tsv  (remote_path<TAB>local_relpath<TAB>size<TAB>md5)
Uses native scp with key auth (BatchMode). Writes archive/20261028_recover/final_manifest.json.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "archive", "20261028_recover")
DEST = os.path.join(BASE, "downloaded")
PLAN = os.path.join(BASE, "download_plan_one.tsv")
MANIFEST = os.path.join(BASE, "final_manifest.json")
LOG = os.path.join(BASE, "download_final.log")
HOST = "root@connect.westd.seetacloud.com"
PORT = "10769"
WORKERS = 1
lock = threading.Lock()


def log(msg: str) -> None:
    with lock:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(job: dict) -> dict:
    remote, rel, size, want = job["remote"], job["local"], job["size"], job["md5"]
    local = os.path.join(DEST, rel)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    rec = {"remote": remote, "local": local, "size": size, "remote_md5": want}
    if os.path.exists(local) and os.path.getsize(local) == size:
        rec["local_md5"] = md5(local)
        rec["status"] = "cached" if rec["local_md5"] == want else "cached_bad"
        if rec["status"] == "ok" or rec["local_md5"] == want:
            log(f"[skip] {rel} (cached, md5 ok)")
            return rec
    t0 = time.time()
    cmd = ["scp", "-P", PORT, "-o", "BatchMode=yes", f"{HOST}:{remote}", local]
    p = subprocess.run(cmd, capture_output=True, text=True)
    rec["seconds"] = round(time.time() - t0, 1)
    if p.returncode != 0 or not os.path.exists(local):
        rec["status"] = "failed"
        rec["error"] = (p.stderr or p.stdout)[-300:]
        log(f"[FAIL] {rel}: {rec['error']}")
        return rec
    rec["local_md5"] = md5(local)
    rec["md5_ok"] = rec["local_md5"] == want
    rec["status"] = "ok" if rec["md5_ok"] else "md5_mismatch"
    mb = os.path.getsize(local) / 1e6
    log(f"[{'ok' if rec['md5_ok'] else 'MD5BAD'}] {rel} {mb:.1f} MB in {rec['seconds']}s "
        f"({mb/max(rec['seconds'],1e-6):.1f} MB/s)")
    return rec


def main():
    jobs = []
    for line in open(PLAN, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        remote, rel, size, want = line.split("\t")
        jobs.append({"remote": remote, "local": rel, "size": int(size), "md5": want})
    total = sum(j["size"] for j in jobs)
    log(f"plan: {len(jobs)} files, {total/1e9:.2f} GB, {WORKERS} workers")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch, j): j for j in jobs}
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    ok = sum(1 for r in results if r["status"] in ("ok", "cached"))
    bad = [r for r in results if r["status"] not in ("ok", "cached")]
    summary = {"total_files": len(jobs), "ok": ok, "bad": len(bad),
               "total_bytes": total, "results": results}
    json.dump(summary, open(MANIFEST, "w"), indent=1)
    log(f"DONE: {ok}/{len(jobs)} ok, {len(bad)} bad")
    for b in bad:
        log(f"  BAD: {b['local']} status={b['status']}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())


