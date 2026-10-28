#!/usr/bin/env python3
"""Download the archived artefacts from the two old AutoDL machines.

Passwords come from REMOTE_A_PASS / REMOTE_B_PASS.  Each machine is handled by its own thread
(one SSH connection per machine).  Files are fetched with SFTP; for evidence we record the remote
ts/size and a local MD5, and compare MD5 when the remote one is computed here.

Outputs: archive/20261028_recover/<machine>/... and pull_manifest.json + pull.log
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import sys
import threading
import time
import traceback

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST_ROOT = os.path.join(ROOT, "archive", "20261028_recover")
LOG_PATH = os.path.join(DEST_ROOT, "pull.log")
MANIFEST_PATH = os.path.join(DEST_ROOT, "pull_manifest.json")
REPO = "/root/autodl-tmp/RetNet"

A = {"host": "connect.westd.seetacloud.com", "port": 10769, "pass_env": "REMOTE_A_PASS"}
B = {"host": "connect.westb.seetacloud.com", "port": 21071, "pass_env": "REMOTE_B_PASS"}

# Common exclusions keep the "bundle" tarballs small (weights/packs/optimizers are pulled separately).
EXCLUDES = ("--exclude=*.safetensors --exclude=*.pt --exclude=*.npy --exclude=*.parquet "
            "--exclude=*.incomplete --exclude=*.safetensors.tmp "
            "--exclude=checkpoints/retnet_500m_v21/parts --exclude=checkpoints/retnet_500m_v21/parts/* "
            "--exclude=ap_parts --exclude=rng_state* --exclude=scheduler* --exclude=*.pth "
            "--exclude=*.bin.metadata")

JOBS = {
    "A": [
        {"kind": "bundle", "name": "A_bundle.tgz",
         "cmd": (f"tar czf /root/autodl-tmp/_pull_A.tgz {EXCLUDES} -C {REPO} "
                 f"docs scripts tasks retnet_hf tests _incoming logs data_cache checkpoints "
                 f"check_task_config.py play_v2.py run_task.py train.py _gemm_probe.py "
                 f"data/hf/ling_coder/meta.json 2>/dev/null; "
                 f"ls -la /root/autodl-tmp/_pull_A.tgz"),
         "remote": "/root/autodl-tmp/_pull_A.tgz"},
        {"kind": "file", "remote": f"{REPO}/checkpoints/retnet_500m_v15b_ep4/model.safetensors",
         "local": "A/checkpoints/retnet_500m_v15b_ep4/model.safetensors", "md5": True},
        {"kind": "file", "remote": f"{REPO}/checkpoints/retnet_500m_v15b_ep4/config.json",
         "local": "A/checkpoints/retnet_500m_v15b_ep4/config.json"},
        {"kind": "file", "remote": f"{REPO}/data/hf/ling_coder/README.md",
         "local": "A/data/hf/ling_coder/README.md", "optional": True},
    ],
    "B": [
        {"kind": "bundle", "name": "B_bundle.tgz",
         "cmd": (f"tar czf /root/autodl-tmp/_pull_B.tgz {EXCLUDES} -C {REPO} "
                 f"docs scripts tasks retnet_hf tests _incoming logs data_cache checkpoints "
                 f"check_task_config.py play_v2.py run_task.py train.py _gemm_probe.py 2>/dev/null; "
                 f"ls -la /root/autodl-tmp/_pull_B.tgz"),
         "remote": "/root/autodl-tmp/_pull_B.tgz"},
        {"kind": "file", "remote": f"{REPO}/checkpoints/retnet_500m_v22_init/model.safetensors",
         "local": "B/checkpoints/retnet_500m_v22_init/model.safetensors", "md5": True},
        {"kind": "file", "remote": f"{REPO}/checkpoints/retnet_500m_v21/checkpoint-159857/model.safetensors",
         "local": "B/checkpoints/retnet_500m_v21/checkpoint-159857/model.safetensors", "md5": True},
        {"kind": "dir", "remote": f"{REPO}/data_cache/hf_pack_ctx16k",
         "local": "B/data_cache/hf_pack_ctx16k"},
        {"kind": "dir", "remote": f"{REPO}/data_cache/ctx16k_val",
         "local": "B/data_cache/ctx16k_val"},
    ],
}

print_lock = threading.Lock()
manifest = {}
manifest_lock = threading.Lock()


def log(msg: str) -> None:
    with print_lock:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def local_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_md5(cli: paramiko.SSHClient, path: str) -> str:
    _in, out, _err = cli.exec_command(f"md5sum {path}", timeout=900)
    line = out.read().decode("utf-8", "replace").strip()
    return line.split()[0] if line else ""


def ensure_local(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def get_file(sftp: paramiko.SFTPClient, remote: str, local: str, cli, want_md5: bool,
             optional: bool = False) -> dict:
    rec = {"remote": remote, "local": local}
    try:
        st = sftp.stat(remote)
    except FileNotFoundError:
        rec["status"] = "missing"
        if not optional:
            log(f"[missing] {remote}")
        return rec
    rec["size"] = st.st_size
    rec["mtime"] = int(st.st_mtime)
    ensure_local(local)
    t0 = time.time()
    last = [0.0]

    def cb(done, total):
        now = time.time()
        if now - last[0] > 20:
            last[0] = now
            mb = done / 1e6
            sp = mb / max(now - t0, 1e-6)
            log(f"  ... {os.path.basename(local)} {mb:.1f}/{total/1e6:.1f} MB ({sp:.1f} MB/s)")

    sftp.get(remote, local, callback=cb, prefetch=False)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["local_md5"] = local_md5(local)
    if want_md5:
        rec["remote_md5"] = remote_md5(cli, remote)
        rec["md5_ok"] = rec["remote_md5"] == rec["local_md5"]
        if not rec["md5_ok"]:
            log(f"[MD5 MISMATCH] {remote} {rec['remote_md5']} != {rec['local_md5']}")
    rec["status"] = "ok"
    log(f"[ok] {os.path.basename(local)} {st.st_size/1e6:.1f} MB in {rec['seconds']}s")
    return rec


def walk_remote(sftp: paramiko.SFTPClient, root: str) -> list[tuple[str, int]]:
    out = []
    stack = [root]
    while stack:
        p = stack.pop()
        for attr in sftp.listdir_attr(p):
            rp = posixpath.join(p, attr.filename)
            if attr.st_mode & 0o040000:
                stack.append(rp)
            else:
                out.append((rp, attr.st_size))
    return out


def run_machine(tag: str, cfg: dict, jobs: list[dict]) -> None:
    pw = os.environ.get(cfg["pass_env"])
    if not pw:
        log(f"[{tag}] missing password env")
        return
    try:
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        cli.connect(cfg["host"], port=cfg["port"], username="root", password=pw,
                    timeout=30, banner_timeout=30, auth_timeout=30)
        sftp = cli.open_sftp()
    except Exception as exc:  # noqa: BLE001
        log(f"[{tag}] CONNECT FAILED {type(exc).__name__}: {exc}")
        return
    for job in jobs:
        try:
            if job["kind"] == "bundle":
                log(f"[{tag}] building bundle {job['name']} ...")
                _in, out, _err = cli.exec_command(job["cmd"], timeout=1800)
                out.read()
                rec = get_file(sftp, job["remote"], os.path.join(DEST_ROOT, tag, "bundles",
                                                                 job["name"]), cli, want_md5=True)
                try:
                    cli.exec_command(f"rm -f {job['remote']}")
                except Exception:  # noqa: BLE001
                    pass
            elif job["kind"] == "file":
                rec = get_file(sftp, job["remote"], os.path.join(DEST_ROOT, tag, job["local"]),
                               cli, want_md5=job.get("md5", False),
                               optional=job.get("optional", False))
            elif job["kind"] == "dir":
                entries = walk_remote(sftp, job["remote"])
                total = sum(s for _p, s in entries)
                log(f"[{tag}] dir {job['remote']}: {len(entries)} files, {total/1e6:.1f} MB")
                rec = {"remote": job["remote"], "files": [], "size": total}
                for rp, size in entries:
                    rel = posixpath.relpath(rp, job["remote"])
                    lp = os.path.join(DEST_ROOT, tag, job["local"], *rel.split("/"))
                    rec["files"].append(get_file(sftp, rp, lp, cli, want_md5=False))
            else:
                continue
            with manifest_lock:
                manifest.setdefault(tag, []).append(rec)
                json.dump(manifest, open(MANIFEST_PATH, "w"), indent=1)
        except Exception as exc:  # noqa: BLE001
            log(f"[{tag}] JOB FAILED {job.get('remote', job.get('name'))}: "
                f"{type(exc).__name__}: {exc}")
            log(traceback.format_exc(limit=3))
    sftp.close()
    cli.close()
    log(f"[{tag}] DONE")


def main():
    os.makedirs(DEST_ROOT, exist_ok=True)
    open(LOG_PATH, "a", encoding="utf-8").close()
    json.dump({}, open(MANIFEST_PATH, "w"))
    threads = []
    for tag, cfg in (("A", A), ("B", B)):
        t = threading.Thread(target=run_machine, args=(tag, cfg, JOBS[tag]), daemon=False)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    log("ALL MACHINES DONE")
    json.dump(manifest, open(MANIFEST_PATH, "w"), indent=1)


if __name__ == "__main__":
    main()

