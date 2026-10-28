#!/usr/bin/env python3
"""Survey the two old AutoDL machines before downloading artefacts.

Usage: python scripts/_survey_remote.py
Passwords are read from REMOTE_A_PASS / REMOTE_B_PASS env vars; output -> JSON on stdout.
"""
import json
import os
import sys

import paramiko

HOSTS = {
    "A": {"host": "connect.westd.seetacloud.com", "port": 10769, "user": "root",
          "pass_env": "REMOTE_A_PASS"},
    "B": {"host": "connect.westb.seetacloud.com", "port": 21071, "user": "root",
          "pass_env": "REMOTE_B_PASS"},
}

CMDS = [
    ("identity", "hostname; date -Is; uname -a; nproc; free -g | head -2; df -h /root/autodl-tmp | tail -1"),
    ("root_tmp", "ls -la /root/autodl-tmp 2>/dev/null | head -40"),
    ("retnet_top", "ls -la /root/autodl-tmp/RetNet 2>/dev/null | head -60"),
    ("checkpoints", "ls -la /root/autodl-tmp/RetNet/checkpoints 2>/dev/null"),
    ("ckpt_sizes", "du -sh --max-depth=2 /root/autodl-tmp/RetNet/checkpoints 2>/dev/null | sort -h | tail -40"),
    ("logs_sizes", "du -sh --max-depth=1 /root/autodl-tmp/RetNet/logs 2>/dev/null | sort -h | tail -20"),
    ("data_sizes", "du -sh --max-depth=1 /root/autodl-tmp/RetNet/data_cache 2>/dev/null | sort -h | tail -30"),
    ("top_sizes", "du -sh --max-depth=1 /root/autodl-tmp/RetNet 2>/dev/null | sort -h | tail -30"),
    ("other_root", "ls -la /root 2>/dev/null | head -40; echo ---; ls -la /root/autodl-tmp/*.tar* /root/*.tar* 2>/dev/null | head"),
    ("large_files", "find /root/autodl-tmp -xdev -type f -size +100M 2>/dev/null | head -60"),
    ("docs_identity", "ls -la /root/autodl-tmp/RetNet/docs/plans 2>/dev/null; "
                      "ls /root/autodl-tmp/RetNet/docs/plans/repair_v21 2>/dev/null | head"),
    ("git", "cd /root/autodl-tmp/RetNet 2>/dev/null && git log --oneline -3 2>/dev/null; "
            "git status --short 2>/dev/null | head -10"),
    ("markers", "ls /root/autodl-tmp/RetNet/logs/repair_v21_planner 2>/dev/null | head -40; "
                "echo ---; ls /root/autodl-tmp/RetNet/logs/longctx 2>/dev/null | head -40"),
]


def main():
    out = {}
    for name, cfg in HOSTS.items():
        pw = os.environ.get(cfg["pass_env"])
        if not pw:
            out[name] = {"error": f"missing env {cfg['pass_env']}"}
            continue
        rec = {"host": cfg["host"], "port": cfg["port"]}
        try:
            cli = paramiko.SSHClient()
            cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            cli.connect(cfg["host"], port=cfg["port"], username=cfg["user"], password=pw,
                        timeout=25, banner_timeout=25, auth_timeout=25)
            for key, cmd in CMDS:
                try:
                    _in, stdout, stderr = cli.exec_command(cmd, timeout=120)
                    rec[key] = stdout.read().decode("utf-8", "replace")
                    err = stderr.read().decode("utf-8", "replace").strip()
                    if err:
                        rec[key + "_err"] = err[:300]
                except Exception as exc:  # noqa: BLE001
                    rec[key] = f"<error {type(exc).__name__}: {exc}>"
            cli.close()
            rec["ok"] = True
        except Exception as exc:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = f"{type(exc).__name__}: {exc}"
        out[name] = rec
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
