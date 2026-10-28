#!/usr/bin/env python3
"""Second-pass inventory: sizes, file lists, hashes for the artefacts we may download."""
import hashlib
import json
import os
import sys

import paramiko

HOSTS = {
    "A": {"host": "connect.westd.seetacloud.com", "port": 10769, "pass_env": "REMOTE_A_PASS"},
    "B": {"host": "connect.westb.seetacloud.com", "port": 21071, "pass_env": "REMOTE_B_PASS"},
}

CMDS = [
    ("du_ckpt", "du -sh /root/autodl-tmp/RetNet/checkpoints/* 2>/dev/null"),
    ("du_logs", "du -sh /root/autodl-tmp/RetNet/logs/* 2>/dev/null | sort -h | tail -30"),
    ("du_data", "du -sh /root/autodl-tmp/RetNet/data_cache/* 2>/dev/null | sort -h | tail -40"),
    ("du_other", "du -sh /root/autodl-tmp/RetNet/{docs,scripts,tasks,retnet_hf,tests,data} "
                 "/root/autodl-tmp/RetNet/_incoming /root/autodl-tmp/RetNet/_push 2>/dev/null"),
    ("ckpt_files", "find /root/autodl-tmp/RetNet/checkpoints -maxdepth 2 -type f "
                   "-printf '%s %p\\n' 2>/dev/null | sort -n | tail -60"),
    ("log_files", "find /root/autodl-tmp/RetNet/logs -maxdepth 2 -type f "
                  "-printf '%s %p\\n' 2>/dev/null | sort -n | tail -80"),
    ("data_meta", "find /root/autodl-tmp/RetNet/data_cache -maxdepth 2 "
                  "\\( -name '*.json' -o -name 'MANIFEST*' -o -name '*.txt' \\) "
                  "-printf '%s %p\\n' 2>/dev/null | head -80"),
    ("docs_files", "find /root/autodl-tmp/RetNet/docs -maxdepth 2 -type f "
                   "-printf '%s %p\\n' 2>/dev/null | sort -n | tail -40"),
    ("poetry", "ls -la /root/autodl-tmp/RetNet/_incoming /root/autodl-tmp/RetNet/_push "
               "/root/autodl-tmp/RetNet/checkpoints/retnet_500m_v21/parts 2>/dev/null | head -40"),
    ("md5_models", "cd /root/autodl-tmp/RetNet && md5sum "
                   "checkpoints/retnet_500m_v21/model.safetensors "
                   "checkpoints/retnet_500m_v21/checkpoint-159857/model.safetensors "
                   "checkpoints/retnet_500m_v22_init/model.safetensors "
                   "checkpoints/retnet_500m_v15b_ep3/model.safetensors "
                   "checkpoints/retnet_500m_v15b_ep4/model.safetensors "
                   "checkpoints/retnet_500m_v15b/model.safetensors 2>/dev/null"),
    ("md5_code", "cd /root/autodl-tmp/RetNet && md5sum train.py run_task.py play_v2.py "
                 "retnet_hf/*.py 2>/dev/null | head -30"),
    ("df", "df -h /root/autodl-tmp | tail -1; echo ---; du -sh /root/autodl-tmp/RetNet 2>/dev/null"),
]


def main():
    out = {}
    for name, cfg in HOSTS.items():
        pw = os.environ.get(cfg["pass_env"])
        rec = {"host": cfg["host"], "port": cfg["port"]}
        if not pw:
            rec["error"] = f"missing {cfg['pass_env']}"
            out[name] = rec
            continue
        try:
            cli = paramiko.SSHClient()
            cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            cli.connect(cfg["host"], port=cfg["port"], username="root", password=pw,
                        timeout=25, banner_timeout=25, auth_timeout=25)
            for key, cmd in CMDS:
                try:
                    _in, stdout, stderr = cli.exec_command(cmd, timeout=600)
                    rec[key] = stdout.read().decode("utf-8", "replace")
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
