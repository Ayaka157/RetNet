import json, os, paramiko
C = dict(host="connect.westd.seetacloud.com", port=24808, pass_env="REMOTE_C_PASS")
CMDS = [
 ("du_top", "du -sh --max-depth=1 /root/autodl-tmp/RetNet 2>/dev/null | sort -h | tail -25"),
 ("ckpt", "ls -la /root/autodl-tmp/RetNet/checkpoints 2>/dev/null; echo ---; du -sh /root/autodl-tmp/RetNet/checkpoints/* 2>/dev/null"),
 ("ckpt_files", "find /root/autodl-tmp/RetNet/checkpoints -maxdepth 2 -type f -printf '%s %P\\n' 2>/dev/null | sort -n | tail -40"),
 ("logs", "du -sh /root/autodl-tmp/RetNet/logs/* 2>/dev/null | sort -h | tail -30; echo ---; find /root/autodl-tmp/RetNet/logs -type f | wc -l; du -sb /root/autodl-tmp/RetNet/logs | cut -f1"),
 ("data_cache", "du -sh --max-depth=1 /root/autodl-tmp/RetNet/data_cache 2>/dev/null | sort -h | tail -30"),
 ("data", "du -sh --max-depth=2 /root/autodl-tmp/RetNet/data 2>/dev/null | sort -h | tail -20"),
 ("docs", "find /root/autodl-tmp/RetNet/docs -maxdepth 2 -type f -printf '%s %P\\n' 2>/dev/null | sort -n | tail -30"),
 ("markers", "ls -la /root/autodl-tmp/RetNet/checkpoints/ 2>/dev/null; echo ---; ls /root/autodl-tmp/RetNet/logs 2>/dev/null | head -40"),
 ("git", "cd /root/autodl-tmp/RetNet && git log --oneline -3 2>/dev/null; git status --short 2>/dev/null | head -10; echo ---; ls serve bench 2>/dev/null"),
 ("md5_models", "cd /root/autodl-tmp/RetNet && md5sum checkpoints/*/model.safetensors 2>/dev/null; md5sum checkpoints/*/*.safetensors 2>/dev/null | head -20"),
 ("root_extra", "ls -la /root; echo ---; ls -la /root/autodl-tmp 2>/dev/null"),
 ("large", "find /root/autodl-tmp -xdev -type f -size +100M 2>/dev/null | head -40"),
 ("df", "df -h /root/autodl-tmp | tail -1; du -sh /root/autodl-tmp/RetNet 2>/dev/null"),
]
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(C["host"], port=C["port"], username="root", password=os.environ[C["pass_env"]], timeout=25, banner_timeout=25, auth_timeout=25)
out = {}
for k, c in CMDS:
    try:
        _i, o, e = cli.exec_command(c, timeout=600)
        out[k] = o.read().decode("utf-8", "replace")
    except Exception as exc:
        out[k] = f"<error {type(exc).__name__}: {exc}>"
cli.close()
print(json.dumps(out, indent=1, ensure_ascii=False))
