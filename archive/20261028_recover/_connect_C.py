import os, paramiko
pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root',
            password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmd = ("mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && "
       'grep -qF "$PUB" ~/.ssh/authorized_keys || echo "$PUB" >> ~/.ssh/authorized_keys; echo lines=$(wc -l < ~/.ssh/authorized_keys)').replace('$PUB', pub)
_i,o,e = cli.exec_command(cmd, timeout=60)
print('key install:', o.read().decode().strip(), e.read().decode()[:200])
# quick identity
for c in ("hostname; date -Is; cat /sys/fs/cgroup/cpu.max 2>/dev/null; nproc; free -g | head -2; df -h /root/autodl-tmp | tail -1",
          "ls -la /root/autodl-tmp; echo ---; ls /root/autodl-tmp/RetNet 2>/dev/null | head -40"):
    _i,o,e = cli.exec_command(c, timeout=60); print('---'); print(o.read().decode())
cli.close()
