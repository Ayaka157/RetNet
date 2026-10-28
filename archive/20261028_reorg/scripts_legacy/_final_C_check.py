import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
for c in ("hostname; date -Is; ls -la /root/autodl-tmp; df -h /root/autodl-tmp | tail -1",
          "ls /root/autodl-tmp/RetNet | head -20; ls /root/autodl-tmp/RetNet/logs/repair_v21_planner"):
    _i,o,e = cli.exec_command(c, timeout=60); print('---'); print(o.read().decode())
cli.close()
