import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmds = [
 ("free", "free -m; echo ---; cat /proc/meminfo | head -8"),
 ("cgroup", "cat /sys/fs/cgroup/memory.current 2>/dev/null; cat /sys/fs/cgroup/memory.max 2>/dev/null; cat /sys/fs/cgroup/memory.stat 2>/dev/null | head -12"),
 ("top", "ps -eo pid,rss,etime,args --sort=-rss | head -18"),
 ("disk", "df -h /root/autodl-tmp / | tail -3; du -sh /root/autodl-tmp/RetNet 2>/dev/null"),
 ("cpu", "cat /proc/loadavg; nproc"),
]
for k,c in cmds:
    _i,o,e = cli.exec_command(c, timeout=120)
    print(f"===== {k} =====")
    print(o.read().decode('utf-8','replace'))
cli.close()
