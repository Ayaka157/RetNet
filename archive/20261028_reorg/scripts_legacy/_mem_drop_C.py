import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmds = [
 ("before", "cat /sys/fs/cgroup/memory.current; awk '/^file /{print \"file_cache\", $2/1024/1024 \" MB\"} /^anon /{print \"anon\", $2/1024/1024 \" MB\"}' /sys/fs/cgroup/memory.stat"),
 ("drop", "sync; echo 3 > /proc/sys/vm/drop_caches 2>&1; echo drop_exit=$?"),
 ("after", "sleep 2; cat /sys/fs/cgroup/memory.current; awk '/^file /{print \"file_cache\", $2/1024/1024 \" MB\"} /^anon /{print \"anon\", $2/1024/1024 \" MB\"}' /sys/fs/cgroup/memory.stat"),
]
for k,c in cmds:
    _i,o,e = cli.exec_command(c, timeout=120)
    print(f"--- {k} ---"); print(o.read().decode(), e.read().decode()[:200])
cli.close()
