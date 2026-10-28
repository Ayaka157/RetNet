import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
c = r'''
echo "memory.current=$(cat /sys/fs/cgroup/memory.current)"
echo "memory.max=$(cat /sys/fs/cgroup/memory.max)"
awk '/^anon /{printf "anon_mb=%.0f\n", $2/1048576} /^file /{printf "file_cache_mb=%.0f\n", $2/1048576}' /sys/fs/cgroup/memory.stat
free -m | head -2
ps -eo rss,args --sort=-rss | head -12
'''
_i,o,e = cli.exec_command(c, timeout=120)
print(o.read().decode())
cli.close()
