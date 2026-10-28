import os, paramiko
pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmd = r'''
rm -f /root/autodl-tmp/_pull_C.tgz /root/autodl-tmp/_val_pack_C.tar /root/autodl-tmp/C_logs_list.txt
grep -v -F 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIM4O' /root/.ssh/authorized_keys > /tmp/ak.clean 2>/dev/null || true
mv /tmp/ak.clean /root/.ssh/authorized_keys 2>/dev/null || true
chmod 600 /root/.ssh/authorized_keys 2>/dev/null || true
wc -l /root/.ssh/authorized_keys 2>/dev/null || true
df -h /root/autodl-tmp | tail -1
'''
_i,o,e = cli.exec_command(cmd, timeout=120)
print(o.read().decode(), e.read().decode()[:200])
cli.close()
