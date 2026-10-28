import os, paramiko
pub = os.environ["B_PUB"].strip()
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=10769, username='root',
            password=os.environ['REMOTE_A_PASS'], timeout=25, auth_timeout=25, banner_timeout=25)
cmd = ('mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && '
       'chmod 600 ~/.ssh/authorized_keys && '
       'grep -qF "$B_PUB_LINE" ~/.ssh/authorized_keys || echo "$B_PUB_LINE" >> ~/.ssh/authorized_keys; '
       'echo lines=$(wc -l < ~/.ssh/authorized_keys)')
cmd = cmd.replace('$B_PUB_LINE', pub)
_i, o, e = cli.exec_command(cmd, timeout=60)
print('A:', o.read().decode().strip(), e.read().decode()[:200])
cli.close()
