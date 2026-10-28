import os, paramiko, sys
pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
hosts = [("connect.westd.seetacloud.com", 10769, "REMOTE_A_PASS"),
         ("connect.westb.seetacloud.com", 21071, "REMOTE_B_PASS")]
for host, port, env in hosts:
    cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(host, port=port, username="root", password=os.environ[env], timeout=25, banner_timeout=25)
    cmd = ("mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && "
           "chmod 600 ~/.ssh/authorized_keys && "
           f"grep -qF '{pub}' ~/.ssh/authorized_keys || echo '{pub}' >> ~/.ssh/authorized_keys; "
           "wc -l ~/.ssh/authorized_keys")
    _in, out, err = cli.exec_command(cmd, timeout=60)
    print(host, "->", out.read().decode().strip(), err.read().decode().strip()[:200])
    cli.close()
