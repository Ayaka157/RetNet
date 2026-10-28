import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmd = r'''
cd /root/autodl-tmp/RetNet
for d in docs scripts tasks retnet_hf tests _incoming retnet serve bench logs; do
  n=$(find $d -type f | wc -l)
  echo "REMOTE $d $n"
done
echo "REMOTE checkpoints_cfg $(find checkpoints -maxdepth 2 -type f \( -name '*.json' -o -name '*.bin' \) | wc -l)"
echo "REMOTE data_cache_meta $(find data_cache -maxdepth 2 -type f \( -name '*.json' -o -name '*.tsv' \) | wc -l)"
echo "REMOTE rootpy $(ls *.py 2>/dev/null | wc -l)"
'''
_i,o,e = cli.exec_command(cmd, timeout=600)
print(o.read().decode())
cli.close()
