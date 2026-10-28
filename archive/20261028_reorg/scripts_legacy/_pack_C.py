import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmd = r'''
cd /root/autodl-tmp/RetNet
tar czf /root/autodl-tmp/_pull_C.tgz \
  --exclude='*.safetensors' --exclude='*.pt' --exclude='*.npy' --exclude='*.parquet' \
  --exclude='*.incomplete' --exclude='*.pth' --exclude='rng_state*' --exclude='scheduler*' \
  docs scripts tasks retnet_hf tests _incoming retnet serve bench logs data_cache checkpoints \
  check_task_config.py play_v2.py run_task.py train.py _gemm_probe.py 2>/dev/null
tar cf /root/autodl-tmp/_val_pack_C.tar -C /root/autodl-tmp/RetNet data_cache/val_pack 2>/dev/null
ls -la /root/autodl-tmp/_pull_C.tgz /root/autodl-tmp/_val_pack_C.tar
md5sum /root/autodl-tmp/_pull_C.tgz /root/autodl-tmp/_val_pack_C.tar
find logs -type f -printf '%s %P\n' | sort > /root/autodl-tmp/C_logs_list.txt
wc -l /root/autodl-tmp/C_logs_list.txt
'''
_i,o,e = cli.exec_command(cmd, timeout=1800)
print(o.read().decode('utf-8','replace'))
print(e.read().decode('utf-8','replace')[:500])
cli.close()
