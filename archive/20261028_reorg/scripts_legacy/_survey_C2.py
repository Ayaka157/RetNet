import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmds = [
 ("sizes", "cd /root/autodl-tmp/RetNet && du -sh docs scripts tasks retnet_hf tests retnet serve bench _incoming data data_cache checkpoints 2>/dev/null"),
 ("repair", "cd /root/autodl-tmp/RetNet && find checkpoints/repair_v21 -maxdepth 3 -printf '%y %s %P\\n' 2>/dev/null; echo ---; ls -la logs/repair_v21_planner/ 2>/dev/null"),
 ("data_cache", "cd /root/autodl-tmp/RetNet && du -sh data_cache/* 2>/dev/null; echo ---; find data_cache -maxdepth 2 -type f -printf '%s %P\\n' 2>/dev/null | head -20"),
 ("data", "cd /root/autodl-tmp/RetNet && ls -la data 2>/dev/null; du -sh data/* 2>/dev/null"),
 ("logs_list", "cd /root/autodl-tmp/RetNet && find logs -type f -printf '%s %P\\n' | sort"),
 ("manifest", "cd /root/autodl-tmp/RetNet && wc -l logs/_dl_manifest.tsv logs/_dl_manifest_full.tsv logs/_prog_manifest.tsv 2>/dev/null; head -3 logs/_dl_manifest_full.tsv"),
 ("chat_md5", "cd /root/autodl-tmp/RetNet && ls -la data_cache/chat_pack_v13/ 2>/dev/null; md5sum data_cache/chat_pack_v13/* 2>/dev/null"),
 ("root_py", "cd /root/autodl-tmp/RetNet && ls -la *.py 2>/dev/null; echo ---; ls -la retnet/ | head"),
]
for k,c in cmds:
    _i,o,e = cli.exec_command(c, timeout=600)
    print(f"===== {k} =====")
    print(o.read().decode('utf-8','replace'))
cli.close()
