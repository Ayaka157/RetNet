import os, paramiko
cli = paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect('connect.westd.seetacloud.com', port=24808, username='root', password=os.environ['REMOTE_C_PASS'], timeout=25, banner_timeout=25, auth_timeout=25)
cmds = [
 ("pretrain", "cd /root/autodl-tmp/RetNet && md5sum data_cache/pretrain_v2/manifest.json; ls data_cache/pretrain_v2/*.npy 2>/dev/null | wc -l; du -sb data_cache/pretrain_v2"),
 ("val_pack", "cd /root/autodl-tmp/RetNet && ls -la data_cache/val_pack 2>/dev/null; du -sh data_cache/val_pack 2>/dev/null"),
 ("repair_dirs", "cd /root/autodl-tmp/RetNet && find data_cache/repair_main data_cache/repair_anneal -maxdepth 2 -printf '%y %s %P\\n' 2>/dev/null"),
 ("repair_logs", "cd /root/autodl-tmp/RetNet && cat logs/repair_v21_planner/instance_phase1_evidence.log 2>/dev/null | head -40"),
 ("manifest_full_tail", "cd /root/autodl-tmp/RetNet && tail -5 logs/_dl_manifest_full.tsv; cut -f2 logs/_dl_manifest_full.tsv | sort | uniq -c"),
]
for k,c in cmds:
    _i,o,e = cli.exec_command(c, timeout=600)
    print(f"===== {k} =====")
    print(o.read().decode('utf-8','replace'))
cli.close()
