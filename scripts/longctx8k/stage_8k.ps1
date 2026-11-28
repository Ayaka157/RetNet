param(
  [string]$SshAlias = 'autodl2',
  [string]$RemoteRoot = '/root/autodl-tmp/RetNet'
)
$ErrorActionPreference = 'Stop'
$local = 'E:\Workspaces\RetNet'
function Log($m) { Write-Output "$(Get-Date -Format o) $m" }
Log "=== stage 8k safe route to $SshAlias`:$RemoteRoot ==="
ssh -o BatchMode=yes -o ConnectTimeout=20 $SshAlias "mkdir -p $RemoteRoot/checkpoints/posttrain $RemoteRoot/data_cache/8k $RemoteRoot/data_cache/longctx8k $RemoteRoot/data_cache/posttrain $RemoteRoot/logs/8k $RemoteRoot/tasks $RemoteRoot/scripts"
if ($LASTEXITCODE -ne 0) { throw 'ssh mkdir failed' }

$code = Join-Path $local 'logs\analysis\8k_code.tgz'
if (Test-Path $code) { Remove-Item $code -Force }
tar -czf $code -C $local retnet retnet_hf scripts tasks tests bench run_task.py play_v2.py
scp -o BatchMode=yes $code "$SshAlias`:$RemoteRoot/8k_code.tgz"
ssh -o BatchMode=yes $SshAlias "cd $RemoteRoot && tar -xzf 8k_code.tgz && rm 8k_code.tgz"
Log 'code uploaded'

foreach ($rel in @('checkpoints/posttrain/chat_main_v211_replay','checkpoints/posttrain/base_8k_c1_99975','checkpoints/posttrain/base_8k_c1_gla8')) {
  Log "upload $rel"
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local $rel) "$SshAlias`:$RemoteRoot/$($rel.Split('/')[0..-2] -join '/')/"
}
foreach ($rel in @('data_cache/8k/mix8k','data_cache/longctx8k/val_8k_flat','data_cache/posttrain/chat_replay_repair')) {
  Log "upload $rel"
  $parent = ($rel.Split('/')[0..-2] -join '/')
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local $rel) "$SshAlias`:$RemoteRoot/$parent/"
}
# criterion/eval assets: val_pack and pretrain val shards
$ev = Join-Path $local 'logs\analysis\8k_eval_data.tgz'
if (Test-Path $ev) { Remove-Item $ev -Force }
$vals = Get-ChildItem (Join-Path $local 'data_cache\pretrain_v2') -Filter '*_val.npy' | ForEach-Object { 'data_cache/pretrain_v2/' + $_.Name }
$evalPaths = @('data_cache/val_pack', 'data_cache/longctx/val_docs', 'data_cache/chat_pack_v13/bpe_tokenizer.json') + $vals
& tar -czf $ev -C $local @evalPaths
scp -o BatchMode=yes $ev "$SshAlias`:$RemoteRoot/8k_eval_data.tgz"
ssh -o BatchMode=yes $SshAlias "cd $RemoteRoot && tar -xzf 8k_eval_data.tgz && rm 8k_eval_data.tgz"
Log '8K STAGE COMPLETE'
