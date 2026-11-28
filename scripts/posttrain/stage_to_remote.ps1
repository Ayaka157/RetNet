param(
  [string]$SshAlias = 'autodl2',
  [string]$RemoteRoot = '/root/autodl-tmp/RetNet',
  [switch]$SkipModels,
  [switch]$SkipData,
  [switch]$SkipEvalData,
  [switch]$IncludeMathProbe
)
$ErrorActionPreference = 'Stop'
$local = 'E:\Workspaces\RetNet'
$log = Join-Path $local 'logs\analysis\stage_to_gpu.log'
function Log($m) { $line = "$(Get-Date -Format o) $m"; Add-Content -Path $log -Value $line -Encoding utf8; Write-Output $line }

Log "=== staging to $SshAlias`:$RemoteRoot ==="
ssh -o BatchMode=yes -o ConnectTimeout=20 $SshAlias "mkdir -p $RemoteRoot/checkpoints/posttrain $RemoteRoot/data_cache/posttrain $RemoteRoot/logs/posttrain $RemoteRoot/tasks $RemoteRoot/scripts/posttrain"
if ($LASTEXITCODE -ne 0) { throw 'ssh mkdir failed' }

# ---- code/configs: all runtime code needed by training + eval -------------------------
$code = Join-Path $local 'logs\analysis\posttrain_code.tgz'
if (Test-Path $code) { Remove-Item $code -Force }
tar -czf $code -C $local retnet retnet_hf scripts tasks tests bench run_task.py play_v2.py
Log 'upload code bundle'
scp -o BatchMode=yes $code "$SshAlias`:$RemoteRoot/posttrain_code.tgz"
ssh -o BatchMode=yes $SshAlias "cd $RemoteRoot && tar -xzf posttrain_code.tgz && rm posttrain_code.tgz"

# ---- eval assets (small, needed by the gate scripts on the GPU box) ------------------
if (-not $SkipEvalData) {
  $ev = Join-Path $local 'logs\analysis\posttrain_eval_data.tgz'
  if (Test-Path $ev) { Remove-Item $ev -Force }
  $valShards = Get-ChildItem (Join-Path $local 'data_cache\pretrain_v2') -Filter '*_val.npy' | ForEach-Object { 'data_cache/pretrain_v2/' + $_.Name }
  if ($valShards.Count -lt 6) { throw "expected 6 pretrain_v2 *_val.npy shards, found $($valShards.Count)" }
  $evalPaths = @('data_cache/val_pack', 'data_cache/longctx/val_16k_flat',
                 'data_cache/longctx/val_docs', 'data_cache/needle/val_16k',
                 'data_cache/chat_pack_v13/bpe_tokenizer.json') + $valShards
  & tar -czf $ev -C $local @evalPaths
  Log "eval tar includes $($valShards.Count) pretrain val shards"
  Log 'upload eval assets'
  scp -o BatchMode=yes $ev "$SshAlias`:$RemoteRoot/posttrain_eval_data.tgz"
  ssh -o BatchMode=yes $SshAlias "cd $RemoteRoot && tar -xzf posttrain_eval_data.tgz && rm posttrain_eval_data.tgz"
}

# ---- training data ---------------------------------------------------------------
if (-not $SkipData) {
  Log 'upload chat_if_surgical'
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local 'data_cache\posttrain\chat_if_surgical') "$SshAlias`:$RemoteRoot/data_cache/posttrain/"
  Log 'upload needle_answer'
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local 'data_cache\posttrain\needle_answer') "$SshAlias`:$RemoteRoot/data_cache/posttrain/"
  Log 'upload retrieval_replay'
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local 'data_cache\posttrain\retrieval_replay') "$SshAlias`:$RemoteRoot/data_cache/posttrain/"
}

# ---- base checkpoints ------------------------------------------------------------
if (-not $SkipModels) {
  $src = Join-Path $local 'checkpoints\posttrain\base_C1'
  Log 'upload model base_C1'
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 $src "$SshAlias`:$RemoteRoot/checkpoints/posttrain/"
  Log 'upload model C-end'
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local 'checkpoints\retnet_500m_repair_heldout') "$SshAlias`:$RemoteRoot/checkpoints/"
  Log 'upload chat model config/weights'
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local 'checkpoints\retnet_500m_repair_chat') "$SshAlias`:$RemoteRoot/checkpoints/"
}

# ---- optional secondary math probe (only upload if explicitly requested) -------------
if ($IncludeMathProbe) {
  Log 'upload math probe data'
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 (Join-Path $local 'data_cache\posttrain\math_probe') "$SshAlias`:$RemoteRoot/data_cache/posttrain/"
}
Log 'STAGE COMPLETE'
