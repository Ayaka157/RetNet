param(
  [string]$SshAlias = 'autodl2',
  [string]$RemoteRoot = '/root/autodl-tmp/RetNet',
  [string]$OutRoot = 'downloads/posttrain_20261111'
)
$ErrorActionPreference = 'Stop'
$local = 'E:\Workspaces\RetNet'
$out = Join-Path $local $OutRoot
New-Item -ItemType Directory -Force $out | Out-Null
function Log($m) { Write-Output "$(Get-Date -Format o) $m" }

# Final exports + logs; read-only on the remote side.
$items = @(
  'checkpoints/posttrain/chat_main_v211',
  'checkpoints/posttrain/retrieval_gammafreeze',
  'logs/posttrain',
  'tasks/plan_chat_main.json',
  'tasks/plan_retrieval.json'
)
foreach ($rel in $items) {
  Log "download $rel"
  scp -r -o BatchMode=yes -o ServerAliveInterval=30 "$SshAlias`:$RemoteRoot/$rel" (Join-Path $out (Split-Path $rel -Leaf))
  if ($LASTEXITCODE -ne 0) { throw "scp failed for $rel" }
}

$py = 'C:\Tools\Miniconda3\envs\AI\python.exe'
$manifest = @{
  downloaded_at = (Get-Date).ToString('o')
  ssh_alias = $SshAlias
  remote_root = $RemoteRoot
  models = @{}
  gates = @{}
}
foreach ($m in @('chat_main_v211', 'retrieval_gammafreeze')) {
  $dir = Join-Path $out $m
  $f = Join-Path $dir 'model.safetensors'
  if (Test-Path $f) {
    $h = (Get-FileHash $f -Algorithm SHA256).Hash.ToLower()
    $manifest.models[$m] = @{ sha256 = $h; bytes = (Get-Item $f).Length }
    Log "sha256 $m $h"
  } else {
    Log "WARNING: $m has no root model.safetensors"
  }
}
Get-ChildItem $out -Recurse -Filter '*gate*.json' | ForEach-Object {
  $manifest.gates[$_.Name] = (Get-Content $_.FullName -Raw)
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $out 'MANIFEST.json') -Encoding utf8

# Local load check for each downloaded export.
foreach ($m in @('chat_main_v211', 'retrieval_gammafreeze')) {
  $dir = Join-Path $out $m
  if (Test-Path (Join-Path $dir 'model.safetensors')) {
    & $py -X utf8 -c "import sys; sys.path.insert(0, r'$local'); from retnet_hf.modeling_retnet import RetNetForCausalLM; m=RetNetForCausalLM.from_pretrained(r'$dir'); print('LOAD OK $m params', sum(p.numel() for p in m.parameters()))"
    if ($LASTEXITCODE -ne 0) { throw "local load failed for $m" }
  }
}
Log "DOWNLOAD COMPLETE -> $out"
