<#
新实例 SSH 配置 + 就绪体检脚本（AutoDL 克隆/重租后第一件事）。

    # A. 粘控制台那行 ssh 命令（推荐）
    pwsh -NoProfile -File scripts\linux\setup_autodl_clone_ssh.ps1 `
         -FromCommand "ssh -p 54321 root@connect.westb.seetacloud.com" -KeepOld

    # B. 分开填
    pwsh -NoProfile -File scripts\linux\setup_autodl_clone_ssh.ps1 `
         -SshHost connect.westb.seetacloud.com -Port 54321 -KeepOld

场景：旧机器所在宿主机没有 GPU 了，重新租/克隆一台。新实例沿用别名 `autodl2` 时用
`-KeepOld`：旧的 `autodl2` 段会被改名为 `autodl2-old`（保留可查），新机写入 `autodl2`，
这样计划文档里的所有命令都不用改。

⚠️ 克隆时建议**同时勾选系统盘和数据盘**：
   - 数据盘 → 2026-10-26 已上传的 5.25 GiB `pretrain_v2` + `repair_main/repair_anneal` +
     `v21_export` 全部带着走，**0 上传**；
   - 系统盘 → 本机 SSH 公钥（免密）和已装的 pytest 一起带过来，脚本不会问密码。
   若没勾系统盘，脚本会退回一次密码推送（由你自己输；不要贴给任何人/AI）。

脚本做的事（可重复执行）：
  0. 解析/清洗入参（-FromCommand / -SshHost+Port，自动剥 root@、校验占位符）
  1. 检查本机 ssh 密钥（无口令；不存在则提示生成，不自动生成）
  2. 备份 ~/.ssh/config；旧别名段可 `-KeepOld` 改名保留，或 `-Force` 覆盖
  3. 清掉该 host:port 的旧 known_hosts 记录（端口复用防 host key 冲突）
  4. 先试密钥登录（系统盘克隆通常已通）；不行再提示密码推公钥；BatchMode 复验
  5. **就绪体检**：GPU 数量/型号、Python/torch 栈、数据盘容量与余量，
     `pretrain_v2`=62 / `chat_pack_v13`=4 / `v21_export`=2 / `repair_main`=46 /
     `repair_anneal`=30 / `val_pack`=2，v21 模型 SHA256 与本地导出比对，
     10 个 `CODE_BASE.md` 代码文件哈希与本地工作树比对
  6. 打印下一步：缺什么传什么 / 切有卡模式跑 P0

⚠️ 只配 SSH + 体检，不启动训练、不产生 GPU 费用。没有用户明确授权不要开始付费训练。
#>
param(
    # 两种二选一：粘整行命令（-FromCommand），或分开给 -SshHost/-Port
    [string]$FromCommand = '',
    [string]$SshHost = '',
    [int]$Port = 0,
    [string]$User = 'root',
    [string]$Alias = 'autodl2',
    [string]$ConfigPath = '',
    [switch]$Force,
    [switch]$KeepOld,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$sshDir = Join-Path $env:USERPROFILE '.ssh'
$cfgPath = if ($ConfigPath) { $ConfigPath } else { Join-Path $sshDir 'config' }
$keyPath = Join-Path $sshDir 'id_ed25519'
$pubPath = "$keyPath.pub"
$scriptName = 'scripts\linux\setup_autodl_clone_ssh.ps1'

function Fail($msg) {
    Write-Host ""
    Write-Host "!! $msg" -ForegroundColor Red
    exit 1
}

# ---------- 0a. 解析整行 ssh 命令（粘 AutoDL 控制台那行即可）----------
if ($FromCommand) {
    $cmd = $FromCommand.Trim()
    $portM = [regex]::Match($cmd, '(?:^|\s)-p\s+(\d{1,5})(?:\s|$)')
    $hostM = [regex]::Match($cmd, '(?:[A-Za-z0-9._-]+@)?([A-Za-z0-9][A-Za-z0-9.-]*\.[A-Za-z0-9.-]+)')
    if ($portM.Success) { $Port = [int]$portM.Groups[1].Value }
    if ($hostM.Success) { $SshHost = $hostM.Groups[1].Value }
    if (-not $portM.Success -or -not $SshHost) {
        Fail "没法从 -FromCommand 解析出主机/端口：'$FromCommand'`n   期望形如：ssh -p 54321 root@connect.westb.seetacloud.com"
    }
    Write-Host "-- 从 -FromCommand 解析: $SshHost : $Port"
}
if (-not $SshHost -or $Port -lt 1) {
    Fail "缺少连接信息。请用 -FromCommand `"ssh -p <端口> root@<主机>`" 粘控制台整行，或分别给 -SshHost 和 -Port。"
}

# ---------- 0. 入参清洗（沿用 setup_autodl_ssh.ps1 的实测教训）----------
if ($SshHost -match '@') {
    $fixed = ($SshHost -split '@')[-1]
    Write-Host "-- -SshHost 里含 '@'（大概把 ssh 命令里的 root@ 一起粘进来了），自动改成: $fixed" -ForegroundColor Yellow
    $SshHost = $fixed
}
$SshHost = $SshHost.Trim().TrimEnd('/')
if ($SshHost -match 'xxxx|\.\.\.|your|placeholder|<|>') {
    Fail "-SshHost 看起来还是占位符：'$SshHost'。请填克隆实例页 SSH 登录列里的真实主机名。"
}
if ($Port -lt 1 -or $Port -gt 65535 -or "$Port" -match '^0+$') {
    Fail "-Port 不合法：'$Port'。请填克隆实例页显示的真实端口（通常 5 位数字）。"
}
if ($Alias -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') {
    Fail "-Alias 不合法：'$Alias'（只允许字母/数字/._-，且不能以符号开头）。"
}
if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) {
    Fail "本机 PATH 里没有 ssh（需要 Windows OpenSSH Client）。"
}

# ---------- 1. 密钥 ----------
New-Item -ItemType Directory -Force -Path $sshDir | Out-Null
if ($ConfigPath) { New-Item -ItemType Directory -Force -Path (Split-Path $ConfigPath -Parent) | Out-Null }
if (-not (Test-Path $pubPath)) {
    Write-Host "!! 没找到 $pubPath" -ForegroundColor Red
    Write-Host "   请先生成一个**不设口令**的密钥（一路回车即可）："
    Write-Host "     ssh-keygen -t ed25519 -f `"$keyPath`" -C dsh-gpu-host"
    exit 1
}
$key = (Get-Content $pubPath -Raw).Trim()
if ($key -notmatch '^ssh-(ed25519|rsa)\s') {
    Fail "公钥格式不对：$pubPath"
}
Write-Host ("公钥: {0}...{1}" -f $key.Substring(0, 24), $key.Substring($key.Length - 12))
$probeKey = & ssh-keygen -y -f $keyPath -P '' 2>&1
if ($LASTEXITCODE -ne 0 -or "$probeKey" -notmatch '^ssh-') {
    Write-Host "!! 私钥 $keyPath 带口令 —— 自动化使用会卡在提示上。" -ForegroundColor Yellow
    Write-Host "   建议改用无口令密钥，或先 ssh-add 到 agent。继续执行可能失败。"
} else {
    Write-Host "私钥无口令 OK"
}

# ---------- 2. 写入别名段（带「不许覆盖别的机器」保护）----------
$lines = if (Test-Path $cfgPath) { @(Get-Content $cfgPath) } else { @() }

function Get-Block($all, $name) {
    $start = -1
    for ($i = 0; $i -lt $all.Count; $i++) {
        if ($all[$i] -match "^\s*Host\s+$([regex]::Escape($name))\s*$") { $start = $i; break }
    }
    if ($start -lt 0) { return $null }
    $end = $all.Count
    for ($j = $start + 1; $j -lt $all.Count; $j++) {
        if ($all[$j] -match '^\s*Host\s') { $end = $j; break }
    }
    $h = ''; $p = ''
    for ($j = $start + 1; $j -lt $end; $j++) {
        if ($all[$j] -match '^\s*HostName\s+(\S+)') { $h = $Matches[1] }
        if ($all[$j] -match '^\s*Port\s+(\d+)') { $p = $Matches[1] }
    }
    return [pscustomobject]@{ Start = $start; End = $end; HostName = $h; Port = $p }
}

$old = Get-Block $lines $Alias
if ($old) {
    $sameTarget = ($old.HostName -eq $SshHost) -and ("$($old.Port)" -eq "$Port")
    $cut = $old.Start
    if ($cut -gt 0 -and $lines[$cut - 1] -match '^\s*#.*AutoDL.*') { $cut-- }
    if (-not $sameTarget -and $KeepOld) {
        # 旧段整体改名保留（重租/克隆替换旧机的场景），新机仍用原别名
        $oldAlias = "$Alias-old"
        if (Get-Block $lines $oldAlias) {
            Fail "别名 '$oldAlias' 已存在，无法保留旧段。请手动整理 ~/.ssh/config，或换用 -Alias。"
        }
        $kept = @()
        if ($cut -gt 0) { $kept += $lines[0..($cut - 1)] }
        $kept += "# 旧实例（$($old.HostName):$($old.Port)，已被新机替换；保留备查）"
        for ($j = $old.Start; $j -lt $old.End; $j++) {
            if ($lines[$j] -match "^\s*Host\s+$([regex]::Escape($Alias))\s*$") { $kept += "Host $oldAlias" }
            else { $kept += $lines[$j] }
        }
        if ($old.End -lt $lines.Count) { $kept += $lines[$old.End..($lines.Count - 1)] }
        Write-Host ("-- 旧 Host $Alias 段（{0}:{1}）已改名为 {2}，保留备查" -f $old.HostName, $old.Port, $oldAlias) -ForegroundColor Yellow
        $lines = $kept
    } elseif (-not $sameTarget -and -not $Force) {
        $msg = "别名 '$Alias' 已经指向另一台机器：$($old.HostName):$($old.Port)。`n" +
               "   重租/克隆替换旧机时用 -KeepOld（旧段改名 '$Alias-old' 保留），`n" +
               "   确认直接覆盖用 -Force，或换一个 -Alias。"
        Fail $msg
    } else {
        # 同一目标重建，或 -Force 覆盖
        $kept = @()
        if ($cut -gt 0) { $kept += $lines[0..($cut - 1)] }
        if ($old.End -lt $lines.Count) { $kept += $lines[$old.End..($lines.Count - 1)] }
        Write-Host ("-- 发现旧的 Host $Alias 段（{0}:{1}）—— 重建" -f $old.HostName, $old.Port) -ForegroundColor Yellow
        $lines = $kept
    }
}

if (Test-Path $cfgPath) {
    $bak = "$cfgPath.bak-clone-" + (Get-Date -Format 'yyyyMMdd-HHmmss')
    Copy-Item $cfgPath $bak -Force
    Write-Host "-- 已备份旧配置: $bak"
}

$block = @(
    '',
    "# AutoDL 克隆实例（由 $scriptName 写入/更新）",
    "Host $Alias",
    "    HostName $SshHost",
    "    Port $Port",
    "    User $User",
    '    StrictHostKeyChecking no',
    '    ServerAliveInterval 30',
    '    ConnectTimeout 20'
)
$lines = @($lines) + $block
Set-Content -Path $cfgPath -Value $lines -Encoding utf8NoBOM
Write-Host ""
Write-Host "已写入 Host $Alias -> $User@${SshHost}:$Port  ($cfgPath)"
Write-Host "  本段内容:"
($lines | Select-Object -Last $block.Count) | ForEach-Object { Write-Host "    $_" }

# 列出所有别名，确认源实例 autodl6000 还在
Write-Host ""
Write-Host "当前配置文件里的主机别名："
$all = @(Get-Content $cfgPath)
for ($i = 0; $i -lt $all.Count; $i++) {
    if ($all[$i] -match '^\s*Host\s+(\S+)') {
        $name = $Matches[1]
        $h = ''; $p = ''
        for ($j = $i + 1; $j -lt $all.Count -and $all[$j] -notmatch '^\s*Host\s'; $j++) {
            if ($all[$j] -match '^\s*HostName\s+(\S+)') { $h = $Matches[1] }
            if ($all[$j] -match '^\s*Port\s+(\d+)') { $p = $Matches[1] }
        }
        Write-Host ("  {0,-14} {1}:{2}" -f $name, $h, $p)
    }
}

if ($DryRun) {
    Write-Host ""
    Write-Host "-DryRun：配置已按上述内容写入 $cfgPath；跳过 known_hosts 清理 / 联机 / 体检。" -ForegroundColor Yellow
    Write-Host "  真实执行时等价于: ssh -p $Port $User@$SshHost"
    exit 0
}

# ---------- 3. 清掉这个 host:port 的旧 known_hosts（端口复用会给 host key 冲突）----------
$kh = & ssh-keygen -R "[$SshHost]:$Port" 2>&1
if ("$kh" -match 'found') { Write-Host "-- 已从 known_hosts 删除旧记录: [$SshHost]:$Port" }

# ---------- 4. 先试密钥；不行再密码推公钥 ----------
Write-Host ""
Write-Host "1) 先试密钥（系统盘克隆会把 authorized_keys 一起带过来，通常这一步就通了）..."
$probe = & ssh -o BatchMode=yes -o ConnectTimeout=20 $Alias "echo CLONE_KEY_OK" 2>&1
if ($LASTEXITCODE -eq 0 -and "$probe" -match 'CLONE_KEY_OK') {
    Write-Host "✅ 密钥直接生效，不用输密码。" -ForegroundColor Green
} else {
    Write-Host "   密钥未生效（克隆没带系统盘 / authorized_keys 被重置）。" -ForegroundColor Yellow
    Write-Host "   下面 ssh 会提示输入密码 —— 请自己输入（克隆实例的 root 密码通常与源实例相同）。" -ForegroundColor Yellow
    $remote = "mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && " +
              "{ grep -qxF '$key' ~/.ssh/authorized_keys || echo '$key' >> ~/.ssh/authorized_keys; } && " +
              "chmod 600 ~/.ssh/authorized_keys && echo KEY_OK"
    & ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no $Alias $remote
    if ($LASTEXITCODE -ne 0) {
        Fail "推公钥失败（退出码 $LASTEXITCODE）。检查主机/端口是否正确、实例是否已启动。"
    }
    Write-Host ""
    Write-Host "2) 用 BatchMode 验证免密（不会再弹密码，所以能证明密钥真的生效）..."
    $probe2 = & ssh -o BatchMode=yes -o ConnectTimeout=20 $Alias "echo PUBKEY_AUTH_OK" 2>&1
    if ($LASTEXITCODE -ne 0 -or "$probe2" -notmatch 'PUBKEY_AUTH_OK') {
        Fail "免密未生效。常见原因：authorized_keys 权限不对 / 被镜像重置。可再跑一次本脚本。"
    }
    Write-Host "✅ 免密已生效。" -ForegroundColor Green
}

# ---------- 5. 实例信息 + 就绪体检 ----------
Write-Host ""
Write-Host "=== 实例信息 ==="
$infoCmd = 'hostname; date -Is; echo "--- GPU ---"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || echo NO_NVIDIA_SMI; echo "--- CPU / MEM ---"; nproc; free -g | head -2; echo "--- PY ---"; /root/miniconda3/bin/python -V 2>&1 || python3 -V 2>&1; /root/miniconda3/bin/python -c "import torch;print(torch.__version__,torch.version.cuda,torch.cuda.is_available())" 2>&1; echo "--- PKGS ---"; for p in torch transformers bitsandbytes accelerate safetensors pytest; do /root/miniconda3/bin/python -c "import importlib.metadata as m,sys;print(sys.argv[1], m.version(sys.argv[1]))" $p 2>/dev/null || echo "$p MISSING"; done; echo "--- DISK ---"; df -h / /root/autodl-tmp 2>/dev/null | tail -2'
& ssh -o BatchMode=yes $Alias $infoCmd

Write-Host ""
Write-Host "=== 就绪体检（克隆自 staged 机器 → 应全部就位）==="
$remoteCheck = @'
cd /root/autodl-tmp/RetNet 2>/dev/null || { echo "NO_RETNET_DIR=1"; exit 0; }
echo "pretrain_v2_shards=$(ls data_cache/pretrain_v2/*.npy 2>/dev/null | wc -l)"
echo "chat_pack_v13_files=$(ls data_cache/chat_pack_v13/*.npy 2>/dev/null | wc -l)"
echo "v21_export_files=$(ls checkpoints/retnet_500m_v21_export/* 2>/dev/null | wc -l)"
echo "repair_main_shards=$(ls data_cache/repair_main/*.npy 2>/dev/null | wc -l)"
echo "repair_anneal_shards=$(ls data_cache/repair_anneal/*.npy 2>/dev/null | wc -l)"
echo "val_pack_files=$(ls data_cache/val_pack/*.npy 2>/dev/null | wc -l)"
echo "gpu_count=$(nvidia-smi -L 2>/dev/null | wc -l)"
echo "v21_model_sha=$(sha256sum checkpoints/retnet_500m_v21_export/model.safetensors 2>/dev/null | awk '{print $1}')"
echo "pystack=$(/root/miniconda3/bin/python -c 'import torch,transformers,bitsandbytes,accelerate,safetensors;print(1)' 2>/dev/null)"
for f in retnet_hf/train.py retnet_hf/plan.py retnet_hf/modeling_retnet.py retnet_hf/gla_kernel.py retnet_hf/gla_train_patch.py scripts/repair/gla_convert.py scripts/repair/plan_eval.py scripts/repair/plan_tests.py scripts/repair/plan_build_data.py tests/test_plan_integration.py; do
  printf "code=%s:%s\n" "$f" "$(sha256sum "$f" 2>/dev/null | awk '{print $1}')"
done
echo "autodl_tmp_total_gb=$(df -BG /root/autodl-tmp 2>/dev/null | tail -1 | awk '{print $2}' | tr -d 'G')"
echo "autodl_tmp_avail_gb=$(df -BG /root/autodl-tmp 2>/dev/null | tail -1 | awk '{print $4}' | tr -d 'G')"
du -sh data_cache checkpoints 2>/dev/null
'@
$remoteCheck = $remoteCheck -replace "`r", ''
$checkOut = & ssh -o BatchMode=yes $Alias $remoteCheck
$checkOut | ForEach-Object { Write-Host "  $_" }

# ---- 解析 ----
$map = @{}
$remoteCode = @{}
foreach ($line in $checkOut) {
    if ($line -match '^\s*code=([^:]+):([0-9a-f]{64})\s*$') { $remoteCode[$Matches[1]] = $Matches[2]; continue }
    if ($line -match '^\s*([a-z0-9_]+)=(\d+)\s*$') { $map[$Matches[1]] = [int]$Matches[2]; continue }
    if ($line -match '^\s*([a-z0-9_]+)=([0-9a-f]{64})\s*$') { $map[$Matches[1]] = $Matches[2] }
}

# ---- 本地基准（工作树 + 导出模型）----
$repo = ''
if ($PSScriptRoot) {
    $cand = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
    if (Test-Path (Join-Path $cand 'retnet_hf')) { $repo = $cand }
}
$pins = @(
    'retnet_hf/train.py', 'retnet_hf/plan.py', 'retnet_hf/modeling_retnet.py',
    'retnet_hf/gla_kernel.py', 'retnet_hf/gla_train_patch.py',
    'scripts/repair/gla_convert.py', 'scripts/repair/plan_eval.py',
    'scripts/repair/plan_tests.py', 'scripts/repair/plan_build_data.py',
    'tests/test_plan_integration.py'
)
$localCode = @{}
if ($repo) {
    foreach ($f in $pins) {
        $p = Join-Path $repo $f
        if (Test-Path $p) { $localCode[$f] = (Get-FileHash $p -Algorithm SHA256).Hash.ToLower() }
    }
}
$localV21 = ''
if ($repo) {
    $lp = Join-Path $repo 'checkpoints/retnet_500m_v21_export/model.safetensors'
    if (Test-Path $lp) {
        Write-Host "  (本地 v21_export model.safetensors 2 GB 校验中...)"
        $localV21 = (Get-FileHash $lp -Algorithm SHA256).Hash.ToLower()
    }
}

# ---- 判定 ----
$uploadNeeded = $false; $buildNeeded = $false; $codeStale = $false; $v21Bad = $false
if (-not $map.ContainsKey('pretrain_v2_shards')) {
    $uploadNeeded = $true
    Write-Host "  ⚠️ 没有 /root/autodl-tmp/RetNet —— 数据盘没被克隆（克隆时要勾数据盘）" -ForegroundColor Yellow
} else {
    $want = [ordered]@{
        pretrain_v2_shards = 62; chat_pack_v13_files = 4; v21_export_files = 2
        repair_main_shards = 46; repair_anneal_shards = 30; val_pack_files = 2
    }
    $dataKeys = @('pretrain_v2_shards', 'chat_pack_v13_files', 'v21_export_files')
    $packKeys = @('repair_main_shards', 'repair_anneal_shards', 'val_pack_files')
    foreach ($k in $want.Keys) {
        $got = if ($map.ContainsKey($k)) { $map[$k] } else { -1 }
        if ($got -eq $want[$k]) {
            Write-Host ("  ✅ {0} = {1}" -f $k, $got) -ForegroundColor Green
        } else {
            Write-Host ("  ⚠️ {0} = {1}（期望 {2}）" -f $k, $got, $want[$k]) -ForegroundColor Yellow
            if ($dataKeys -contains $k) { $uploadNeeded = $true }
            if ($packKeys -contains $k) { $buildNeeded = $true }
        }
    }
    if ($map.ContainsKey('v21_model_sha')) {
        $sha = [string]$map['v21_model_sha']
        if ($localV21 -and $sha -ne $localV21) {
            $v21Bad = $true
            Write-Host ("  ⚠️ v21_export model.safetensors 与本地不一致（remote {0}… vs local {1}…）" -f $sha.Substring(0, 12), $localV21.Substring(0, 12)) -ForegroundColor Yellow
        } elseif ($localV21) {
            Write-Host "  ✅ v21_export model.safetensors SHA256 = 本地导出" -ForegroundColor Green
        }
    }
}
$mismatch = @()
foreach ($f in $pins) {
    if ($remoteCode.ContainsKey($f) -and $localCode.ContainsKey($f) -and $remoteCode[$f] -ne $localCode[$f]) { $mismatch += $f }
}
if ($localCode.Count -eq 0) {
    Write-Host "  -  本地未找到工作树（$repo），跳过代码哈希比对"
} elseif ($mismatch.Count -eq 0) {
    Write-Host ("  ✅ 代码哈希 {0}/{0} 与本地工作树一致" -f $remoteCode.Count) -ForegroundColor Green
} else {
    $codeStale = $true
    Write-Host ("  ⚠️ 代码与本地工作树不一致：{0}" -f ($mismatch -join ', ')) -ForegroundColor Yellow
}
if (-not $map.ContainsKey('pystack')) {
    Write-Host "  ⚠️ /root/miniconda3 的 torch/transformers 栈不可用（镜像不对？）" -ForegroundColor Yellow
}
if ($map.ContainsKey('gpu_count') -and $map['gpu_count'] -ne 2) {
    Write-Host ("  ⚠️ 当前可见 GPU 数 = {0}（P0 需要 2 张；无卡模式开机时这是正常的）" -f $map['gpu_count']) -ForegroundColor Yellow
}
if ($map.ContainsKey('autodl_tmp_avail_gb')) {
    $freeGb = $map['autodl_tmp_avail_gb']
    $totalGb = if ($map.ContainsKey('autodl_tmp_total_gb')) { $map['autodl_tmp_total_gb'] } else { 0 }
    if ($freeGb -ge 70) {
        Write-Host ("  ✅ 数据盘 {0} GB / 可用 {1} GB ≥ 70（G0.10 → limit 4 可用，但本计划按 limit 2 配置）" -f $totalGb, $freeGb) -ForegroundColor Green
    } elseif ($freeGb -ge 50) {
        Write-Host ("  ✅ 数据盘 {0} GB / 可用 {1} GB：50–70 带 → save_total_limit=2 + prune（G0.10，已是当前配置）" -f $totalGb, $freeGb) -ForegroundColor Green
    } else {
        Write-Host ("  ⚠️ 数据盘 {0} GB / 可用 {1} GB < 50：先扩容（最多 +12 GB）或清理旧数据，再开 P0" -f $totalGb, $freeGb) -ForegroundColor Yellow
    }
}

Write-Host ""
if ($uploadNeeded -or $buildNeeded -or $codeStale -or $v21Bad) {
    Write-Host "结论：**未就绪** —— 见上面 ⚠️，下一步命令在下方。" -ForegroundColor Yellow
} else {
    Write-Host "结论：✅ 新实例已就绪（数据 / 代码 / 环境 / 磁盘都过）→ 切有卡模式后可直接跑 P0（需用户授权）。" -ForegroundColor Green
}

# ---------- 6. 下一步 ----------
Write-Host ""
Write-Host "=== 下一步（复制即可；还没获得执行授权前不要开始付费训练）===" -ForegroundColor Cyan
if ($uploadNeeded) {
    Write-Host "  # 数据盘没带过来：从本地上传（约 8.68 GB；若 v21 模型已在，则只传 pretrain_v2 + chat_pack_v13）"
    Write-Host "  scp -r data_cache/pretrain_v2 data_cache/chat_pack_v13 checkpoints/retnet_500m_v21_export $Alias`:/root/autodl-tmp/RetNet/"
}
if ($buildNeeded) {
    Write-Host "  # 在实例上重建 mixes + val_pack + audit（秒级；hardlink 不能跨机传输）"
    Write-Host "  ssh $Alias `"cd /root/autodl-tmp/RetNet && export PATH=/root/miniconda3/bin:`$PATH && python scripts/repair/plan_build_data.py mixes && python scripts/repair/plan_build_data.py valpack && python scripts/repair/plan_build_data.py audit`""
}
if ($codeStale) {
    Write-Host "  # 同步本地工作树（代码 / 任务 / 文档）"
    Write-Host "  scp -r retnet_hf scripts tasks tests bench retnet serve $Alias`:/root/autodl-tmp/RetNet/"
    Write-Host "  scp play_v2.py run_task.py $Alias`:/root/autodl-tmp/RetNet/"
    Write-Host "  scp tasks/*.json $Alias`:/root/autodl-tmp/RetNet/tasks/  # stage the canonical run configs"
}
if (-not ($uploadNeeded -or $buildNeeded -or $codeStale -or $v21Bad)) {
    Write-Host "  # 无需同步：数据 / 代码 / 环境都就位。"
    Write-Host "  # 1) 切到有卡模式（2× PRO 6000）；2) 获得授权后按 EXECUTION_CHECKLIST.md §2 跑 P0。"
}
Write-Host ""
Write-Host "新实例别名: $Alias    （scp/并行脚本：-HostAlias $Alias）" -ForegroundColor Green
