#requires -Version 7.0
<#
.SYNOPSIS
Configure local SSH access after cloning or replacing a remote GPU instance.
.DESCRIPTION
Run on the local Windows workstation after the provider has created the clone.
Backs up config and preserves unrelated entries. -KeepOld retains the old endpoint
under a unique alias. -DryRun writes nothing and never connects.
-SkipConnection writes config without connecting. -InstallPublicKey optionally
installs the public key through an interactive password login.
-GenerateKey creates a missing Ed25519 key without a passphrase for automated
SSH access. Existing private/public keys are never overwritten.
Does not clone disks, transfer project files, install software, start/stop an
instance, run tests, import torch or launch training.
.EXAMPLE
pwsh -NoProfile -File scripts\setup_autodl_clone_ssh.ps1 -FromCommand "ssh -p 54321 root@connect.example.com" -KeepOld -DryRun
.EXAMPLE
pwsh -NoProfile -File scripts\setup_autodl_clone_ssh.ps1 -FromCommand "ssh -p 54321 root@connect.example.com" -KeepOld
#>
[CmdletBinding()]
param(
    [string]$FromCommand = '',
    [string]$SshHost = '',
    [int]$Port = 0,
    [string]$User = 'root',
    [string]$Alias = 'autodl2',
    [string]$ConfigPath = '',
    [string]$IdentityFile = '',
    [switch]$Force,
    [switch]$KeepOld,
    [switch]$DryRun,
    [switch]$SkipConnection,
    [switch]$InstallPublicKey,
    [switch]$GenerateKey
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
function Fail([string]$Message) { throw $Message }

# Parse supported arguments as data. Never execute the pasted command.
if ($FromCommand) {
    if ($SshHost -or $Port) { Fail 'Use -FromCommand or -SshHost/-Port, not both.' }
    if ($FromCommand -match '[\r\n]') { Fail 'Paste one SSH command only.' }
    $parts = @([regex]::Matches($FromCommand.Trim(), '"[^"]*"|''[^'']*''|\S+') |
        ForEach-Object { $_.Value.Trim('"').Trim("'") })
    if ($parts.Count -lt 2 -or $parts[0] -notmatch '^(?i:ssh(?:\.exe)?)$') {
        Fail 'Expected: ssh -p 54321 root@hostname'
    }
    $target = ''
    $Port = 22
    for ($i = 1; $i -lt $parts.Count; $i++) {
        $part = $parts[$i]
        if ($part -in @('-p', '-l', '-i')) {
            if (++$i -ge $parts.Count) { Fail "Missing value for $part" }
            switch ($part) {
                '-p' { $Port = [int]$parts[$i] }
                '-l' { $User = $parts[$i] }
                '-i' {
                    if ($IdentityFile) { Fail 'Specify the identity only once.' }
                    $IdentityFile = $parts[$i]
                }
            }
        } elseif ($part -match '^-p(\d+)$') {
            $Port = [int]$Matches[1]
        } elseif ($part.StartsWith('-') -or $target) {
            Fail "Unsupported SSH argument: $part. Use -SshHost/-Port for other formats."
        } else {
            $target = $part
        }
    }
    $SshHost = $target
}
if ($SshHost -match '^([^@]+)@(.+)$') {
    $User = $Matches[1]
    $SshHost = $Matches[2]
}
$SshHost = $SshHost.Trim()
if ($SshHost.StartsWith('[') -and $SshHost.EndsWith(']')) {
    $SshHost = $SshHost.Substring(1, $SshHost.Length - 2)
}
if ($SshHost -notmatch '^[A-Za-z0-9][A-Za-z0-9.:-]*$' -or $SshHost.Contains('..')) {
    Fail 'Provide the real hostname/IP from the new instance SSH command.'
}
if (-not $Port -and -not $FromCommand -and -not $PSBoundParameters.ContainsKey('Port')) { $Port = 22 }
if ($Port -lt 1 -or $Port -gt 65535) { Fail 'Port must be between 1 and 65535.' }
if ($User -notmatch '^[A-Za-z_][A-Za-z0-9_.-]*$') { Fail 'Invalid SSH user.' }
if ($Alias -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*$') { Fail 'Invalid SSH alias.' }
if ($Force -and $KeepOld) { Fail 'Choose -KeepOld or -Force, not both.' }
if ($InstallPublicKey -and $SkipConnection) { Fail '-InstallPublicKey requires a connection.' }
if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) { Fail 'Windows OpenSSH Client is required.' }

$sshDir = Join-Path $env:USERPROFILE '.ssh'
$cfgPath = [IO.Path]::GetFullPath($(if ($ConfigPath) { $ConfigPath } else { Join-Path $sshDir 'config' }))
if (-not $IdentityFile) { $IdentityFile = Join-Path $sshDir 'id_ed25519' }
$keyPath = [IO.Path]::GetFullPath($IdentityFile)
foreach ($path in @($cfgPath, $keyPath)) {
    if ($path -match '["\r\n%]') { Fail 'SSH paths must not contain quotes, newlines or percent escapes.' }
}
if ([string]::Equals($cfgPath, $keyPath, [StringComparison]::OrdinalIgnoreCase) -or
    [string]::Equals($cfgPath, "$keyPath.pub", [StringComparison]::OrdinalIgnoreCase)) {
    Fail 'ConfigPath must not point to the private or public key.'
}
if (-not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    if (-not $DryRun -and -not $GenerateKey) {
        Fail "Private key missing: $keyPath. Add -GenerateKey to create it, or select an existing key with -IdentityFile."
    }
    if ($GenerateKey -and (Test-Path -LiteralPath "$keyPath.pub")) {
        Fail "Public key already exists without its private key: $keyPath.pub. Recover the private key or choose another -IdentityFile."
    }
    if ($GenerateKey -and -not (Get-Command ssh-keygen -ErrorAction SilentlyContinue)) {
        Fail 'ssh-keygen is required to generate a key.'
    }
}

$lines = @(if (Test-Path -LiteralPath $cfgPath -PathType Leaf) { Get-Content -LiteralPath $cfgPath })
function Find-AliasBlock($AllLines, [string]$Name) {
    $found = $null
    for ($i = 0; $i -lt $AllLines.Count; $i++) {
        if ($AllLines[$i] -notmatch '^\s*Host(?:\s*=\s*|\s+)(.+)$') { continue }
        $names = @(($Matches[1] -replace '\s+#.*$', '').Trim() -split '\s+')
        if ($names -notcontains $Name) { continue }
        if ($names.Count -ne 1 -or $found) {
            Fail "Alias '$Name' occurs in a shared or repeated Host block. Choose a new -Alias."
        }
        $end = $AllLines.Count
        for ($j = $i + 1; $j -lt $AllLines.Count; $j++) {
            if ($AllLines[$j] -match '^\s*(?:Host|Match)(?:\s|=)') { $end = $j; break }
        }
        $hostName = ''; $hostPort = '22'; $hostUser = ''
        for ($j = $i + 1; $j -lt $end; $j++) {
            if ($AllLines[$j] -match '^\s*HostName(?:\s*=\s*|\s+)(\S+)') { $hostName = $Matches[1] }
            if ($AllLines[$j] -match '^\s*Port(?:\s*=\s*|\s+)(\d+)') { $hostPort = $Matches[1] }
            if ($AllLines[$j] -match '^\s*User(?:\s*=\s*|\s+)(\S+)') { $hostUser = $Matches[1] }
        }
        $found = [pscustomobject]@{ Start = $i; End = $end; HostName = $hostName; Port = $hostPort; User = $hostUser }
    }
    return $found
}

$old = Find-AliasBlock $lines $Alias
$retainedAlias = ''
$extra = @()
if ($old) {
    $same = $old.HostName -eq $SshHost -and $old.Port -eq "$Port" -and $old.User -eq $User
    if (-not $same -and -not ($KeepOld -or $Force)) {
        Fail "Alias '$Alias' already exists. Use -KeepOld to retain it, or choose another -Alias."
    }
    if (-not $same -and $KeepOld) {
        $retainedAlias = "$Alias-old"
        $suffix = 1
        while (Find-AliasBlock $lines $retainedAlias) { $retainedAlias = "$Alias-old-$suffix"; $suffix++ }
        $lines[$old.Start] = "Host $retainedAlias"
    } else {
        # Retain alias-specific proxy/forwarding options when refreshing a block.
        for ($j = $old.Start + 1; $j -lt $old.End; $j++) {
            if ($lines[$j] -notmatch '^\s*(?:HostName|Port|User|IdentityFile|IdentitiesOnly|StrictHostKeyChecking|ConnectTimeout|ServerAliveInterval)(?:\s|=)') {
                $extra += $lines[$j]
            }
        }
        $cut = $old.Start
        if ($cut -gt 0 -and $lines[$cut - 1] -eq '# AutoDL SSH connection; scripts/setup_autodl_clone_ssh.ps1') { $cut-- }
        $lines = @($lines | Select-Object -First $cut) + @($lines | Select-Object -Skip $old.End)
    }
}

$block = @(
    '# AutoDL SSH connection; scripts/setup_autodl_clone_ssh.ps1',
    "Host $Alias",
    "    HostName $SshHost",
    "    Port $Port",
    "    User $User",
    ('    IdentityFile "{0}"' -f $keyPath.Replace('\', '/')),
    '    IdentitiesOnly yes',
    '    StrictHostKeyChecking accept-new',
    '    ConnectTimeout 20',
    '    ServerAliveInterval 30'
) + $extra
# Specific options must precede Host * defaults: OpenSSH takes the first value.
# Reset before any original global preamble so it still applies to other hosts.
$firstDirective = @($lines | Where-Object { $_ -match '^\s*[^#\s]' } | Select-Object -First 1)
$separator = @('')
if ($firstDirective.Count -and $firstDirective[0] -notmatch '^\s*(?:Host|Match)(?:\s|=)') { $separator += 'Host *' }
$newLines = $block + $separator + $lines
Write-Host ('SSH alias: {0} -> {1}@{2}:{3}' -f $Alias, $User, $SshHost, $Port)
Write-Host "Config: $cfgPath"
if ($retainedAlias) { Write-Host "Previous endpoint retained as: $retainedAlias" }
if ($DryRun) {
    Write-Host 'DRY RUN: no files written, no connection opened.'
    if ($GenerateKey -and -not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
        Write-Host "Would generate an Ed25519 key without a passphrase: $keyPath"
    }
    $block | ForEach-Object { Write-Host $_ }
    exit 0
}

if ($GenerateKey -and -not (Test-Path -LiteralPath $keyPath -PathType Leaf)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $keyPath) | Out-Null
    & ssh-keygen -q -t ed25519 -N '' -C 'retnet-gpu-access' -f $keyPath
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $keyPath -PathType Leaf) -or
        -not (Test-Path -LiteralPath "$keyPath.pub" -PathType Leaf)) {
        Fail "Key generation failed: $keyPath"
    }
    Write-Host "Created Ed25519 key without a passphrase: $keyPath"
}

$cfgDir = Split-Path -Parent $cfgPath
New-Item -ItemType Directory -Force -Path $cfgDir | Out-Null
if (Test-Path -LiteralPath $cfgPath) {
    $backup = "$cfgPath.bak-clone-$(Get-Date -Format 'yyyyMMdd-HHmmss-fffffff')"
    Copy-Item -LiteralPath $cfgPath -Destination $backup
    Write-Host "Backup: $backup"
}
Set-Content -LiteralPath $cfgPath -Value $newLines -Encoding utf8NoBOM
if ($SkipConnection) { Write-Host 'Config saved; connection skipped.'; exit 0 }

$sshArgs = @('-F', $cfgPath, '-o', 'BatchMode=yes', '-o', 'ConnectionAttempts=1', $Alias)
& ssh @sshArgs 'printf "%s\n" SSH_KEY_OK'
if ($LASTEXITCODE -ne 0 -and $InstallPublicKey) {
    $pubPath = "$keyPath.pub"
    if (-not (Test-Path -LiteralPath $pubPath -PathType Leaf)) { Fail "Public key missing: $pubPath" }
    $pub = (Get-Content -LiteralPath $pubPath -Raw).Trim() -split '\s+'
    if ($pub.Count -lt 2 -or $pub[0] -notmatch '^(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521))$' -or
        $pub[1] -notmatch '^[A-Za-z0-9+/]+={0,2}$') { Fail 'Unsupported or invalid public key.' }
    # Discard the comment: only validated key type/base64 can enter the shell command.
    $publicKey = "$($pub[0]) $($pub[1])"
    Write-Host 'Enter the NEW instance password in this terminal if prompted; keep it private.'
    $remote = "umask 077; mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && " +
        "{ grep -qxF '$publicKey' ~/.ssh/authorized_keys || printf '%s\n' '$publicKey' >> ~/.ssh/authorized_keys; } && chmod 600 ~/.ssh/authorized_keys"
    & ssh -F $cfgPath -o BatchMode=no -o PubkeyAuthentication=no -o 'PreferredAuthentications=password,keyboard-interactive' $Alias $remote
    if ($LASTEXITCODE -ne 0) { Fail 'Public-key installation failed. Check endpoint, fingerprint and credentials.' }
    & ssh @sshArgs 'printf "%s\n" SSH_KEY_OK'
}
if ($LASTEXITCODE -ne 0) {
    Fail "Config saved, but key login failed. Check the SSH error above. For a new authorized_keys use -InstallPublicKey; for an encrypted key use ssh-add."
}
Write-Host ('SSH key login verified. Connect with: ssh -F "{0}" {1}' -f $cfgPath, $Alias)
Write-Host 'Project data, Python environment and GPU readiness require separate verification.'
