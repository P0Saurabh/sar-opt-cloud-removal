param(
    [string]$RemoteHost = "shavak@192.168.1.203",
    [string]$RemoteBase = "~/pgcpai_2026/group9",
    [string]$RemoteDataDir = "",
    [int]$MaxScenes = 10,
    [int]$MaxPatches = 600,
    [int]$Epochs = 10,
    [int]$BatchSize = 8,
    [switch]$SyntheticCloud,
    [switch]$UploadData,
    [switch]$UploadTars,
    [switch]$SetupOnly,
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
$LocalBench = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalRoot = Split-Path -Parent $LocalBench

function Invoke-Remote {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [switch]$Interactive,
        [switch]$CaptureOutput
    )
    if ($Interactive) {
        ssh -t $RemoteHost $Command
        if ($LASTEXITCODE -ne 0) {
            throw "Remote SSH command failed (exit $LASTEXITCODE): $Command"
        }
        return
    }
    $b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($Command))
    if ($CaptureOutput) {
        $out = ssh $RemoteHost "echo $b64 | base64 -d | bash"
        if ($LASTEXITCODE -ne 0) {
            throw "Remote SSH command failed (exit $LASTEXITCODE): $Command"
        }
        return ($out -join "`n")
    }
    ssh $RemoteHost "echo $b64 | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) {
        throw "Remote SSH command failed (exit $LASTEXITCODE): $Command"
    }
}

function Copy-ToRemote {
    param(
        [Parameter(Mandatory = $true)][string[]]$Sources,
        [Parameter(Mandatory = $true)][string]$RemoteDest,
        [switch]$Quiet,
        [switch]$Recursive
    )
    $scpArgs = @()
    if ($Quiet) { $scpArgs += "-q" }
    if ($Recursive) { $scpArgs += "-r" }
    $scpArgs += $Sources
    $scpArgs += "${RemoteHost}:${RemoteDest}"
    & scp @scpArgs
    if ($LASTEXITCODE -ne 0) {
        throw "SCP transfer failed (exit $LASTEXITCODE) -> ${RemoteHost}:${RemoteDest}"
    }
}

# 0. One-time SSH key setup so you only enter your password ONCE (ever)
Write-Host "[0/5] Checking passwordless SSH key for $RemoteHost..." -ForegroundColor Cyan
$ErrorActionPreference = "Continue"
cmd /c "ssh -o BatchMode=yes -o ConnectTimeout=6 $RemoteHost true >nul 2>&1"
$keyOk = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = "Stop"
if (-not $keyOk) {
    $sshDir = Join-Path $env:USERPROFILE ".ssh"
    $keyPath = Join-Path $sshDir "id_ed25519"
    $pubPath = "$keyPath.pub"
    $rsaPubPath = Join-Path $sshDir "id_rsa.pub"

    if (-not (Test-Path $pubPath) -and (Test-Path $rsaPubPath)) {
        $pubPath = $rsaPubPath
    } elseif (-not (Test-Path $pubPath)) {
        New-Item -ItemType Directory -Force -Path $sshDir | Out-Null
        ssh-keygen -t ed25519 -N "" -f $keyPath
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $pubPath)) {
            throw "Failed to generate SSH key at $keyPath"
        }
    }

    $pubKey = (Get-Content $pubPath -Raw).Trim()
    if ([string]::IsNullOrWhiteSpace($pubKey)) {
        throw "Public SSH key at $pubPath is empty."
    }
    Write-Host "  Installing SSH key on $RemoteHost (enter password ONCE now)..." -ForegroundColor Yellow
    Invoke-Remote "mkdir -p ~/.ssh && chmod 700 ~/.ssh && grep -qxF '$pubKey' ~/.ssh/authorized_keys 2>/dev/null || echo '$pubKey' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
}

Write-Host "[1/5] Checking server, GPUs & disk space on $RemoteHost..." -ForegroundColor Cyan
Invoke-Remote "echo 'Connected to' \$(hostname) && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || true"

if ([string]::IsNullOrWhiteSpace($RemoteBase)) {
    $found = (ssh $RemoteHost "find ~ /data /workspace /mnt /opt -maxdepth 3 -type d -name 'pgcpai.group10' 2>/dev/null | head -n 1").Trim()
    $RemoteBase = if ([string]::IsNullOrWhiteSpace($found)) { "~/pgcpai_2026/group9" } else { $found }
}
if ([string]::IsNullOrWhiteSpace($RemoteDataDir)) {
    $RemoteDataDir = $RemoteBase
}

Write-Host "[2/5] Ensuring $RemoteBase directories exist & are writable..." -ForegroundColor Cyan
Invoke-Remote "mkdir -p $RemoteBase/p5000_benchmark/scripts $RemoteBase/research && df -h $RemoteBase | tail -n 1"
$writeCheck = Invoke-Remote -CaptureOutput "mount_info=`$(df -P $RemoteBase | tail -n 1 | awk '{print `$6}'); if grep -qE `" `$mount_info .*emergency_ro`" /proc/mounts || grep -qE `" `$mount_info .*[(,]ro[,)]`" /proc/mounts; then echo 'MOUNT_RO'; grep -E `" `$mount_info `" /proc/mounts | head -n 1; elif ! (touch $RemoteBase/p5000_benchmark/.write_test 2>/dev/null && rm -f $RemoteBase/p5000_benchmark/.write_test); then echo 'WRITE_FAIL'; else echo 'OK'; fi"
if ($writeCheck -notmatch "^OK") {
    throw "Remote filesystem at $RemoteBase is NOT writable (read-only / emergency_ro or I/O error). Details:`n$writeCheck`nFix on server ($RemoteHost): reboot / run fsck and check disk health (smartctl) before re-running."
}

Write-Host "[3/5] Syncing p5000_benchmark scripts and architecture docs..." -ForegroundColor Cyan
$benchFiles = @("dataset.py", "metrics.py", "models.py", "run_benchmark.py", "requirements.txt", "remote_setup_and_train.sh")
$benchSources = $benchFiles | ForEach-Object { Join-Path $LocalBench $_ }
foreach ($f in $benchSources) {
    if (-not (Test-Path $f)) { throw "Missing local file: $f" }
}
Copy-ToRemote -Sources $benchSources -RemoteDest "$RemoteBase/p5000_benchmark/" -Quiet

$scriptFiles = Get-ChildItem (Join-Path $LocalBench "scripts") -Filter "*.sh" -ErrorAction SilentlyContinue
if ($scriptFiles.Count -gt 0) {
    Copy-ToRemote -Sources ($scriptFiles | ForEach-Object { $_.FullName }) -RemoteDest "$RemoteBase/p5000_benchmark/scripts/" -Quiet
}

$archDoc = Join-Path $LocalRoot "research\ARCHITECTURE_RATIONALE.md"
if (-not (Test-Path $archDoc)) { throw "Missing local file: $archDoc" }
Copy-ToRemote -Sources @($archDoc) -RemoteDest "$RemoteBase/research/" -Quiet

Invoke-Remote "sed -i 's/\r$//' $RemoteBase/p5000_benchmark/*.sh $RemoteBase/p5000_benchmark/scripts/*.sh 2>/dev/null || true; chmod +x $RemoteBase/p5000_benchmark/*.sh $RemoteBase/p5000_benchmark/scripts/*.sh 2>/dev/null || true"

# Verify every synced file exists on server with matching byte size (excluding .sh files whose CRLF was stripped)
Write-Host "  Verifying synced files on server..." -ForegroundColor Cyan
foreach ($fileName in $benchFiles) {
    $localFile = Join-Path $LocalBench $fileName
    $localBytes = (Get-Item $localFile).Length
    $remotePath = "$RemoteBase/p5000_benchmark/$fileName"
    $remoteBytes = [int64]((ssh $RemoteHost "stat -c%s $remotePath 2>/dev/null || echo -1").Trim())
    if ($remoteBytes -lt 0) {
        throw "Verification failed: $remotePath missing on server!"
    }
    if ($fileName -notlike "*.sh" -and $remoteBytes -ne $localBytes) {
        throw "Verification failed: $remotePath size mismatch (local=$localBytes, remote=$remoteBytes)!"
    }
}
$archRemoteBytes = [int64]((ssh $RemoteHost "stat -c%s $RemoteBase/research/ARCHITECTURE_RATIONALE.md 2>/dev/null || echo -1").Trim())
$archLocalBytes = (Get-Item $archDoc).Length
if ($archRemoteBytes -ne $archLocalBytes) {
    throw "Verification failed: ARCHITECTURE_RATIONALE.md size mismatch (local=$archLocalBytes, remote=$archRemoteBytes)!"
}
Write-Host "  [OK] All benchmark scripts and docs verified on server." -ForegroundColor Green

if ($UploadTars) {
    Write-Host "[3b/5] Checking .tar.gz archives (verifying size, integrity & extraction)..." -ForegroundColor Cyan
    $hasRsync = $null -ne (Get-Command rsync -ErrorAction SilentlyContinue)
    $pairs = @(
        @{ tar = "ROIs1158_spring_s1.tar.gz"; dir = "ROIs1158_spring_s1" },
        @{ tar = "ROIs1158_spring_s2.tar.gz"; dir = "ROIs1158_spring_s2" },
        @{ tar = "ROIs1158_spring_s2_cloudy.tar.gz"; dir = "ROIs1158_spring_s2_cloudy" }
    )
    foreach ($p in $pairs) {
        $tarName = $p.tar
        $dirName = $p.dir
        $src = Join-Path $LocalRoot $tarName
        if (-not (Test-Path $src)) {
            Write-Host "  [WARN] Local archive not found: $src" -ForegroundColor Yellow
            continue
        }
        $localSize = (Get-Item $src).Length
        $marker = "$RemoteBase/.extracted_$dirName.ok"

        $statusLine = (Invoke-Remote -CaptureOutput "if [ -f $marker ] && [ -d $RemoteBase/$dirName ]; then tif_count=`$(find $RemoteBase/$dirName -type f -name '*.tif' 2>/dev/null | wc -l); if [ `"`$tif_count`" -gt 0 ]; then echo `"EXTRACTED:`$tif_count`"; exit 0; fi; fi; if [ -f $RemoteBase/$tarName ]; then rsize=`$(stat -c%s $RemoteBase/$tarName 2>/dev/null || echo 0); if [ `"`$rsize`" -eq $localSize ]; then echo `"TAR_SIZE_OK:`$rsize`"; exit 0; else echo `"TAR_PARTIAL:`$rsize`"; exit 0; fi; fi; echo `"NEED_UPLOAD:0`"").Trim()

        $parts = $statusLine -split ":", 2
        $status = $parts[0]
        $detail = if ($parts.Count -gt 1) { $parts[1] } else { "0" }

        if ($status -eq "EXTRACTED") {
            Write-Host "  [SKIP] $dirName already extracted & verified on server ($detail .tif files)." -ForegroundColor Green
            continue
        }

        if ($status -eq "TAR_SIZE_OK") {
            Write-Host "  [CHECK] $tarName size matches ($localSize bytes). Verifying gzip integrity..." -ForegroundColor Yellow
            $ErrorActionPreference = "Continue"
            ssh $RemoteHost "gzip -t $RemoteBase/$tarName"
            $gzipOk = ($LASTEXITCODE -eq 0)
            $ErrorActionPreference = "Stop"
            if (-not $gzipOk) {
                Write-Host "  [CORRUPT] $tarName failed gzip integrity check; re-uploading..." -ForegroundColor Red
                $status = "NEED_UPLOAD"
            }
        }

        if ($status -ne "TAR_SIZE_OK") {
            Write-Host "  Uploading $tarName ($([math]::Round($localSize / 1GB, 2)) GB)..." -ForegroundColor Cyan
            if ($hasRsync) {
                $rsyncSrc = ($src -replace "\\", "/") -replace "^([A-Za-z]):", '/cygdrive/$1'
                rsync -avP --partial $rsyncSrc "${RemoteHost}:${RemoteBase}/$tarName"
                if ($LASTEXITCODE -ne 0) { throw "rsync upload failed for $tarName (exit $LASTEXITCODE)" }
            } else {
                Copy-ToRemote -Sources @($src) -RemoteDest "$RemoteBase/$tarName.part"
                Invoke-Remote "mv -f $RemoteBase/$tarName.part $RemoteBase/$tarName"
            }

            $remoteSize = [int64]((ssh $RemoteHost "stat -c%s $RemoteBase/$tarName 2>/dev/null || echo 0").Trim())
            if ($remoteSize -ne $localSize) {
                throw "Upload verification failed for ${tarName}: local=$localSize bytes, remote=$remoteSize bytes"
            }
            Write-Host "  [OK] Uploaded $tarName ($remoteSize bytes). Verifying archive integrity..." -ForegroundColor Green
            Invoke-Remote "gzip -t $RemoteBase/$tarName"
        }

        Write-Host "  Extracting $tarName..." -ForegroundColor Cyan
        Invoke-Remote "cd $RemoteBase && rm -f $marker && tar -xzf $tarName && tif_count=`$(find $RemoteBase/$dirName -type f -name '*.tif' 2>/dev/null | wc -l) && if [ `"`$tif_count`" -eq 0 ]; then echo 'ERROR: No .tif files extracted!' >&2; exit 1; fi && echo `"`$tif_count`" > $marker && echo `"  [OK] Extracted $dirName (`$tif_count .tif files).`""
    }
}

if ($UploadData) {
    Write-Host "[3b/5] Syncing extracted ROIs1158_spring_* folders & verifying counts..." -ForegroundColor Cyan
    foreach ($folder in @("ROIs1158_spring_s1", "ROIs1158_spring_s2", "ROIs1158_spring_s2_cloudy")) {
        $src = Join-Path $LocalRoot $folder
        if (Test-Path $src) {
            $localTifs = (Get-ChildItem $src -Recurse -Filter "*.tif" -File).Count
            $remoteTifs = [int]((ssh $RemoteHost "if [ -d $RemoteBase/$folder ]; then find $RemoteBase/$folder -type f -name '*.tif' 2>/dev/null | wc -l; else echo 0; fi").Trim())
            if ($remoteTifs -eq $localTifs -and $localTifs -gt 0) {
                Write-Host "  [SKIP] $folder already complete on server ($remoteTifs .tif files)." -ForegroundColor Green
            } else {
                Write-Host "  Uploading $folder ($localTifs .tif files; remote had $remoteTifs)..." -ForegroundColor Yellow
                Copy-ToRemote -Sources @($src) -RemoteDest "$RemoteBase/" -Recursive
                $afterTifs = [int]((ssh $RemoteHost "find $RemoteBase/$folder -type f -name '*.tif' 2>/dev/null | wc -l").Trim())
                if ($afterTifs -ne $localTifs) {
                    throw "Folder verification failed for ${folder}: local=$localTifs .tif, remote=$afterTifs .tif"
                }
                Write-Host "  [OK] $folder verified ($afterTifs .tif files)." -ForegroundColor Green
            }
        }
    }
}

Write-Host "[Pre-flight] Verifying remote dataset & script readiness..." -ForegroundColor Cyan
Invoke-Remote "for d in ROIs1158_spring_s1 ROIs1158_spring_s2 ROIs1158_spring_s2_cloudy; do if [ -d $RemoteDataDir/`$d ]; then c=`$(find $RemoteDataDir/`$d -type f -name '*.tif' 2>/dev/null | wc -l); echo `"  Dataset `$d: `$c .tif files`"; else echo `"  Dataset `$d: NOT FOUND`" >&2; fi; done"

if ($VerifyOnly) {
    Write-Host "Verification complete on $RemoteHost in $RemoteBase!" -ForegroundColor Green
    exit 0
}

$synthFlag = if ($SyntheticCloud) { "--synthetic-cloud" } else { "" }

if ($SetupOnly) {
    Write-Host "[4/5] Verifying remote venv, CUDA PyTorch wheel, and Quadro P5000..." -ForegroundColor Cyan
    Invoke-Remote -Interactive "bash $RemoteBase/p5000_benchmark/remote_setup_and_train.sh $RemoteDataDir $MaxScenes $MaxPatches $Epochs $BatchSize --setup-only"
    Write-Host "Setup complete on $RemoteHost in $RemoteBase!" -ForegroundColor Green
    exit 0
}

Write-Host "[4/5] Running remote setup + Quadro P5000 benchmark (resumable)..." -ForegroundColor Cyan
Invoke-Remote -Interactive "bash $RemoteBase/p5000_benchmark/remote_setup_and_train.sh $RemoteDataDir $MaxScenes $MaxPatches $Epochs $BatchSize $synthFlag"

Write-Host "[5/5] Downloading benchmark outputs back to $LocalBench\outputs..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "$LocalBench\outputs" | Out-Null
scp -r "${RemoteHost}:${RemoteBase}/p5000_benchmark/outputs/*" "$LocalBench\outputs\"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to download benchmark outputs from ${RemoteHost}:${RemoteBase}/p5000_benchmark/outputs/"
}

$downloaded = Get-ChildItem "$LocalBench\outputs" -Recurse -File
Write-Host "All done! Downloaded $($downloaded.Count) output file(s) to $LocalBench\outputs" -ForegroundColor Green
Write-Host "Check $LocalBench\outputs\benchmark_comparison.md" -ForegroundColor Green
