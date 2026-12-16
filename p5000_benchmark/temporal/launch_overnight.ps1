param(
    [string]$RemoteHost = "shavak@192.168.1.203",
    [string]$RemoteBaseRelative = "pgcpai_2026/group9",
    [string]$RunId = (Get-Date -Format "yyyyMMdd_HHmmss"),
    [int]$TrainStride = 128,
    [int]$Epochs = 20,
    [int]$ExtendedEpochs = 40,
    [double]$MaxHours = 12,
    [switch]$AllowOneTestAoi,
    [switch]$SkipSingleDate,
    [switch]$PrepareOnly
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
if ($RunId -notmatch '^[A-Za-z0-9_-]+$' -or $RemoteBaseRelative -notmatch '^[A-Za-z0-9_/-]+$' -or $RemoteBaseRelative.StartsWith('/') -or $RemoteBaseRelative.Contains('..')) {
    throw "Unsafe run ID or remote base path"
}
$Python = Join-Path $Root ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Local .venv Python not found" }
function CheckExit([string]$Action) { if ($LASTEXITCODE -ne 0) { throw "$Action failed (exit $LASTEXITCODE)" } }
function Remote([string]$Command) {
    $Command = $Command.Replace([string][char]13,"")
    $Encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Command))
    & ssh -o BatchMode=yes -o ConnectTimeout=10 $RemoteHost "echo $Encoded | base64 -d | bash"
    CheckExit "SSH"
}

Push-Location $Root
try {
    Write-Host "Checking SSH before creating a snapshot..."
    $RemoteBase = (Remote ('set -e; base="$HOME/' + $RemoteBaseRelative + '"; test -x "$base/venv/bin/python"; printf "%s\n" "$base"') | Select-Object -Last 1).Trim()
    if ($RemoteBase -notmatch '^/[A-Za-z0-9_./-]+$') { throw "Unexpected remote base: $RemoteBase" }
    $RemoteWork = "$RemoteBase/overnight_runs/$RunId"
    $Snapshot = "data/overnight_snapshot_$RunId"
    if (Test-Path -LiteralPath $Snapshot) {
        & $Python -m p5000_benchmark.temporal.freeze --verify $Snapshot
        CheckExit "Snapshot verification"
    } else {
        $FreezeArgs = @("-m","p5000_benchmark.temporal.freeze","--source","data/temporal_pilot_v2","--out",$Snapshot,"--train-stride",$TrainStride)
        if ($AllowOneTestAoi) { $FreezeArgs += "--allow-one-test-aoi" }
        & $Python @FreezeArgs
        CheckExit "Freeze dataset"
    }
    $Lock = Get-Content -LiteralPath "$Snapshot/dataset_lock.json" -Raw | ConvertFrom-Json
    if ($Lock.one_test_aoi_pilot -and -not $AllowOneTestAoi) { throw "Snapshot is only a one-test-AOI pilot; explicit opt-in required" }
    Write-Host "Frozen samples: train=$($Lock.counts.train), val=$($Lock.counts.val), test=$($Lock.counts.test)"
    Remote "set -e; mkdir -p '$RemoteBase/overnight_runs'; mkdir '$RemoteWork'; mkdir -p '$RemoteWork/data' '$RemoteWork/p5000_benchmark/temporal'; df -h '$RemoteWork'"
    & scp -r $Snapshot ($RemoteHost + ":$RemoteWork/data/")
    CheckExit "Dataset transfer"
    $TemporalFiles = Get-ChildItem -LiteralPath "p5000_benchmark/temporal" -File -Filter "*.py" | ForEach-Object { $_.FullName }
    & scp @TemporalFiles ($RemoteHost + ":$RemoteWork/p5000_benchmark/temporal/")
    CheckExit "Temporal code transfer"
    & scp "p5000_benchmark/metrics.py" ($RemoteHost + ":$RemoteWork/p5000_benchmark/")
    CheckExit "Metrics transfer"
    $Data = "$RemoteWork/$Snapshot"
    $RunCommand = "'$RemoteBase/venv/bin/python' -u -m p5000_benchmark.temporal.overnight --data '$Data' --out '$RemoteWork/results' --run-id '$RunId' --epochs $Epochs --extended-epochs $ExtendedEpochs --max-hours $($MaxHours.ToString([Globalization.CultureInfo]::InvariantCulture))"
    if (-not $SkipSingleDate) {
        $RunCommand += " --single-date-root '$RemoteBase' --single-date-manifest '$RemoteBase/p5000_benchmark/outputs/v5_edge_full41/split_manifest.json'"
    }
    Remote "set -e; cd '$RemoteWork'; '$RemoteBase/venv/bin/python' -m p5000_benchmark.temporal.freeze --verify '$Data'; nvidia-smi --query-gpu=name,memory.free,memory.total,utilization.gpu --format=csv"
    if ($PrepareOnly) {
        Write-Host "Prepared only. Run on Shavak from $RemoteWork :"
        Write-Host "cd '$RemoteWork'; nohup $RunCommand > queue.log 2>&1 < /dev/null &"
        return
    }
    $Launch = @'
set -e
cd '__WORK__'
nohup __RUN__ > queue.log 2>&1 < /dev/null &
pid=$!
echo "$pid" > queue.pid
sleep 5
kill -0 "$pid"
echo "Detached queue PID=$pid"
tail -n 12 queue.log
'@
    $Launch = $Launch.Replace('__WORK__',$RemoteWork).Replace('__RUN__',$RunCommand)
    Remote $Launch
    Write-Host "Before disconnect, SSH to $RemoteHost and run: tail -n 30 '$RemoteWork/queue.log'; nvidia-smi"
    Write-Host "Results: https://huggingface.co/saurabh04/pgcp-ai-cloud-removal-results/tree/main/$RunId"
    Write-Host "IMPORTANT: verify the first training run has started before leaving. Queue preflight may take several minutes."
} finally {
    Pop-Location
}
