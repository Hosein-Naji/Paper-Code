param(
    [ValidateSet('help','prepare','preflight','tests','status','run-calibration','resume','summarize')]
    [string]$Action = 'help',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$projectRoot = 'E:\TeIAS\Term 4+\RA\Final 4'
$pythonPath = 'C:\Program Files\Python312\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw "Interpreter missing: $pythonPath" }
Set-Location -LiteralPath $projectRoot
$pythonArgs = @('-B','-m','experiments.rl_calibration_20261026',$Action)
if ($DryRun) { $pythonArgs += '--dry-run' }
& $pythonPath @pythonArgs
if ($LASTEXITCODE -ne 0) { throw "Calibration stopped with exit $LASTEXITCODE. Preserve status/report; no automatic retry." }
