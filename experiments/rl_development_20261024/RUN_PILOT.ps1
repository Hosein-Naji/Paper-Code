param(
    [ValidateSet('help','prepare','preflight','tests','status','run-pilot','resume','summarize','preservation')]
    [string]$Action = 'help',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$projectRoot = 'E:\TeIAS\Term 4+\RA\Final 4'
$pythonPath = 'C:\Program Files\Python312\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw "Required interpreter missing: $pythonPath" }
Set-Location -LiteralPath $projectRoot
$pythonArgs = @('-B', '-m', 'experiments.rl_development_20261024', $Action)
if ($DryRun) { $pythonArgs += '--dry-run' }
& $pythonPath @pythonArgs
if ($LASTEXITCODE -ne 0) { throw "WO006 stopped with exit code $LASTEXITCODE. Inspect the report/status; no automatic retry." }
