param([ValidateSet('run','resume','status','verify-stop','report')][string]$Command='run')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'E:\TeIAS\Term 4+\RA\Final 4'
& 'C:\Program Files\Python312\python.exe' -B -m experiments.diagnostic_rescue_20261029 $Command
if ($LASTEXITCODE -ne 0) { throw "WO-010 $Command failed; preserve logs and do not delete checkpoints." }
