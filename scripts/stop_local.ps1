<#
.SYNOPSIS
    Stop ToolSelect local development services started by scripts\start_local.ps1.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "SilentlyContinue"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PidFile = Join-Path $RepoRoot "artifacts\tmp\local_dev_pids.json"

if (-not (Test-Path $PidFile)) {
    Write-Host "No PID file found at $PidFile. Nothing to stop."
    exit 0
}

$pids = Get-Content $PidFile | ConvertFrom-Json
foreach ($prop in $pids.PSObject.Properties) {
    $id = [int]$prop.Value
    if ($id -gt 0) {
        Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped $($prop.Name) (PID $id)."
    }
}
Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "Done."
