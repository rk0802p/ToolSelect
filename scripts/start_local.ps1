<#
.SYNOPSIS
    Start ToolSelect FastAPI backend and React/Vite workbench locally on Windows.
.DESCRIPTION
    Loads optional .env overrides if present. If TOOLSELECT_AUTH_SECRET or
    TOOLSELECT_CONFIRMATION_SECRET are unset, generates ephemeral random secrets
    for this local session only (never written to disk).
    Binds exclusively to 127.0.0.1.
#>
[CmdletBinding()]
param(
    [int]$ApiPort = 8000,
    [int]$FrontendPort = 5173,
    [switch]$SkipFrontend
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$TmpDir = Join-Path $RepoRoot "artifacts\tmp"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
$PidFile = Join-Path $TmpDir "local_dev_pids.json"

function Import-DotEnv([string]$Path) {
    if (-not (Test-Path $Path)) { return }
    foreach ($line in Get-Content $Path) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#")) { continue }
        $idx = $trimmed.IndexOf("=")
        if ($idx -lt 1) { continue }
        $key = $trimmed.Substring(0, $idx).Trim()
        $val = $trimmed.Substring($idx + 1).Trim()
        if (-not [Environment]::GetEnvironmentVariable($key, "Process")) {
            [Environment]::SetEnvironmentVariable($key, $val, "Process")
        }
    }
}

Import-DotEnv (Join-Path $RepoRoot ".env")

function New-RandomSecret {
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    return ([Convert]::ToBase64String($bytes) -replace '[+/=]', 'x')
}

if (-not $env:TOOLSELECT_AUTH_SECRET) {
    $env:TOOLSELECT_AUTH_SECRET = New-RandomSecret
    Write-Host "Generated ephemeral TOOLSELECT_AUTH_SECRET for this local session."
}
if (-not $env:TOOLSELECT_CONFIRMATION_SECRET) {
    $env:TOOLSELECT_CONFIRMATION_SECRET = New-RandomSecret
    Write-Host "Generated ephemeral TOOLSELECT_CONFIRMATION_SECRET for this local session."
}
if (-not $env:TOOLSELECT_CORS_ORIGINS) {
    $env:TOOLSELECT_CORS_ORIGINS = "http://localhost:$FrontendPort,http://127.0.0.1:$FrontendPort"
}

$pids = @{}

Write-Host "Starting ToolSelect FastAPI backend on http://127.0.0.1:$ApiPort ..."
$apiProc = Start-Process -FilePath "uv" `
    -ArgumentList @("run", "uvicorn", "--factory", "toolselect.api.app:create_app_from_env", "--host", "127.0.0.1", "--port", "$ApiPort") `
    -WorkingDirectory $RepoRoot `
    -PassThru -WindowStyle Minimized
$pids.api = $apiProc.Id

if (-not $SkipFrontend) {
    $feDir = Join-Path $RepoRoot "frontend"
    Write-Host "Starting ToolSelect React workbench on http://127.0.0.1:$FrontendPort ..."
    $feProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1", "--port", "$FrontendPort") `
        -WorkingDirectory $feDir `
        -PassThru -WindowStyle Minimized
    $pids.frontend = $feProc.Id
}

$pids | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

Write-Host ""
Write-Host "Services started (PIDs saved to artifacts\tmp\local_dev_pids.json):"
Write-Host "  Backend API : http://127.0.0.1:$ApiPort  (Docs: /docs, Health: /health/ready)"
if (-not $SkipFrontend) {
    Write-Host "  Frontend UI : http://127.0.0.1:$FrontendPort"
}
Write-Host ""
Write-Host "To mint a short-lived local demo bearer token for sandbox/ops endpoints:"
Write-Host '  uv run python -c "from toolselect.api.auth import issue_access_token; from toolselect.execution_types import ActorContext; import os; print(issue_access_token(ActorContext(actor_id=\"demo_admin\", role=\"admin\", sandbox_id=\"sandbox_acme\"), auth_secret=os.environ[\"TOOLSELECT_AUTH_SECRET\"]))"'
Write-Host ""
Write-Host "Stop services with: .\scripts\stop_local.ps1"
