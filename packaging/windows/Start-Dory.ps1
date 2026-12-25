$ErrorActionPreference = 'Stop'
$settings = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'settings.json') -Raw | ConvertFrom-Json
Write-Host "OpenAI-compatible API http://127.0.0.1:$($settings.port)/v1"
Write-Host 'Model dory2. Press Ctrl+C to stop.'
& (Join-Path $PSScriptRoot 'dory-rs.exe') serve $settings.checkpoint $settings.backend $settings.port 2
exit $LASTEXITCODE
