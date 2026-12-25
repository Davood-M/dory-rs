[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Binary,
    [ValidateSet('aarch64-pc-windows-gnullvm', 'aarch64-pc-windows-msvc')]
    [string]$Target = 'aarch64-pc-windows-gnullvm',
    [string]$CargoCommand = 'cargo',
    [string[]]$ToolchainNotices = @()
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$binaryPath = (Resolve-Path -LiteralPath $Binary).Path
$image = [IO.File]::ReadAllBytes($binaryPath)
$pe = [BitConverter]::ToInt32($image, 0x3c)
if ([BitConverter]::ToUInt32($image, $pe) -ne 0x4550 -or [BitConverter]::ToUInt16($image, $pe + 4) -ne 0xaa64) {
    throw 'The release executable must be a Windows ARM64 PE image.'
}

$metadataJson = & $CargoCommand metadata --format-version 1 --locked --filter-platform $Target --manifest-path (Join-Path $root 'Cargo.toml')
if ($LASTEXITCODE -ne 0) { throw 'cargo metadata failed.' }
$metadata = ($metadataJson -join "`n") | ConvertFrom-Json
$project = $metadata.packages | Where-Object { $_.id -eq $metadata.resolve.root }
$dependencies = $metadata.packages | Where-Object { $_.id -ne $metadata.resolve.root } | Sort-Object name,version
$notices = foreach ($dependency in $dependencies) {
    $directory = Split-Path -Parent $dependency.manifest_path
    $licenseFiles = @(Get-ChildItem -LiteralPath $directory -File | Where-Object {
        $_.Name -match '^(licen[cs]e|copying|copyright|notice|unlicense)([.\-_]|$)'
    } | Select-Object -ExpandProperty FullName)
    if ($dependency.license_file) {
        $licenseFiles += Join-Path $directory $dependency.license_file
    }
    if (!$licenseFiles.Count) { throw "No license text found for $($dependency.name) $($dependency.version)." }
    "===== $($dependency.name) $($dependency.version) ====="
    if ($dependency.license) { "SPDX: $($dependency.license)" }
    foreach ($licensePath in ($licenseFiles | Sort-Object -Unique)) {
        ''
        Split-Path -Leaf $licensePath
        Get-Content -LiteralPath $licensePath -Raw -Encoding UTF8
    }
    ''
}
$notices += foreach ($notice in $ToolchainNotices) {
    "===== Toolchain notice: $(Split-Path -Leaf $notice) ====="
    Get-Content -LiteralPath $notice -Raw -Encoding UTF8
    ''
}

$dist = (New-Item -Force -ItemType Directory (Join-Path $root 'dist')).FullName
$name = "dory-rs-v$($project.version)-windows-arm64"
$stage = Join-Path $dist $name
[void][IO.Directory]::CreateDirectory($stage)
$setup = Join-Path $root 'packaging/windows'
$packageFiles = @(
    'Install Dory.cmd'
    'Install-Dory.ps1'
    'Start Dory.cmd'
    'Start-Dory.ps1'
    'SETUP.txt'
)
foreach ($file in $packageFiles) {
    Copy-Item -LiteralPath (Join-Path $setup $file) -Destination $stage -Force
}
Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination $stage -Force
Copy-Item -LiteralPath $binaryPath -Destination (Join-Path $stage 'dory-rs.exe') -Force
$notices | Set-Content -LiteralPath (Join-Path $stage 'THIRD-PARTY-NOTICES.txt') -Encoding UTF8

$files = ($packageFiles + @('LICENSE', 'dory-rs.exe', 'THIRD-PARTY-NOTICES.txt')) | ForEach-Object { Join-Path $stage $_ }
$archive = Join-Path $dist "$name.zip"
Compress-Archive -LiteralPath $files -DestinationPath $archive -Force
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLowerInvariant()
"$hash  $name.zip" | Set-Content -LiteralPath "$archive.sha256" -Encoding ASCII
Write-Output $archive
