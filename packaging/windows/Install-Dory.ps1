[CmdletBinding()]
param(
    [string]$InstallDirectory = (Join-Path $env:LOCALAPPDATA 'dory-rs'),
    [string]$CheckpointDirectory,
    [ValidateSet('cuda', 'cpu')][string]$Backend = 'cuda',
    [ValidateRange(1, 65535)][int]$Port = 8080,
    [switch]$InstallOnly
)

$ErrorActionPreference = 'Stop'
$architecture = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($architecture -ne 'ARM64') {
    throw 'This installer requires Windows on ARM64.'
}

$binary = Join-Path $PSScriptRoot 'dory-rs.exe'
if (!(Test-Path -LiteralPath $binary -PathType Leaf)) {
    throw 'Extract all files from the release ZIP before running the installer.'
}
if ($Backend -eq 'cuda' -and !(Test-Path -LiteralPath (Join-Path $env:WINDIR 'System32/nvcuda.dll'))) {
    throw 'Install the NVIDIA display driver for RTX Spark, or run setup with -Backend cpu.'
}

$install = [IO.Path]::GetFullPath($InstallDirectory)
$revision = 'd6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be'
$source = "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/$revision"
$files = @(
    @{ name = 'config.json'; bytes = 1843; sha = '7FB26C7C33532B8274C150C00B412E771C2D8CD051CF92DBD269EFBDA3EE8105' }
    @{ name = 'tokenizer.json'; bytes = 17077484; sha = '623C34567AEBB18582765289FBE23D901C62704D6518D71866E0E58DB892B5B7' }
    @{ name = 'model.safetensors.index.json'; bytes = 66029; sha = '5AF39DAA3A27F1F9FAA1F59AA29C1780FAF7E579B9CCAF734714B713E878C23F' }
    @{ name = 'model-00001-of-00002.safetensors'; bytes = 5344557240; sha = '70F5FB2ADC2F8669D6911E2C8C0CC727CD71D9DE1ADD331210D93B37776A04D5' }
    @{ name = 'model-00002-of-00002.safetensors'; bytes = 2887939272; sha = '8C114C5B2C4EA0A2B40894339B61589DA09624CE678A693E006E6163CD5DA478' }
)

function Test-CheckpointFile([string]$Path, [hashtable]$File) {
    (Test-Path -LiteralPath $Path -PathType Leaf) -and
        (Get-Item -LiteralPath $Path).Length -eq $File.bytes -and
        (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash -eq $File.sha
}

if ($CheckpointDirectory) {
    $checkpoint = (Resolve-Path -LiteralPath $CheckpointDirectory).Path
    foreach ($file in $files) {
        $path = Join-Path $checkpoint $file.name
        if (!(Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item -LiteralPath $path).Length -ne $file.bytes) {
            throw "The NVIDIA BF16 checkpoint is missing or incomplete at $path."
        }
    }
} else {
    $checkpoint = Join-Path $install 'weights'
    [void][IO.Directory]::CreateDirectory($checkpoint)
    $curl = (Get-Command curl.exe -CommandType Application).Source
    Write-Host 'Checkpoint download is about 8.25 GB. NVIDIA distributes it under OpenMDW 1.1.'
    foreach ($file in $files) {
        $path = Join-Path $checkpoint $file.name
        if (Test-CheckpointFile $path $file) { continue }
        $partial = "$path.partial"
        if ((Test-Path -LiteralPath $partial -PathType Leaf) -and (Get-Item -LiteralPath $partial).Length -ge $file.bytes) {
            if (Test-CheckpointFile $partial $file) {
                Move-Item -LiteralPath $partial -Destination $path -Force
                continue
            }
            Remove-Item -LiteralPath $partial
        }

        Write-Host "Downloading $($file.name)"
        & $curl --fail --location --proto '=https' --proto-redir '=https' --retry 2 --continue-at - --progress-bar --output $partial "$source/$($file.name)"
        if ($LASTEXITCODE -ne 0) { throw "Download interrupted for $($file.name). Run the installer again to resume." }
        if (!(Test-CheckpointFile $partial $file)) {
            Remove-Item -LiteralPath $partial
            throw "Checksum mismatch for $($file.name). Run the installer again to retry."
        }
        Move-Item -LiteralPath $partial -Destination $path -Force
    }
}

[void][IO.Directory]::CreateDirectory($install)
$appFiles = @('dory-rs.exe', 'Start Dory.cmd', 'Start-Dory.ps1', 'LICENSE', 'THIRD-PARTY-NOTICES.txt')
foreach ($name in $appFiles) {
    $sourceFile = Join-Path $PSScriptRoot $name
    $destinationFile = Join-Path $install $name
    if ($sourceFile -ne $destinationFile) {
        Copy-Item -LiteralPath $sourceFile -Destination $destinationFile -Force
    }
}
@{ checkpoint = $checkpoint; backend = $Backend; port = $Port } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $install 'settings.json') -Encoding UTF8

Write-Host "Installed dory-rs in $install"
Write-Host 'Run Start Dory.cmd from that folder to reopen the server.'
if (!$InstallOnly) {
    & (Join-Path $install 'Start-Dory.ps1')
    exit $LASTEXITCODE
}
