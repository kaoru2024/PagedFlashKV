<#
.SYNOPSIS
  Runs a shell command inside WSL2 against a mirrored copy of this repository.

.DESCRIPTION
  PagedFlashKV is a Linux project: O_DIRECT, posix_memalign, pread and the sanitizers
  only behave correctly on the Linux side of the Windows boundary (WSL2 is the
  supported development environment; ). This script keeps the
  Windows working tree as the source of truth and mirrors it to an ext4 path
  before every command, because building on /mnt/c through the 9p filesystem is
  slow and cannot host O_DIRECT test files.

  Without arguments it only syncs.

.EXAMPLE
  pwsh scripts/wsl_run.ps1 "cmake --preset release && cmake --build --preset release"

.EXAMPLE
  pwsh scripts/wsl_run.ps1 -NoSync "ctest --preset tsan"
#>
[CmdletBinding()]
param(
  [switch]$NoSync,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$Command
)

$ErrorActionPreference = 'Stop'
$repoWin = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$distro  = if ($env:PFKV_WSL_DISTRO) { $env:PFKV_WSL_DISTRO } else { 'Ubuntu-22.04' }
$dest    = if ($env:PFKV_WSL_DIR)    { $env:PFKV_WSL_DIR }    else { '/root/pfkv' }

# Translating the path here instead of shelling out to wslpath: wsl.exe eats
# backslashes in its own argument parser, so "wslpath -a C:\x\y" arrives as
# "C:xy" and fails silently.
if ($repoWin -notmatch '^([A-Za-z]):\\(.*)$') { throw "unsupported repo path: $repoWin" }
$repoWsl = '/mnt/' + $Matches[1].ToLower() + '/' + ($Matches[2] -replace '\\', '/')

# The command is passed through a file so that quoting survives the
# PowerShell -> wsl.exe -> bash boundary unchanged.
# One command file per mirror destination: several agents run this script at the
# same time against different $dest mirrors, and a single fixed name lets one
# agent execute another agent's command.
$cmdTag  = ($dest -replace '[^A-Za-z0-9]', '_')
$cmdFile = Join-Path $repoWin (".wsl_cmd" + $cmdTag + ".sh")
$cmdName = Split-Path $cmdFile -Leaf
$lf = [string][char]10
$cr = [string][char]13
if ($Command -and $Command.Count -gt 0) { $body = ($Command -join $lf) } else { $body = "true" }
[System.IO.File]::WriteAllText($cmdFile, ($body -replace $cr, "") + $lf)

try {
  if (-not $NoSync) {
    & wsl.exe -d $distro -- bash -lc "mkdir -p $dest && rsync -a --delete --exclude build --exclude 'build-*' --exclude .git '$repoWsl/' $dest/"
    if ($LASTEXITCODE -ne 0) { throw "rsync mirror to $dest failed" }
  }
  if ($Command -and $Command.Count -gt 0) {
    & wsl.exe -d $distro -- bash -lc "cd $dest && bash $cmdName"
    $code = $LASTEXITCODE
    if ($code -ne 0) { Write-Warning "command exited with code $code" }
    exit $code
  }
  Write-Output "synced $repoWin -> $dest (no command requested)"
}
finally {
  Remove-Item $cmdFile -ErrorAction SilentlyContinue
}
