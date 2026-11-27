# Build the paper in the WSL instance and open the PDF.
#
#   .\paper\build.ps1              build, then open paper\build\main.pdf
#   .\paper\build.ps1 -NoOpen      build only
#   .\paper\build.ps1 -Clean       remove the build output first (full rebuild)
#
# Needs the WSL instance Ubuntu-wsp-exactness with TeX Live (see paper/README.md). Any other instance with TeX Live
# and latexmk works too:  .\paper\build.ps1 -Distro <name>
param(
    [string]$Distro = "Ubuntu-wsp-exactness",
    [switch]$NoOpen,
    [switch]$Clean
)
$ErrorActionPreference = "Stop"

$here = $PSScriptRoot
$pdf = Join-Path $here "build\main.pdf"

# The paper folder as seen from inside WSL, for example /mnt/j/Github/looped-sha256-transformer/paper
$wslDir = (& wsl.exe -d $Distro -- wslpath -a ($here -replace '\\', '/')).Trim()
if ($LASTEXITCODE -ne 0 -or -not $wslDir) {
    Write-Error "WSL instance '$Distro' is not available (wsl --list --verbose shows the installed ones)."
}

if ($Clean) {
    & wsl.exe -d $Distro -- sh -c "cd '$wslDir' && latexmk -C >/dev/null 2>&1; rm -rf build"
}

Write-Host "Building in $Distro : $wslDir"
$started = Get-Date
& wsl.exe -d $Distro -- sh -c "cd '$wslDir' && sh build.sh > build.log 2>&1"
$code = $LASTEXITCODE
$log = Join-Path $here "build.log"

if ($code -ne 0) {
    Write-Host "Build FAILED (exit $code). Last lines of $log :" -ForegroundColor Red
    Get-Content $log -Tail 25
    exit $code
}

$warnings = Select-String -Path (Join-Path $here "build\main.log") -Pattern "Overfull|undefined|Warning: Citation" |
    Measure-Object | Select-Object -ExpandProperty Count
$pages = (& wsl.exe -d $Distro -- sh -c "pdfinfo '$wslDir/build/main.pdf' 2>/dev/null | sed -n 's/^Pages: *//p'").Trim()
$secs = [int]((Get-Date) - $started).TotalSeconds
Write-Host "OK: $pdf ($pages pages, $secs s, $warnings layout or citation warnings)" -ForegroundColor Green

if (-not $NoOpen) {
    Invoke-Item $pdf
}
