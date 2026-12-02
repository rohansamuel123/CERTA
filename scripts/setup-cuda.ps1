param(
    [ValidateSet("automatic", "winget")]
    [string]$Method = "automatic"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw "Winget is required to install CUDA and CMake."
}

winget install --id Kitware.CMake --exact --accept-package-agreements --accept-source-agreements
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --override "--wait --quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" --accept-package-agreements --accept-source-agreements
winget install --id Nvidia.CUDA --exact --accept-package-agreements --accept-source-agreements

$cudaCandidates = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending
if ($cudaCandidates) {
    $cuda = $cudaCandidates[0].FullName
    $buildTools = Get-ChildItem "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools" -Directory -ErrorAction SilentlyContinue
    if ($buildTools) {
        $target = Join-Path $buildTools.FullName "MSBuild\Microsoft\VC\v170\BuildCustomizations"
        $source = Join-Path $cuda "extras\visual_studio_integration\MSBuildExtensions"
        Start-Process -FilePath powershell.exe -Verb RunAs -Wait -ArgumentList @(
            "-NoProfile",
            "-Command",
            "New-Item -ItemType Directory -Force -Path '$target' | Out-Null; Copy-Item -Path '$source\*' -Destination '$target' -Force -Recurse"
        )
    }
}

Write-Host "Reopen the terminal, then run scripts/build-cuda.ps1."
