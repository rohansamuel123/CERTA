$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmake) {
    $pythonCMake = Join-Path $env:LOCALAPPDATA "Packages"
}

$cudaPath = $env:CUDA_PATH
if (-not $cudaPath) {
    $candidate = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($candidate) { $env:CUDA_PATH = $candidate.FullName }
}
$env:CUDA_PATH_V13_5 = $env:CUDA_PATH
$env:CERTA_CUDA_DLL_DIR = Join-Path $env:CUDA_PATH "bin\x64"

$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if (-not $nvcc -and $env:CUDA_PATH) {
    $nvcc = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
    if (Test-Path $nvcc) { $env:Path = "$(Split-Path $nvcc);$env:Path" }
}
if (-not (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
    throw "NVCC is unavailable. Run scripts/setup-cuda.ps1 and reopen the terminal."
}

python -m cmake -S . -B build/cuda -DCERTA_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=native" "-DCMAKE_CUDA_COMPILER=$(Join-Path $env:CUDA_PATH 'bin\nvcc.exe')" "-DCUDAToolkit_ROOT=$env:CUDA_PATH" -DCMAKE_BUILD_TYPE=Release
python -m cmake --build build/cuda --config Release
python -m certa.cli system-info
