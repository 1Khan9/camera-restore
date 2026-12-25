# Build the Windows Camera Restore Setup.exe (small installer/launcher).
param(
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

if (-not $Python) {
    $found = $null
    if (Get-Command "py" -ErrorAction SilentlyContinue) {
        & py -3.12 -c "import tkinter" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $found = "py -3.12" }
    }
    if (-not $found) {
        $cmd = Get-Command "python" -ErrorAction SilentlyContinue
        if ($cmd) {
            & $cmd.Source -c "import sys, tkinter; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $found = $cmd.Source }
        }
    }
    if (-not $found) {
        throw "No Python 3.12 with tkinter found. Pass -Python with the full path to python.exe."
    }
    $Python = $found
}

$pyExe = ""
$pyArgs = @()
if ($Python -eq "py -3.12") {
    $pyExe = "py"
    $pyArgs = @("-3.12")
} else {
    if (-not (Test-Path -LiteralPath $Python)) {
        $cmd = Get-Command $Python -ErrorAction SilentlyContinue
        if (-not $cmd) { throw "Python not found: $Python" }
        $pyExe = $cmd.Source
    } else {
        $pyExe = $Python
    }
}

$build = Join-Path $Root "build"
$venv = Join-Path $build "build-venv"
New-Item -ItemType Directory -Force -Path $build | Out-Null
if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    & $pyExe @pyArgs -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create build venv" }
}
$vpy = Join-Path $venv "Scripts\python.exe"
& $vpy -m pip install --disable-pip-version-check -q --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& $vpy -m pip install --disable-pip-version-check -q "pyinstaller==6.22.3" "certifi>=2024.2.2" "setuptools>=68" "wheel" "pillow>=11"
if ($LASTEXITCODE -ne 0) { throw "build dependencies failed" }

& $vpy (Join-Path $Root "scripts\generate_icons.py")
if ($LASTEXITCODE -ne 0) { throw "icon generation failed" }

$wheelhouse = Join-Path $build "wheelhouse"
if (Test-Path $wheelhouse) { Remove-Item -Recurse -Force $wheelhouse }
New-Item -ItemType Directory -Force -Path $wheelhouse | Out-Null
& $vpy -m pip wheel --disable-pip-version-check -q --no-deps --wheel-dir $wheelhouse $Root
if ($LASTEXITCODE -ne 0) { throw "wheel build failed" }
$wheel = Get-ChildItem (Join-Path $wheelhouse "camera_restore-*.whl") | Select-Object -First 1
if (-not $wheel) { throw "wheel not found" }
Write-Host ("Built wheel: " + $wheel.FullName)

$work = Join-Path $build "pyinstaller"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Force -Path $work | Out-Null
$dist = Join-Path $Root "dist"
$oldExe = Join-Path $dist "Camera Restore Setup.exe"
if (Test-Path $oldExe) { Remove-Item -Force $oldExe }
$oldZip = Join-Path $dist "CameraRestore-Setup-Windows.exe"
if (Test-Path $oldZip) { Remove-Item -Force $oldZip }

$argsList = @(
    "-m", "PyInstaller",
    "--noconfirm", "--clean", "--onefile", "--windowed",
    "--name", "Camera Restore Setup",
    "--icon", (Join-Path $Root "installer\AppIcon.ico"),
    "--paths", (Join-Path $Root "src"),
    "--workpath", (Join-Path $work "work"),
    "--specpath", $work,
    "--distpath", $dist,
    "--add-data", ($wheel.FullName + ";wheels"),
    "--add-data", ((Join-Path $Root "src\camera_restore\assets") + ";camera_restore\assets"),
    "--add-data", ((Join-Path $Root "installer\AppIcon.ico") + ";resources"),
    "--add-data", ((Join-Path $Root "installer\AppIcon.icns") + ";resources"),
    "--collect-data", "certifi",
    "--exclude-module", "torch", "--exclude-module", "diffusers", "--exclude-module", "cv2",
    "--exclude-module", "numpy", "--exclude-module", "PIL", "--exclude-module", "transformers",
    "--exclude-module", "huggingface_hub", "--exclude-module", "safetensors",
    (Join-Path $Root "installer\entry.py")
)
& $vpy @argsList
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$built = Join-Path $dist "Camera Restore Setup.exe"
if (-not (Test-Path $built)) { throw "Built exe not found" }
Copy-Item -Force $built (Join-Path $dist "CameraRestore-Setup-Windows.exe")
& $built --version
if ($LASTEXITCODE -ne 0) { throw "version check failed" }
& $built --diag
if ($LASTEXITCODE -ne 0) { throw "diagnostic check failed" }
Get-ChildItem $dist | Format-Table Name, Length
Write-Host ("Built: " + (Join-Path $dist "CameraRestore-Setup-Windows.exe"))
