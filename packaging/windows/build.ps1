# Build the one-click Windows app: dist\EditTextKeepFont-<version>-windows-x64.zip
#
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1
#
# Needs: Python 3.9+ and Tesseract installed (winget install UB-Mannheim.TesseractOCR,
# or choco install tesseract). Tesseract and the high-accuracy English model are
# bundled, so people who download the app need nothing else.
param(
    [string]$Python = "python",
    [string]$Tesseract = "C:\Program Files\Tesseract-OCR"
)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path "$PSScriptRoot\..\.."
Set-Location $Root
# short path: deep folders hit Windows' path-length limit inside the venv
$Build = Join-Path ([System.IO.Path]::GetTempPath()) "etkf-build"
Remove-Item -Recurse -Force $Build, "dist\EditTextKeepFont" -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $Build | Out-Null

# 1. clean build environment
& $Python -m venv "$Build\venv"
$Py = "$Build\venv\Scripts\python.exe"
& $Py -m pip install -q --upgrade pip
& $Py -m pip install -q . pyinstaller
if ($LASTEXITCODE) { throw "pip install failed" }
$Version = & $Py -c "import edit_text_keep_font as e; print(e.__version__)"

# 2. Tesseract runtime only (no training tools), plus the high-accuracy English model
$Tess = "$Build\tesseract"
New-Item -ItemType Directory -Force "$Tess\tessdata" | Out-Null
if (-not (Test-Path "$Tesseract\tesseract.exe")) { throw "Tesseract not found in $Tesseract" }
Copy-Item "$Tesseract\tesseract.exe" $Tess
Copy-Item "$Tesseract\*.dll" $Tess
& $Py -m edit_text_keep_font.ocr_model "$Tess\tessdata"
if ($LASTEXITCODE) { throw "model download failed" }
foreach ($f in "LICENSE", "AUTHORS") { if (Test-Path "$Tesseract\doc\$f") { Copy-Item "$Tesseract\doc\$f" "$Tess\$f.txt" } }

# 3. icon + PyInstaller (one folder: starts fast, fewer antivirus false alarms)
& $Py packaging\windows\make_icon.py | Out-Null
& $Py -m PyInstaller --noconfirm --clean --onedir --console `
    --name EditTextKeepFont --icon "$Root\packaging\windows\icon.ico" `
    --distpath "$Root\dist" --workpath "$Build\pyi" --specpath "$Build" `
    --collect-data edit_text_keep_font `
    --exclude-module tkinter --exclude-module matplotlib `
    "$Root\packaging\windows\launcher.py"
if ($LASTEXITCODE) { throw "PyInstaller failed" }
$App = "dist\EditTextKeepFont"
# Tesseract goes next to the exe as-is (passing it through PyInstaller copies its DLLs twice)
Copy-Item -Recurse $Tess "$App\tesseract"
# OpenCV's video module isn't used: drop its 39 MB ffmpeg DLL
Remove-Item "$App\_internal\cv2\opencv_videoio_ffmpeg*.dll" -ErrorAction SilentlyContinue

# 4. readme + licenses next to the exe, then zip
Copy-Item LICENSE, THIRD_PARTY_NOTICES.md $App
@"
Edit Text Keep Font $Version

Double-click EditTextKeepFont.exe. Your browser opens the editor.
Keep the black window open while you use it; close it to quit.
Your files stay on this computer.

Windows may show "Windows protected your PC" the first time, because the app
isn't signed. Click "More info", then "Run anyway".

Help and source: https://github.com/smaffan21/edit-text-keep-font
"@ | Set-Content -Encoding utf8 "$App\README.txt"
$Zip = "dist\EditTextKeepFont-$Version-windows-x64.zip"
Remove-Item $Zip -ErrorAction SilentlyContinue
Compress-Archive -Path $App -DestinationPath $Zip -CompressionLevel Optimal
"Built $Zip ({0:N0} MB)" -f ((Get-Item $Zip).Length / 1MB)
