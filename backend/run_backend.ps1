$ErrorActionPreference = "Stop"

function Get-Python312Exe {
  try {
    $exe = (& py -3.12 -c "import sys; print(sys.executable)").Trim()
    if ($LASTEXITCODE -eq 0 -and $exe -and (Test-Path $exe)) {
      return $exe
    }
  }
  catch {}

  $fallback = "C:\Users\sethu\AppData\Local\Programs\Python\Python312\python.exe"
  if (Test-Path $fallback) {
    return $fallback
  }
  return $null
}

$Py312Exe = Get-Python312Exe
if ($null -eq $Py312Exe) {
  throw "Python 3.12 was not found. Install Python 3.12 and verify with 'py -3.12 --version'."
}

if (-not (Test-Path ".venv")) {
  & $Py312Exe -m venv .venv
}

$PyExe = Join-Path $PWD ".venv\Scripts\python.exe"
if (-not (Test-Path $PyExe)) {
  throw "Virtual environment python not found at $PyExe"
}

$VenvVer = (& $PyExe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')").Trim()
if ($VenvVer -ne "3.12") {
  Remove-Item -Recurse -Force ".venv"
  & $Py312Exe -m venv .venv
  $PyExe = Join-Path $PWD ".venv\Scripts\python.exe"
}

$DepsStamp = Join-Path $PWD ".venv\.deps_installed"
if (-not (Test-Path $DepsStamp)) {
  & $PyExe -m pip install -r requirements.txt
  Set-Content -Path $DepsStamp -Value "ok" -Encoding ascii
}

& $PyExe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
