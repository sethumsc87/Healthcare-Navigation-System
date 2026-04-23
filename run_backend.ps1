$ErrorActionPreference = "Stop"
Push-Location "$PSScriptRoot\backend"
try {
  .\run_backend.ps1
}
finally {
  Pop-Location
}
