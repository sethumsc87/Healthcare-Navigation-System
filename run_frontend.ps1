$ErrorActionPreference = "Stop"
Push-Location "$PSScriptRoot\frontend"
try {
  .\run_frontend.ps1
}
finally {
  Pop-Location
}
