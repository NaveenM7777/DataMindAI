# Run from the project root (PowerShell): powershell -ExecutionPolicy Bypass -File .\cleanup.ps1
Remove-Item app\agent_router.py, app\agent_tools.py -Force -ErrorAction SilentlyContinue
Write-Host "Old router and tools removed."
