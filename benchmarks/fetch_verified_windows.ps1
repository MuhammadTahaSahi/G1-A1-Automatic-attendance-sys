param([Parameter(Mandatory=$true)][string]$Uri, [Parameter(Mandatory=$true)][string]$OutFile)
$ErrorActionPreference = 'Stop'
# Windows uses its certificate store and validates HTTPS. No TLS bypass.
Invoke-WebRequest -Uri $Uri -OutFile $OutFile -TimeoutSec 90
