$ErrorActionPreference = 'Stop'

$output = '..\Concise_Training_Deployment_Report_Final.pdf'

python .\make_concise_assets.py

if (Get-Command latexmk -ErrorAction SilentlyContinue) {
    latexmk -pdf -interaction=nonstopmode -halt-on-error concise_report.tex
} elseif (Get-Command tectonic -ErrorAction SilentlyContinue) {
    tectonic concise_report.tex --keep-logs --keep-intermediates
} elseif (Test-Path '.tools\tectonic\tectonic.exe') {
    .\.tools\tectonic\tectonic.exe concise_report.tex --keep-logs --keep-intermediates
} else {
    throw 'Neither latexmk nor tectonic is installed.'
}

Copy-Item concise_report.pdf $output -Force
Write-Host "Created $output"
