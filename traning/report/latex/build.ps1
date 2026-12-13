$ErrorActionPreference = 'Stop'
python make_numbers.py
python sync_assets.py
python make_todo_list.py
python check_numbers.py
if (Get-Command latexmk -ErrorAction SilentlyContinue) {
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
} elseif (Get-Command tectonic -ErrorAction SilentlyContinue) {
    tectonic main.tex
} elseif (Test-Path '.tools\tectonic\tectonic.exe') {
    .\.tools\tectonic\tectonic.exe main.tex --keep-logs --keep-intermediates
} else {
    throw 'Neither latexmk nor tectonic is installed.'
}
Copy-Item main.pdf ..\FYP_Report.pdf -Force
