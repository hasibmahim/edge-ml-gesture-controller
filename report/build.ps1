# Rebuild figures, numbers and the PDF, then render page previews to report/preview/.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
python report/figures/make_figures.py | Select-Object -Last 3
python report/figures/make_diagrams.py
Set-Location "$root\report"
$tect = "$env:USERPROFILE\tools\tectonic\tectonic.exe"
& $tect -X compile main.tex 2>&1 | Where-Object { $_ -match '^error|Overfull|Writing' }
New-Item -ItemType Directory -Force preview | Out-Null
python -c "import pymupdf,sys; d=pymupdf.open('main.pdf'); [p.get_pixmap(dpi=70).save('preview/page%02d.png'%(i+1)) for i,p in enumerate(d)]; print(len(d),'pages')"
