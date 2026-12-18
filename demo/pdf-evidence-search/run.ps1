param(
    [string]$DataRoot,
    [int]$Port = 8765
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
if (-not $DataRoot) {
    $common = git -C $repo rev-parse --path-format=absolute --git-common-dir
    if ($LASTEXITCODE -ne 0) { throw 'Could not determine the Git data root. Pass -DataRoot.' }
    $DataRoot = Split-Path -Parent $common
}
$python = Join-Path $DataRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
$oldModulePath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $repo 'src'
    & $python -B -X utf8 -m qpaf.pdf_evidence_demo --data-root $DataRoot --port $Port
    exit $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $oldModulePath
}
