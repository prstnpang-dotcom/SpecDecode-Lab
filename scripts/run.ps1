param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot -Parent
$env:PYTHONPATH=Join-Path $projectRoot 'src'
$env:HF_HOME=Join-Path $projectRoot '.cache\huggingface'
$env:PIP_CACHE_DIR=Join-Path $projectRoot '.cache\pip'
$env:TEMP=Join-Path $projectRoot '.cache\tmp'
$env:TMP=$env:TEMP
& (Join-Path $projectRoot '.venv\Scripts\python.exe') -m specdecode_lab @Arguments
exit $LASTEXITCODE
