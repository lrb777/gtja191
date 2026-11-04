param([string]$CondaExecutable)

# Dot-source this file to keep Conda's shell function in the current terminal:
# . .\scripts\activate_tslib.ps1
$gtjaPreviousErrorPreference = $ErrorActionPreference
$ErrorActionPreference = 'Stop'
try {
    $gtjaProjectRoot = Split-Path -Parent $PSScriptRoot
    $gtjaCandidates = @()
    if ($CondaExecutable) { $gtjaCandidates += $CondaExecutable }
    if ($env:CONDA_EXE) { $gtjaCandidates += $env:CONDA_EXE }
    $gtjaCondaCommand = Get-Command conda.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($gtjaCondaCommand) { $gtjaCandidates += $gtjaCondaCommand.Source }
    foreach ($gtjaUserDirectory in @($env:USERPROFILE, $env:LOCALAPPDATA, $env:ProgramData)) {
        if (-not $gtjaUserDirectory) { continue }
        foreach ($gtjaDistribution in @('anaconda3', 'miniconda3', 'miniforge3', 'mambaforge')) {
            $gtjaCandidates += Join-Path $gtjaUserDirectory ($gtjaDistribution + '\Scripts\conda.exe')
        }
    }
    $gtjaCondaExe = $gtjaCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (-not $gtjaCondaExe) {
        throw 'Conda was not found. Install Anaconda/Miniconda, or pass -CondaExecutable with its conda.exe path.'
    }

    $gtjaHook = & $gtjaCondaExe 'shell.powershell' 'hook'
    if ($LASTEXITCODE -ne 0 -or -not $gtjaHook) { throw 'Conda PowerShell initialization failed.' }
    ($gtjaHook | Out-String) | Invoke-Expression
    conda activate tslib
    if ($LASTEXITCODE -ne 0) { throw 'Conda could not activate tslib. Check that the environment exists on this computer.' }
    if ($env:CONDA_DEFAULT_ENV -ne 'tslib' -or -not $env:CONDA_PREFIX) {
        throw 'Could not activate tslib. This computer must have a Conda environment named tslib.'
    }
    $gtjaPythonPath = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
    $gtjaExpectedPython = Join-Path $env:CONDA_PREFIX 'python.exe'
    if ([IO.Path]::GetFullPath($gtjaPythonPath) -ne [IO.Path]::GetFullPath($gtjaExpectedPython)) {
        throw 'Python still resolves outside the tslib environment.'
    }
    Set-Location -LiteralPath $gtjaProjectRoot
    Write-Host ('Environment: ' + $env:CONDA_DEFAULT_ENV)
    Write-Host ('Python: ' + $gtjaPythonPath)
    Write-Host ('Project: ' + $gtjaProjectRoot)
} finally {
    $ErrorActionPreference = $gtjaPreviousErrorPreference
}
