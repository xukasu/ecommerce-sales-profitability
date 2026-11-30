[CmdletBinding(DefaultParameterSetName = 'Ask')]
param(
    [string]$Python = 'python',
    [switch]$FromClipboard,
    [Parameter(ParameterSetName = 'Ask')]
    [string]$Question,
    [Parameter(Mandatory, ParameterSetName = 'Evaluate')]
    [switch]$Evaluate
)

$ErrorActionPreference = 'Stop'
$pythonArguments = @('-m', 'assistant')
if ($Evaluate) {
    $pythonArguments[1] = 'assistant.evaluate'
}
if ($PSBoundParameters.ContainsKey('Question')) {
    $pythonArguments += @('--question', $Question)
}

$previousKey = $env:OPENAI_API_KEY
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ($FromClipboard) {
        $null = Read-Host 'Copy your OpenAI API key, return here, and press Enter'
        $key = ([string](Get-Clipboard -Raw)).Trim()
        if ($key -cnotmatch '\Ask-[A-Za-z0-9_-]+\z') {
            throw 'The clipboard needs to contain one complete OpenAI secret key.'
        }
        $env:OPENAI_API_KEY = $key
    }
    & $Python @pythonArguments
    $exitCode = $LASTEXITCODE
} finally {
    $env:OPENAI_API_KEY = $previousKey
    Pop-Location
}
exit $exitCode
