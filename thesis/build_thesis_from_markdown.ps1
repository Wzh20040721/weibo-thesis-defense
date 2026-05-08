param(
    [switch]$SkipPdf,
    [string]$BuildDir = "build"
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$generatedDir = Join-Path $scriptDir "generated"
$scriptPath = Join-Path $scriptDir "scripts\\prepare_markdown_thesis.py"
$classDir = (Resolve-Path (Join-Path $scriptDir "..\\bjfuthesis")).Path
$originalTexinputs = $env:TEXINPUTS
$scriptExitCode = 0

function Invoke-External {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Command,
        [string[]]$Arguments = @()
    )

    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Command $($Arguments -join ' ')"
    }
}

New-Item -ItemType Directory -Force -Path $generatedDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $scriptDir $BuildDir) | Out-Null

Push-Location $scriptDir
try {
    Write-Host "[1/3] Preparing thesis-side generated sources..."
    Invoke-External -Command "python" -Arguments @($scriptPath, "--output-dir", $generatedDir)

    Write-Host "[2/3] Converting Markdown body to LaTeX with pandoc..."
    Invoke-External -Command "pandoc" -Arguments @(
        ".\\generated\\body.md",
        "--from",
        "markdown+raw_tex+tex_math_dollars+tex_math_single_backslash+tex_math_double_backslash+pipe_tables+table_captions",
        "--to",
        "latex",
        "--biblatex",
        "--top-level-division=chapter",
        "--wrap=none",
        "--output",
        ".\\generated\\body.tex"
    )

    if ($SkipPdf) {
        Write-Host "Prepared frontmatter/body assets in $generatedDir"
    }
    else {
        Write-Host "[3/3] Compiling PDF with xelatex + biber..."
        $texinputsParts = @($scriptDir, $classDir)
        if ($originalTexinputs) {
            $texinputsParts += $originalTexinputs
        }
        $env:TEXINPUTS = ($texinputsParts -join ";")

        $xelatexArgs = @(
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            "-output-directory=$BuildDir",
            ".\\thesis_final_from_markdown.tex"
        )
        $biberArgs = @(
            "--output-directory=$BuildDir",
            "thesis_final_from_markdown"
        )

        Invoke-External -Command "xelatex" -Arguments $xelatexArgs
        Invoke-External -Command "biber" -Arguments $biberArgs
        Invoke-External -Command "xelatex" -Arguments $xelatexArgs
        Invoke-External -Command "xelatex" -Arguments $xelatexArgs
    }
}
catch {
    Write-Error $_
    $scriptExitCode = 1
}
finally {
    $env:TEXINPUTS = $originalTexinputs
    Pop-Location
}

exit $scriptExitCode
