$ErrorActionPreference = 'Stop'

Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $artifacts = 'spectrum_encoder_module/artifacts'
    $dataset = 'enveda-CASMI26-molecule-id-mass-spectra'
    $env:OMP_NUM_THREADS = '2'
    $env:MKL_NUM_THREADS = '2'
    $env:OPENBLAS_NUM_THREADS = '1'

    $experimentArguments = @(
        '-X', 'utf8', '-u', '-m', 'spectrum_encoder_module.wide_native_experiment',
        '--output', "$artifacts/mist_native_wide_10h",
        '--raw-cache', "$artifacts/mist_distill_expand",
        '--pairs', "$artifacts/mist_raw_residual_10h",
        '--teacher', "$artifacts/mist_raw_residual_10h/final_encoder.ckpt",
        '--data', "$dataset/train.parquet",
        '--unlabeled-data', "$dataset/test.parquet",
        '--prior', "$artifacts/mist_casmi_9h",
        '--hours', '10'
    )
    & $python @experimentArguments
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
