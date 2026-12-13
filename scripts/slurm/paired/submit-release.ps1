param(
    [Parameter(Mandatory)][string]$Login,
    [Parameter(Mandatory)][string]$Benchmarks
)
$ErrorActionPreference = 'Stop'
if ($Benchmarks -notmatch '^/[a-zA-Z0-9/_.-]+$' -or $Login -notmatch '^[a-zA-Z0-9_.-]+@[a-zA-Z0-9.-]+$') {
    throw 'Expected a Slurm user@host and an absolute benchmark directory.'
}
$packet = (Resolve-Path (Join-Path $PSScriptRoot '../../../build/paired-oss130-pro140.tar.gz')).Path
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $packet).Hash.ToLowerInvariant()
$run = "$Benchmarks/paired-oss130-pro140-$($digest.Substring(0,12))"
& ssh $Login "umask 077 && mkdir -p '$run' && test ! -f '$run/results/smoke.job' && test ! -f '$run/results/full.job'"
if ($LASTEXITCODE -ne 0) { throw 'Slurm authentication failed or the release array has already been submitted.' }
& scp $packet "${Login}:${run}/packet.tar.gz"
if ($LASTEXITCODE -ne 0) { throw 'The private source transfer did not finish.' }
& ssh -t $Login "set -eu; cd '$run'; umask 077; echo '$digest  packet.tar.gz' | sha256sum -c -; tar -xzf packet.tar.gz; BENCH_ROOT='$Benchmarks/Epzero' bash prepare.sh"
if ($LASTEXITCODE -ne 0) { throw "Check the preparation output and receipts under $run/results." }
Write-Output "Slurm submission receipts and future results: $run/results"
