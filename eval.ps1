# eval.ps1
# PowerShell launcher for the post-hoc contribution scoring driver (robustness.py).
#
# Usage: .\eval.ps1 <dataset> <partition> <method> [seed|all] [-Rounds 10]
#                   [-NumClients 4|20] [-Strategy fedavg|fedprox] [-ForceCpu]
# Example: .\eval.ps1 adult iid gtg_acc
# Example: .\eval.ps1 adultnoniid noniid l1o_priv 42 -ForceCpu
# Example: .\eval.ps1 celebanoniid noniid gtg_rob all -NumClients 4
#
# <dataset>    app folder name: adult, cifar, imdb, celeba, or the same + "noniid"
# <partition>  iid | noniid  (must match the dataset name's "noniid" suffix)
# <method>     {gtg,l1o}_{acc,loss,fair,fair_eo,rob,adv,adv_pgd,adv_cw,priv}
# [seed]       optional; defaults to "all" (loops 42, 107, 123, 2025, 9928)
#
# Reads checkpoints from ./420/<dataset>/<K>/<seed>/ (./420_fedprox for fedprox),
# so run training (run_experiments.ps1) first. Writes one file per seed:
#   results_<dataset>_<seed>_<method>_<strategy>.csv  (in the repo root)
# Re-running is resumable: rounds already present in the output CSV are skipped.

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("adult", "cifar", "imdb", "celeba",
                 "adultnoniid", "cifarnoniid", "imdbnoniid", "celebanoniid")]
    [string]$dataset,

    [Parameter(Mandatory = $true, Position = 1)]
    [ValidateSet("iid", "noniid")]
    [string]$partition,

    [Parameter(Mandatory = $true, Position = 2)]
    [ValidateSet("gtg_acc", "gtg_loss", "gtg_fair", "gtg_fair_eo", "gtg_rob",
                 "gtg_adv", "gtg_adv_pgd", "gtg_adv_cw", "gtg_priv",
                 "l1o_acc", "l1o_loss", "l1o_fair", "l1o_fair_eo", "l1o_rob",
                 "l1o_adv", "l1o_adv_pgd", "l1o_adv_cw", "l1o_priv")]
    [string]$method,

    [Parameter(Mandatory = $false, Position = 3)]
    [ValidateSet("all", "42", "107", "123", "2025", "9928")]
    [string]$seed = "all",

    [int]$Rounds = 10,

    [ValidateSet(0, 4, 20)]
    [int]$NumClients = 0,          # 0 = both K=20 and K=4

    [ValidateSet("fedavg", "fedprox")]
    [string]$Strategy = "fedavg",

    [switch]$ForceCpu              # sets FLR_FORCE_CPU=1 (recommended for *_priv and *_adv_cw)
)

$ErrorActionPreference = "Stop"

$isNoniid = $dataset.EndsWith("noniid")
if (($partition -eq "noniid") -ne $isNoniid) {
    Write-Host "[ERROR] partition '$partition' does not match dataset '$dataset'"
    exit 1
}

# robustness.py imports the app packages (e.g. adult.adult.task) and reads ./420
# relative to the working directory, so always run from the repo root.
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# --- Virtualenv + deps ---
if (-not (Test-Path ".\.venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}
$venv_python = ".\.venv\Scripts\python.exe"
& $venv_python -m pip install --upgrade pip *> $null
& $venv_python -m pip install -r requirements.txt *> $null

if ($ForceCpu) { $env:FLR_FORCE_CPU = "1" }
$env:TF_ENABLE_ONEDNN_OPTS = "0"
$env:TF_DETERMINISTIC_OPS = "1"

$SEEDS = if ($seed -eq "all") { @(42, 107, 123, 2025, 9928) } else { @([int]$seed) }

$failed = @()
foreach ($s in $SEEDS) {
    Write-Host "Running: dataset=$dataset partition=$partition method=$method seed=$s strategy=$Strategy"

    $env:seed = "$s"
    $env:GLOBAL_SEED = "$s"
    $env:PYTHONHASHSEED = "$s"

    $pyArgs = @("robustness.py",
                "--dataset=$dataset", "--partition=$partition",
                "--num_rounds=$Rounds", "--seed=$s",
                "--method=$method", "--strategy=$Strategy")
    if ($NumClients -ne 0) { $pyArgs += "--num_clients=$NumClients" }

    & $venv_python @pyArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] robustness.py failed for seed $s"
        $failed += $s
    }
}

if ($failed.Count -gt 0) {
    Write-Host "Finished with failures for seeds: $($failed -join ', ')"
    exit 1
}
Write-Host "Evaluation completed."
