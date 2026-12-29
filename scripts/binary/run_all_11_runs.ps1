[CmdletBinding()]
param([string]$Seeds = "42,43,44", [int]$TanEpochs = 12, [int]$TransformerEpochs = 5, [int]$BatchSize = 16)
$ErrorActionPreference = "Stop"

function Invoke-BinaryPython {
    & python @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python failed with exit code $LASTEXITCODE running $args"
    }
}

Push-Location (Join-Path $PSScriptRoot "..\..")
try {
    Invoke-BinaryPython -c "import torch; from packaging.version import Version; assert Version(torch.__version__.split('+')[0]) >= Version('2.7') and torch.cuda.is_available() and Version(torch.version.cuda) >= Version('12.8') and torch.cuda.is_bf16_supported(), 'Use PyTorch >=2.7 with CUDA >=12.8 and a BF16 GPU'; a = torch.randn(64,64,device='cuda',dtype=torch.bfloat16); assert torch.isfinite(a @ a).all(); print(torch.cuda.get_device_name(), torch.__version__)"
    if (-not (Test-Path -LiteralPath "data/binary_v1/dataset_stats.json")) {
        Invoke-BinaryPython scripts/binary/build_binary_dataset.py
    }
    Invoke-BinaryPython -m src.binary.gips_extractor --skip-existing --batch-size $BatchSize
    Invoke-BinaryPython scripts/binary/train_tan_baselines.py --skip-existing --epochs $TanEpochs --seeds $Seeds
    Invoke-BinaryPython scripts/binary/train_transformer_suite.py --skip-existing --epochs $TransformerEpochs --seeds $Seeds --batch-size $BatchSize
    Invoke-BinaryPython scripts/binary/summarize_hypothesis_chain.py
} finally {
    Pop-Location
}
