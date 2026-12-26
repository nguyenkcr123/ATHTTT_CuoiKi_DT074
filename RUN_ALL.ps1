$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python -B -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Integrity tests failed' }
python -u scripts/prepare_data.py
if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed' }
python -u scripts/run_checked.py
if ($LASTEXITCODE -ne 0) { throw 'Training or evaluation failed' }
python scripts/operating_points.py
if ($LASTEXITCODE -ne 0) { throw 'Operating-point analysis failed' }
python scripts/explain_model.py
if ($LASTEXITCODE -ne 0) { throw 'Coefficient export failed' }
python scripts/validate_robustness.py
if ($LASTEXITCODE -ne 0) { throw 'Formatting robustness validation failed' }
python scripts/build_report.py
if ($LASTEXITCODE -ne 0) { throw 'Report creation failed' }
python scripts/verify_results.py
if ($LASTEXITCODE -ne 0) { throw 'Saved predictions do not match reported metrics' }
python scripts/verify_checkpoints.py
if ($LASTEXITCODE -ne 0) { throw 'Restored checkpoint scores differ from saved predictions' }
python scripts/package_evidence.py
if ($LASTEXITCODE -ne 0) { throw 'Artifact fingerprinting failed' }
Write-Output 'Done. Open results/report.html'
