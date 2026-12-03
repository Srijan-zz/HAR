# Run the full Phase 2 comparison from the project root.
python phases/phase2/run_phase2.py --all
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
