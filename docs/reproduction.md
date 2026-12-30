# Reproduction and local deployment

1. Verify the upstream dataset's specific terms and publisher permissions independently. The historical acquisition procedure is in [original_prepare_data.py](original_prepare_data.py). It writes `data/`; the staged runners expect the original four CSVs in `dataset/`. Use an authorized local copy of the exact original snapshot. The historical script may not regenerate byte-identical files if the upstream commit or package versions differ.
2. Read `src/data_validation.py`: Phase 2 checks the recorded snapshot and Phase 3 refuses snapshot warnings. Never bypass that guard to claim reproduction. If the data differs, treat this as a new experiment, update the provenance and validation policy deliberately, and do not claim the historical benchmark.
3. Install the dependencies in an isolated environment. Refer to `benchmarks/summary.json` for recorded scientific versions.
4. Run `python run_phase2.py`, then `python run_phase3.py`, `python run_phase4.py` through `python run_phase9.py` in order. Review each receipt; if Hindi word clouds need repair, use `python repair_phase3_wordclouds.py` (requires the local font and browser if Pillow RAQM is unavailable).
5. After successful training/evaluation and deployment preflight, `python run_phase10.py` launches the local interface. The app checks its local receipt and fitted artifact hashes. Keep all generated data and artifact directories untracked.
6. Notebooks 01–10 display saved local experiment evidence and include visible source implementations. In a code-only clone some cells require the local artifact tree. Notebook 00 works with the aggregate public benchmark only. Clear outputs again before committing notebooks after local use.

The private academic reporting, manual records and full course ZIP are intentionally outside this public repository. Review the original project separately if submitting coursework.
