# E09_demo_audit

- **Question:** Are the MimicGen D1 demonstrations precise enough at pre-contact alignment (entry-plane crossing) that later policy failures could be attributed to perception? Threading D1 (main), Square D1 (secondary). Offline, no training.
- **Phase / status:** prelim · done (see docs/experiments/README.md; main session updates it)
- **Env:** `third_party/Adapt3R/.venv` (WSL, `MUJOCO_GL=glx`) for `extract.py`; `envs/win-p1` (Windows) or the same venv for `analyze.py` and the test.
- **How to run:** see [REPORT.md §8](REPORT.md).
- **Code:** metric module `src/lodsampling/entry_plane.py` (pure numpy + two sim state extractors, reusable for policy rollouts), test `tests/test_entry_plane.py`; `extract.py` (replay every demo state, dump per-frame geometry + contacts), `analyze.py` (events, sensitivity, slip, tables, figures), `probe.py` (one-off model/dataset check).
- **Outputs:** `tables.md`, `figs/` here; per-frame npz and per-demo csv in `runs/E09_demo_audit/` (gitignored).
- **Conclusion:** [REPORT.md](REPORT.md)
