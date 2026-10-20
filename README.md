# CS771 LoD point-sampling project

Entry points: [docs/experiments.md](docs/experiments/README.md) (experiment index), [docs/RESULTS.md](docs/experiments/RESULTS.md), [docs/DECISIONS.md](docs/idea_exploration/DECISIONS.md).
Interactive result viewer (local site, E01–E06): [viz/README.md](viz/README.md).

```
docs/          plans, decisions, results log, literature (docs/lit/)
src/lodsampling/   reusable sampler library (tests in tests/)
viz/           local interactive result viewer (build_data.py -> site/data, gitignored)
experiments/E0x_*/ one folder per experiment: scripts, README/REPORT, figures, small csv
runs/<ID>/     big outputs: logs, checkpoints, npz (gitignored)
scripts/setup/ environment install / download scripts
envs/ data/ third_party/   NOT moved (venvs and scripts hard-code these paths; gitignored)
.cache/ .wslhome/ tmp/ tools/   infrastructure (HOME/caches are redirected here, see envs/wsl_env.sh)
```

Rules: all writes stay inside this folder. In WSL, `source envs/wsl_env.sh` first. Variants of a method = a git branch or a config option, not a copied folder.
Run tests: `PYTHONPATH=src pytest tests` (see `tests/conftest.py`).
