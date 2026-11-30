# envs (not moved: venvs hold absolute paths)
- `wsl_env.sh` – source first in every WSL shell; redirects HOME/caches into the project.
- `win-p1` – Windows venv, CPU-only (E01 + tests).
- `sapien` – Windows, SAPIEN stereo depth (E04, E06 scene generation).
- `robo3r` – Windows, Robo3R (E05). Deleted 2026-11-29 (see the cleanup entry at the end of `docs/experiments/RESULTS.md`); `viz/` skips the E05 case export without it.
- `r4_torch` – Windows, torch 2.7 + cu126, depth-restoration models (E06).
- `hfcli` – `hf` command line for downloads.
- Adapt3R's own WSL venv: `third_party/Adapt3R/.venv` (torch 2.4 + cu121; E02, E03).
