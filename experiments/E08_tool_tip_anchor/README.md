# E08_tool_tip_anchor

- **Question:** Does an anchor at the held tool's tip, from ONE grasp-time object-pose estimate carried with the end effector, reach the critical geometry that E07's current/future-EE anchors miss? How sensitive is it to the grasp-time estimate, and what happens after release? Offline, no training (follow-up of E07 REPORT §6.2).
- **Phase / status:** prelim · done (see docs/experiments/README.md)
- **Env:** `third_party/Adapt3R/.venv` (WSL, `MUJOCO_GL=glx`) for `tool_points.py`, `gripper_state.py`, `export_tail.py`; `envs/win-p1` (Windows, CPU) for `evaluate.py`, `summarize.py`.
- **How to run:** see [REPORT.md §7](REPORT.md). Needs E07's clouds in `runs/E07_temporal_anchor/clouds/`.
- **Code:** `tool_points.py` (tool point in the object frame → `tool_points.json`), `gripper_state.py` (finger opening per frame, for the release test), `export_tail.py` (Square frames after closest approach, E07 rendering), `evaluate.py` (imports E07's `evaluate.py` for metrics and the goal anchor), `summarize.py` (imports E07's table helpers).
- **Outputs:** `tables.md`, `tool_points.json` here; csvs, gripper arrays and tail clouds in `runs/E08_tool_tip_anchor/` (gitignored, 33 MB).
- **Conclusion:** [REPORT.md](REPORT.md)
