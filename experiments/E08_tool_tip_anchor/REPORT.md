# E08 · Tool-tip anchor carried with the end effector (Threading / Square, no training)

2026-10-20 · follow-up of [E07 REPORT §6.2](../E07_temporal_anchor/REPORT.md) at RW's request · code `experiments/E08_tool_tip_anchor/` · clouds: E07's (`runs/E07_temporal_anchor/clouds/`) + 26 Square tail frames (`runs/E08_tool_tip_anchor/clouds_tail/`) · per-frame csvs `runs/E08_tool_tip_anchor/` (33 MB) · all tables [tables.md](tables.md)

**Type: frozen.**

## 0. Verdict

**One grasp-time estimate of the held object's pose, carried with the end effector, puts the anchor on the needle tip and gives what E07's future-EE anchor could not.** At N = 512 on the full 128 px cloud, with an 8 cm ball and a 50 % global quota:

| Threading | tip_r08 | now_r08 | goal_r08 | now+goal_r08 | centroid_r08 |
|---|---|---|---|---|---|
| align | 0.92 | 0.22 | 0.82 | 0.91 | 0.98 |
| insert | 0.94 | 0.18 | 0.93 | 0.97 | 0.99 |
| transport | 0.34 | 0.13 | – | – | – |

- **Align / insert:** the tip anchor alone is about as good as the goal anchors and about 4–5× the current-EE anchor. Needle-tip and ring-rim coverage are 0.97–1.00, against 0.01–0.07 for the current-EE anchor.
- **Transport:** the tip anchor alone gets 0.34, because the ring is still far away. Combined with the goal, `tip+goal_r08` gets **0.98 vs 0.81 for now+goal**, the best non-oracle result in transport. The tip ball covers the needle (0.93) and its tip (1.00); the goal ball covers the ring.

**Square.** At transport, tip+goal is 0.95 vs now+goal 0.83. At align / insert the tip anchor gives 0.93–0.96, about equal to goal (0.98–1.00). After the gripper opens (34 frames), the carried anchor follows the hand up and away while the nut stays on the peg: nut-rim coverage falls to 0.43, against 0.84 with the true nut pose. tip+goal still gives 0.87, because by then the nut sits at the goal.

**Sensitivity to the grasp-time estimate:**
- **8 cm ball:** a 20 mm / 10° error changes coverage by ≤ 0.06.
- **Real slip:** the needle itself shifts by up to 14 mm in the grasp after lift, and this does not matter at 8 cm.
- **Where noise starts to bite:** small balls. With a 2 cm ball, needle-tip coverage falls from 0.99 to 0.93 at 10 mm / 5° and to 0.61 at 20 mm / 10° (align). With a 4 cm ball the drop at 20 mm is only in insert (1.00 → 0.91).

**On the default Adapt3R input nothing changes for Threading:** a median of 0 critical points per frame after grasp, as in E02 / E07. On Square's Adapt3R input, tip+goal reaches 0.99 in transport vs now+goal 0.93.

## 1. Setup

- **Grasp frame t_g:** E07's `t_lift`, the first frame the object is ≥ 2 cm above its start (gripper closed and holding).
- **The anchor:** one estimate per episode, `T_rel = inv(EE(t_g)) · P_obj(t_g)`. For every t ≥ t_g the anchor is `EE(t) · T_rel · p_tool`.
- **Tool point `p_tool` in the object frame** (`tool_points.py`, from MuJoCo geometry, identical across demos; [tool_points.json](tool_points.json)):
  - Threading: the free end of the needle shaft, (0, −6 cm, 0) in the `needle_obj_needle` frame.
  - Square: the centre of the nut rim, which coincides with the `SquareNut_main` origin. That is the centre of the hole, so the rim itself is ≈ 2.5 cm away.
- **Anchor versions:**
  - `tip`: exact grasp-time pose (ground truth at t_g only).
  - `tip_n{2,5,10,20}`: the grasp-time pose perturbed by 2 / 5 / 10 / 20 mm in a random direction plus 1 / 3 / 5 / 10° about a random axis through the object origin. Three draws per demo, pooled.
  - `tip_true`: the true tool point at every frame (privileged per-frame tracking, reference).
  - `tip+goal` adds E07's goal ball (static target centroid).
  - Radius 8 cm (as E07) for all of them; 4 and 2 cm for `tip` alone.
- **Phases:**
  - E07's phases for t ≥ t_g, i.e. transport / align / insert. E07's `reach` is before the grasp, where the tip anchor is undefined.
  - `released` = frames after the gripper fingers open by > 5 mm relative to t_g (`gripper_state.py`). This happens only in Square: t = 129–154, at or just before closest approach. Those frames are excluded from the other phase rows.
  - Square's E07 window ends at closest approach, so `export_tail.py` renders the remaining 3–8 frames per demo with E07's code.
  - Square's `insert` keeps only 4 pre-release frames.
- **Slip flag:** a frame is flagged `slip` when the exactly carried tip is > 1 cm from the true tip.
- **Frames:** E07's selection (every 2nd transport frame, every align / insert / tail frame) → 360 Threading and 209 Square frames.
- **Comparison and metrics:** same as E07. Baselines are fps, now_r08, goal_r08, now+goal_r08, centroid_r08 and oracle at N ∈ {256, 512, 1024}, on the r128 and adapt3r variants. Metrics are coverage / on-target within 5 mm, per-part coverage and anchor → critical distance.
- **Compute:** CPU only, 28 min on 10 processes, plus about 1 min of WSL rendering.

## 2. How far the carried tip drifts (carried − true tip, all frames t ≥ t_g)

| | phase | frames | exact: median / p90 / max mm | share > 1 cm | noisy n10 / n20 median mm |
|---|---|---|---|---|---|
| Threading | transport | 238 | 2.8 / 11.0 / 13.1 | 0.14 | 11.1 / 22.3 |
| | align | 109 | 8.0 / 13.9 / 14.0 | 0.47 | 11.5 / 22.9 |
| | insert | 133 | 13.2 / 14.0 / 14.0 | 0.61 | 12.3 / 23.3 |
| Square | transport | 305 | 2.2 / 13.5 / 31.0 | 0.13 | 10.1 / 19.9 |
| | align + insert | 21 | 6.7–13.3 / 16–21 / 27 | 0.35–1.0 | 14–17 / 23–24 |
| | released | 35 | 77.9 / 100.9 / 106 | 0.94 | ≈ 79 |

**The needle is never released, but it settles in the grasp after lift.**
- In demos 1, 3 and 4 the tip shifts by 8–14 mm over the first 20–60 frames, then stays put.
- Demos 0 and 2 stay at ≈ 2 mm.
- So "one estimate at the grasp" is stale by about 1 cm in half of the align / insert frames.
- Square's nut swings by up to 3 cm during transport (demos 1 and 3), and after release the carried point is 8–10 cm off.

## 3. Coverage (r128, N = 512; N = 256 / 1024 rank the same, see tables.md §3)

| Threading | fps | now | goal | now+goal | centroid | **tip** | **tip+goal** | tip n20 | tip_true | tip r04 | tip r02 | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transport (118) | 0.10 | 0.13 | 0.78 | 0.81 | 0.83 | 0.34 | **0.98** | 0.34 | 0.35 | 0.25 | 0.18 | 1.00 |
| align (109) | 0.14 | 0.22 | 0.82 | 0.91 | 0.98 | **0.92** | 0.92 | 0.92 | 0.92 | 0.61 | 0.28 | 1.00 |
| insert (133) | 0.11 | 0.18 | 0.93 | 0.97 | 0.99 | **0.94** | 0.94 | 0.93 | 0.94 | 0.79 | 0.34 | 1.00 |

| Square | fps | now | goal | now+goal | centroid | **tip** | **tip+goal** | tip n20 | tip_true | oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| transport (154) | 0.08 | 0.39 | 0.71 | 0.83 | 0.80 | 0.72 | **0.95** | 0.72 | 0.73 | 0.96 |
| align (17) | 0.09 | 0.35 | 0.98 | 0.96 | 0.98 | 0.96 | 0.98 | 0.92 | 0.97 | 0.99 |
| insert (4) | 0.11 | 0.35 | 1.00 | 0.78 | 1.00 | 0.93 | 0.96 | 0.87 | 0.92 | 1.00 |
| released (34) | 0.09 | 0.27 | 0.86 | 0.83 | 0.88 | 0.68 | 0.87 | 0.65 | 0.63 | 0.98 |

**Per part, Threading, N = 512:**

| part | now | goal | now+goal | tip | tip+goal |
|---|---|---|---|---|---|
| transport · needle / needle tip / ring | 0.24 / 0.33 / 0.08 | 0.13 / 0.42 / 1.00 | 0.24 / 0.46 / 0.99 | 0.93 / 1.00 / 0.17 | 0.94 / 1.00 / 1.00 |
| align · needle / needle tip / ring | 0.34 / 0.21 / 0.06 | 0.71 / 1.00 / 0.97 | 0.91 / 1.00 / 0.95 | 0.92 / 1.00 / 0.97 | 0.92 / 1.00 / 0.97 |
| insert · needle / needle tip / ring | 0.28 / 0.01 / 0.07 | 0.89 / 1.00 / 0.97 | 0.98 / 1.00 / 0.97 | 0.92 / 1.00 / 0.97 | 0.92 / 1.00 / 0.97 |

**Per part, Square:**
- **Transport:** nut rim / peg 0.97 / 0.40 for tip, 0.94 / 0.92 for tip+goal.
- **Released:** nut rim 0.43 (tip) vs 0.84 (tip_true) vs 0.69 (goal); peg 0.91 (tip), because the hand stays near the peg top.

**Anchor → nearest critical point (Threading, cm; needle tip / ring):**

| anchor | align | insert |
|---|---|---|
| now | 13.6 / 16.8 | 13.6 / 14.5 |
| tip | 0.8 / 4.6 | 1.1 / 2.0 |
| tip n20 | 1.8 / 4.8 | 2.1 / 2.6 |
| tip_true | 0.3 / 4.4 | 0.5 / 1.6 |

E07's future EE at k = 16 was 11.5 / 15.3 and 13.1 / 13.6 cm.

**On-target (Threading align / insert, N = 512):** tip 76.6 / 65.5, ≈ oracle 82.8 / 66.4, against now 17.2 / 14.7.

**Adapt3R input:**
- Threading: the median is 0 critical points after grasp, so every sampler is equivalent.
- Square: transport tip+goal 0.99 vs now+goal 0.93 and tip 0.73. Align / insert tip 0.99–1.00. Released tip 0.68 vs tip_true 0.98.

## 4. Sensitivity to the grasp-time estimate (r128, N = 512)

Coverage of all critical points / of the tool part (needle tip, nut rim), exact → 2 mm·1° → 5 mm·3° → 10 mm·5° → 20 mm·10°:

| Threading | exact | 2 mm | 5 mm | 10 mm | 20 mm |
|---|---|---|---|---|---|
| align · tip_r08 | 0.92 / 1.00 | 0.93 / 1.00 | 0.93 / 1.00 | 0.92 / 1.00 | 0.92 / 1.00 |
| align · tip_r04 | 0.61 / 1.00 | 0.60 / 1.00 | 0.59 / 1.00 | 0.60 / 1.00 | 0.57 / 1.00 |
| align · tip_r02 | 0.28 / 0.99 | 0.28 / 0.99 | 0.27 / 0.99 | 0.28 / 0.93 | 0.25 / 0.61 |
| insert · tip_r04 | 0.79 / 1.00 | 0.79 / 1.00 | 0.79 / 1.00 | 0.76 / 1.00 | 0.66 / 0.91 |
| insert · tip_r02 | 0.34 / 0.91 | 0.35 / 0.92 | 0.37 / 0.92 | 0.32 / 0.73 | 0.25 / 0.46 |

| Square | exact | 10 mm | 20 mm |
|---|---|---|---|
| align · tip_r08 | 0.96 / 0.98 | 0.95 / 0.97 | 0.92 / 0.95 |
| insert · tip_r08 | 0.93 / 0.98 | 0.91 / 0.98 | 0.87 / 0.96 |
| transport · tip+goal_r08 | 0.95 / 0.94 | 0.95 / 0.94 | 0.95 / 0.94 |

**Reading:**
- The 8 cm ball absorbs both the injected noise and the real 14 mm grasp settling. tip_r08 equals tip_true_r08 to within 0.01 in every Threading phase, including the slip frames (0.89 vs 0.89 in align, 0.93 vs 0.93 in insert; tables.md §7).
- A tighter ball does not help here: it holds less of the 12 cm needle and the ring, so coverage and on-target drop (insert on-target 47 at 4 cm vs 65 at 8 cm). It is, however, the setting where the estimate quality starts to count: ≥ 10 mm error loses needle-tip coverage at 2 cm.
- For Square a 2–4 cm ball is the wrong shape: the tool point is the hole centre, and the rim lies outside a 2 cm ball (nut-rim coverage 0.09–0.12).

## 5. Caveats

- **The grasp-time pose is privileged** (simulator ground truth at t_g), as is the tool point in the object frame (object model known). The noise levels stand in for a pose estimator; a real estimator's error is not modelled beyond isotropic noise.
- **E07's goal anchor uses labelled target points** averaged over the window. The same caveat applies to `tip+goal`.
- **Square align / insert are short** (17 / 4 frames before release). Released has 34 frames. The Square numbers in those rows are thin.
- **The slip split is not a controlled comparison.** Slip frames come mostly from demos 1, 3 and 4. Compare `tip` with `tip_true` within the same rows, not across rows.
- Single FPS seed per frame; demos with longer phases weigh more.

## 6. Implications

1. **The temporal-guidance idea works once the anchor is the tool tip, not the gripper.** A one-shot grasp-time pose plus the EE trajectory is enough, and it is robust to centimetre-level estimate error at the 8 cm scale. A future-EE prediction (E07) is unnecessary for this; what matters is knowing the held-tool offset.
2. **`tip+goal` is the strongest non-oracle anchor across all phases** (Threading 0.92–0.98, Square 0.87–0.98). It needs the target location and a grasp-time object pose, both one-shot estimates, not per-frame tracking.
3. **The carried anchor needs a release test.** After the gripper opens it follows the hand, not the object. The gripper-width signal used here is available to any policy.
4. **Tight balls (≤ 4 cm) are where estimate quality matters.** They only pay off with a finer budget split (e.g. a small tip ball inside a larger one), and then per-frame re-estimation (tracking) rather than a one-shot estimate would matter.
5. As in E02 / E07, none of this can show up in the default Adapt3R Threading input (0 critical points after the hand crop). A policy-level test needs that pipeline change first.

## 7. Reproduction

```bash
# WSL (Adapt3R venv): tool points, gripper opening, Square tail frames (~1 min total)
wsl -e bash -lc 'cd "/mnt/d/scripts/771 project" && for s in tool_points gripper_state export_tail; do MUJOCO_GL=glx bash experiments/E02_mimicgen_audit/run.sh "/mnt/d/scripts/771 project/experiments/E08_tool_tip_anchor/$s.py"; done'
# Windows (envs/win-p1): evaluation (~28 min on 10 processes) and tables
source envs/win-p1/env.sh
"$PY" experiments/E08_tool_tip_anchor/evaluate.py --clouds runs/E07_temporal_anchor/clouds --out runs/E08_tool_tip_anchor
"$PY" experiments/E08_tool_tip_anchor/summarize.py runs/E08_tool_tip_anchor experiments/E08_tool_tip_anchor
```
Requires E07's export (`runs/E07_temporal_anchor/clouds/`). Disk: 33 MB in `runs/E08_tool_tip_anchor/`.
