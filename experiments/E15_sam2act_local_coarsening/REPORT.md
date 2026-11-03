# E15 · SAM2Act under local point-cloud coarsening (RLBench, inference only)

2026-11-03 · code `experiments/E15_sam2act_local_coarsening/` · tables [tables.md](tables.md) · figures `figs/` · runs in `runs/E15_sam2act_local_coarsening/<tag>/`

**Type: frozen** (draft written overnight by Claude; numbers final for the runs listed in tables.md).

## 0. Verdict

1. **All gates passed.**
   - The released SAM2Act checkpoint runs headless in the existing WSL.
   - It reproduces the paper: insert peg 69/75 = 0.92 (paper 84 ± 5.7), sort shape 16/25 (64.0), stack cups 20/25 (78.0).
   - Insert peg is a real precision task: 2.5 mm per side and ±13° yaw. Sort shape is precise only for cube / cylinder / prism.
2. **The policy uses the critical part's local geometry, but at object-shape scale, not at fine scale.** Insert peg, critical region = ring + target-pillar top, 25 test episodes × 2–3 repeats:
   - success none / 2 / 5 / 10 / 20 mm = 69/75, 46/50, 43/50, 51/75, 29/75;
   - equal-volume non-critical control at 10 mm: 70/75 (p = 0.0001 vs coarse10).
   - Native point spacing in the region is 0.8–2.7 mm, so 2–5 mm coarsening already removes the sub-voxel detail without effect. The loss starts when voxels reach the size of the ring's 10 mm bars.
3. **What it uses that detail for is orientation, read once at the grasp.** Teacher-forced on identical states:
   - the predicted positions move ≤ 2–4 mm (p90) even at 20 mm;
   - the grasp keyframe's yaw changes by > 5° in 64 % of episodes at 10 mm (controls 0–4 %);
   - the later place / release keyframes do not change, so the ring is put down with whatever yaw error the grasp introduced.
   - Over all 350 closed-loop episodes of repeats r0–r1, success is 0.92–0.94 below 10° grasp-yaw error and falls to 0.54 / 0.19 / 0.00 at 10–15 / 15–25 / > 25°.
   - Measured directly at release (r2), the ring is > 13° off the pillar in 28–33 % of coarse10 / coarse20 releases and 0 % for none / ctrl10. Success is 0.20 at 13–20° and 0 beyond, which matches the ±13° geometric tolerance.
4. **Sort shape shows the same pattern, weaker** (one repeat): nothing at ≤ 10 mm; at 20 mm only the tight variations drop (9 → 4 of 17), and the grasp keyframe is the only one that moves.
5. **It is the ring, not the pillar.** Coarsening only the ring reproduces the whole effect (20 mm: 11/25). Coarsening only the pillar top, the insertion target, does nothing (21/25; keyframe-0 yaw changes 0 %).
6. **Stack cups (loose tolerances) is unaffected** even at 20 mm (20/25 vs 20/25).
7. **For the research line:** "better local geometry → better precision" holds for this strong policy only in a coarse sense.
   - Destroying part shape (≥ 10 mm on 10 mm features) hurts, through orientation.
   - Below the native ~2 mm spacing nothing changes, and the 2.5 mm positional clearance is not what limits it.
   - So RLBench's precision tasks with this input (128² × 4 cameras) do not test mm-level geometric fidelity. A test of fine detail needs tighter tasks, or a policy that re-reads the part during insertion (closed loop), rather than more points on the part.

## 1. What this can and cannot show

- **Can:** whether this released policy (SAM2Act RLBench-18 checkpoint, coarse-to-fine RVT-2 backbone, 128² RGB-D from 4 cameras) relies on local geometric detail at the task-critical part, relative to the same coarsening of a matched non-critical region, on its own test episodes.
- **Cannot:**
  - retries or closed-loop correction: the policy predicts keyframes and RLBench's planner executes them, so a degraded prediction is not corrected within a segment;
  - that a better point-budget allocation would improve a policy at training time (nothing is trained here);
  - anything about real sensors: RLBench point clouds are noise-free rendered depth;
  - what happens with more points than the input has: the intervention only removes detail, so it cannot show whether finer-than-native input would help;
  - that the result transfers to other policies: one checkpoint, one architecture (RVT-2-style re-rendering).

## 2. Setup

- **Policy:** `hqfang/sam2act-models` `sam2act_rlbench/model_89.pth` with its `exp_cfg.yaml` / `mvt_cfg.yaml`, loaded by the repo's `eval.load_agent` (stage two on, `use_memory: false`). All weights come from the checkpoint (strict `load_state_dict` passes), so the SAM2 init checkpoint was not downloaded. The official eval loop is reproduced in `run_e15.py`: reset to test demo *i* (`reset_to_demo`), up to 25 keyframe actions through `EndEffectorPoseViaPlanning`, OpenGL rendering at 128², the same observation and action modes.
- **Intervention point:** the fused, bound-cropped world-frame cloud returned by `rvt_utils.move_pc_in_bound`, the last step before SAM2Act renders its three virtual views. Stage two re-renders the same cloud, so it sees the same modification.
- **Conditions** (`intervene.py`):
  - `coarse<v>`: voxel-downsample the points inside the critical boxes to one point per v-mm world-aligned voxel (mean xyz, mean RGB), v = 2 / 5 / 10 / 20 mm;
  - `ctrl<v>`: the same inside equal-volume non-critical boxes;
  - `ctrlbig10`: the same inside a larger non-critical region (whole distractor objects);
  - `drop`: delete the critical points (a positive control for "the region is used", not the main test).
- **Regions** (`regions.py`), recomputed from object poses before every action:
  - insert peg: the ring's bounding box and the top 5 cm of the target pillar, each +1 cm margin. Control: the same pillar-top box on one distractor pillar, plus a ring-sized box on the other distractor's top. Big control: both distractor pillars, whole.
  - sort shape: the target shape's box + a 60 × 60 × 40 mm box on the sorter plate around its hole. Control: the closest-sized other shape + its hole. Big control: all four other shapes + holes.
  - stack cups: the top 2 cm band of all three cups (rims). Control: the bottom 2 cm band of the same cups.
- **Metrics:**
  - closed loop: success over test episodes 0–24, Wilson 95 % CI, repeats with a different seed offset (`--rep`; numpy / torch / python seeds; the OMPL planner inside CoppeliaSim is not seeded from Python, so repeats measure run-to-run variance);
  - teacher-forced (`--mode tf`): replay the demo's keyposes; at every keyframe state, query the policy under every condition on the *same* observation, and log the predicted next keypose against the demo keypose and against the unmodified prediction. This isolates the effect of the intervention from planner variance and from divergence of the closed-loop trajectory;
  - insert peg also: failure phase (never lifted / lifted but not released / released and failed) and the ring–pillar xy offset at release.
- **Env:** see README. WSL2 Ubuntu 24.04, CoppeliaSim 4.1 (Ubuntu 20.04 build) through WSLg, RTX 4060 8 GB (the job uses ~5.8 GB, so one job at a time).

## 3. Gates

1. **Environment: pass.**
   - Ran in the existing WSL distro (Ubuntu 24.04), without sudo, without Xvfb and without a new distro.
   - CoppeliaSim 4.1's Ubuntu 20.04 build runs through WSLg's X server. The only missing host libraries were `libxkbcommon-x11` / `libxcb-xkb`, taken from conda-forge.
   - point-renderer was built with conda's nvcc 11.8 + gcc 11.
   - PyRep needed `--no-build-isolation` (the path contains a space).
   - Editable installs of RLBench / YARR hung on `/mnt/d`, so RLBench, YARR and peract_colab are on `PYTHONPATH` instead.
   - Speed: about 12–18 s per successful episode, 45–50 s per failed one (25 steps).
   - VRAM: about 5.8 GB for the job, on top of the ~2 GB used by the desktop.
2. **Clearance** (from the simulator meshes; `clearance.json`, `clearance_sorter.json`, `figs/sorter_plate.png`).
   - **insert peg: 2.5 mm per side.** The ring is 50 mm outside with 10 mm bars, so the opening is 30 mm; the pillar is 25 mm square. A square ring on a square peg also needs yaw within ±13.0° (mod 90°).
   - **This is a precision task, mostly in yaw.** Success is detected by four proximity sensors around the pillar.
   - **sort shape: mixed.**
     - cube: 41.8 mm in a 45 mm square hole, 1.6 mm per side (aligned);
     - cylinder: 45.5 mm in a ~51 mm round hole, ~2.7 mm per side;
     - triangular prism: a few mm (rough estimate);
     - **star and moon: ≥ 5–17 mm per side.** Their holes are far larger than the parts (star 27 mm in a ~50 × 36 mm hole, moon 23 × 29 mm in a ~63 × 37 mm hole).
     - So only the cube, cylinder and prism variations are precision tests; results are split by variation.
3. **Baseline reproduction: pass.**
   - Unmodified SAM2Act on insert peg, test episodes 0–24: 23/25 (r0, the gate run), 22/25 (r1) and 24/25 (r2), pooled **69/75 = 0.92 [0.84, 0.96]**.
   - Paper: 84 ± 5.7.

## 4. Results — insert peg (`insert_onto_square_peg`)

Critical region at the first step: median 428 points of ~43 k (ring on the table, target pillar top). After the grasp, while the wrist camera is close: 1.6–4.5 k points. Native nearest-neighbour spacing inside the region is 2.7 mm at step 0 and 0.8–1.8 mm later (four overlapping cameras). So 2 mm coarsening is close to a no-op on the far views; 5 / 10 / 20 mm are 2–25× coarser than the input.

### 4.1 Closed loop (episodes 0–24; three repeats for none / coarse10 / coarse20 / ctrl10, two for coarse2 / coarse5)

| condition | success | rate [Wilson 95 %] | per repeat | Fisher p vs none | failures: never lifted / released and failed |
|---|---|---|---|---|---|
| none | 69/75 | 0.92 [0.84, 0.96] | 23 / 22 / 24 | – | 0 / 6 |
| coarse2 | 46/50 | 0.92 [0.81, 0.97] | 22 / 24 | 1.0 | 0 / 4 |
| coarse5 | 43/50 | 0.86 [0.74, 0.93] | 22 / 21 | 0.37 | 0 / 7 |
| coarse10 | 51/75 | 0.68 [0.57, 0.77] | 18 / 17 / 16 | 0.0004 | 0 / 24 |
| coarse20 | 29/75 | 0.39 [0.28, 0.50] | 8 / 9 / 12 | < 1e-10 | 2 / 43 |
| ctrl5 | 25/25 | 1.00 [0.87, 1.00] | 25 | 0.33 | 0 / 0 |
| ctrl10 | 70/75 | 0.93 [0.85, 0.97] | 22 / 24 / 24 | 1.0 | 1 / 4 |
| ctrlbig10 | 23/25 | 0.92 [0.75, 0.98] | 23 | 1.0 | 0 / 2 |
| drop (reference) | 1/25 | 0.04 [0.01, 0.20] | 1 | < 1e-10 | 21 / 3 |

- coarse10 vs ctrl10 (equal volume, same voxel size): 51/75 vs 70/75, Fisher p = 0.0001.
- **Failures under coarsening happen at the insertion, not at the grasp.** The ring is lifted in all but 2 coarse episodes, and the failures are "released over the pillar and not seated". Under `drop` the ring is never grasped (21/25), as expected when the object is missing from the input.
- Repeats agree within ±3 episodes per condition.

### 4.2 Teacher-forced, same states for all conditions (25 episodes × 5 keyframes)

Position: the predicted next keypose moves very little. |pred − pred(none)| median / p90:
- coarse2 0.0 / 1.1 mm;
- coarse5 1.1 / 1.6 mm;
- coarse10 1.1 / 2.4 mm;
- coarse20 1.9 / 4.0 mm;
- every control 0.0 / ≤ 1.1 mm;
- drop 4.2 / 220 mm.

Error vs the demo keypose stays at 1–3 mm in every coarse condition. Steps of ~1.1 mm are the resolution of the second-stage heatmap.

Rotation at keyframe 0 (the approach above the ring, where the grasp yaw is chosen), change vs none modulo the ring's 90° symmetry (`figs/peg_summary.png`, right panel):

| | coarse2 | coarse5 | coarse10 | coarse20 | ctrl10 | ctrl20 | ctrlbig10 | drop |
|---|---|---|---|---|---|---|---|---|
| fraction > 5° | 0.04 | 0.24 | 0.64 | 0.56 | 0.04 | 0.00 | 0.00 | 0.84 |
| median / p90 (°) | 0 / 3 | 0 / 10 | 10 / 28 | 10 / 41 | 0 / 3 | 0 / 0 | 0 / 3 | 30 / 40 |

Rotation error vs demo at keyframe 0: none 4.9°, coarse10 9.0°, coarse20 10.8°. Keyframes 1–4 (descend, lift, move over the pillar, lower and release) are unaffected (≤ 0.2 of episodes > 5°, the same as the controls).

### 4.3 Mechanism: grasp yaw → seating

Over all closed-loop episodes of repeats r0–r1 except `drop` (n = 350), binned by the step-0 yaw error vs the demo (mod 90°):

| grasp yaw error | 0–5° | 5–10° | 10–15° | 15–25° | 25–45° |
|---|---|---|---|---|---|
| n | 165 | 109 | 41 | 16 | 19 |
| success | 0.92 | 0.94 | 0.54 | 0.19 | 0.00 |

The cliff sits at the geometric yaw tolerance (±13°).

The chain is:
1. The policy reads the ring's orientation from its local shape when it chooses the grasp.
2. Coarsening the ring to ≥ 10 mm voxels (the bars are 10 mm wide) makes that orientation ambiguous.
3. The ring is then grasped at a different yaw relative to the gripper.
4. The later place keypose does not correct for this: in the teacher-forced runs keyframes 3–4 are insensitive to the coarsening.
5. A yaw error beyond about 13° does not seat.

**Direct check (repeat r2, pillar pose logged, 99 releases):** the ring's yaw relative to the target pillar at release (mod 90°; the ring pose after the release move is estimated from the gripper's rotation in that move):

| ring–pillar yaw at release | 0–5° | 5–10° | 10–13° | 13–20° | 20–45° |
|---|---|---|---|---|---|
| n | 57 | 21 | 6 | 5 | 10 |
| success | 0.89 | 0.95 | 0.67 | 0.20 | 0.00 |

Fraction of releases beyond 13°, per condition:
- none 0.00 (median 3.6°);
- ctrl10 0.00 (3.2°);
- coarse10 0.28 (7.8°);
- coarse20 0.33 (10.8°).

Position precision (2.5 mm clearance) is not what breaks: the predicted positions move ≤ 2–4 mm, and the release offsets of failed episodes are no larger than those of successes (median 2.2–3.6 vs 1.7–2.6 mm).

### 4.4 Which part: ring vs pillar top

`coarsepart0_<v>` coarsens only the ring box, `coarsepart1_<v>` only the target-pillar-top box.

| | whole region | ring only | pillar top only |
|---|---|---|---|
| teacher-forced, keyframe 0 yaw change > 5° at 10 mm | 0.68 | 0.68 | 0.00 |
| teacher-forced, keyframe 0 yaw change > 5° at 20 mm | 0.64 | 0.64 | 0.00 |
| closed loop at 20 mm (1 repeat) | 29/75 (0.39) | 11/25 (0.44) | 21/25 (0.84) |

The whole effect comes from the ring, the object whose shape fixes the grasp yaw. Coarsening the pillar top, the insertion target, changes neither the predictions nor success (21/25 vs 69/75 for none, p = 0.26). The teacher-forced split is a separate replay of the same 25 episodes; its whole-region numbers agree with §4.2 within one episode.

## 5. Results — sort shape (`place_shape_in_shape_sorter`, one repeat)

| condition | all | precise variations (cube, cylinder, prism) | loose (star, moon) |
|---|---|---|---|
| none | 16/25 = 0.64 [0.45, 0.80] | 9/17 | 7/8 |
| coarse5 | 18/25 = 0.72 [0.52, 0.86] | 10/17 | 8/8 |
| coarse10 | 15/25 = 0.60 [0.41, 0.77] | 8/17 | 7/8 |
| coarse20 | 12/25 = 0.48 [0.30, 0.67] | 4/17 | 8/8 |
| ctrl10 | 16/25 = 0.64 [0.45, 0.80] | 9/17 | 7/8 |

- Baseline 0.64 matches the paper (64.0 ± 4.6).
- **Coarsening to ≤ 10 mm does nothing measurable.** At 20 mm the loss is confined to the tight-clearance variations (9 → 4 of 17); star and moon, with ≥ 5 mm clearance, are unaffected. One repeat, small n: overall p = 0.39, so this is directional only.
- The control (the closest-sized other shape + its hole) holds a comparable number of points: 321 vs 1140 critical, median over keyframes.
- **Teacher-forced (25 episodes):**
  - only keyframe 0 (the grasp) moves: |pred − none| > 5 mm in 0.00 / 0.12 / 0.44 of episodes at 5 / 10 / 20 mm, against 0.08 / 0.12 for ctrl10 / ctrl20;
  - median 1.1 / 2.2 / 4.5 mm;
  - the insertion keyframes (2–4) move ≤ 1 mm median in every condition.
- Rotation changes are not informative here: cube, cylinder, star and prism are rotationally symmetric to different orders, and the step-0 rotation error vs the demo is ~54° even unmodified.
- Keyframe 1 has a ~74 mm error in every condition including `none`. The policy's second keypose differs from the one the demo's keyframe heuristic extracts there, independent of the input.

## 6. Results — stack cups (`stack_cups`, one repeat)

Critical region: the top 2 cm band of all three cups (rims). Control: the bottom 2 cm band of the same cups, equal volume and a similar point count (1820 vs 2342, median over keyframes).

| condition | success |
|---|---|
| none | 20/25 = 0.80 [0.61, 0.91] (paper 78.0 ± 4.0) |
| coarse10 | 20/25 |
| coarse20 | 20/25 |
| ctrl10 | 18/25 |
| coarse5 | 22/25 |

- No effect on success, even at 20 mm.
- Teacher-forced (25 episodes × 10 keyframes):
  - the prediction moves > 5 mm in 0.07 / 0.35 of keyframes at rim 10 / 20 mm, against 0.08 / 0.20 for base 10 / 20 mm;
  - error vs demo changes by a median +0.2 / +0.9 mm.
  - Rims matter slightly more than bases only at 20 mm.
- Cups are 94 mm wide and nest with centimetres of slack, so this task does not test precision. It agrees with the other two tasks: coarsening hurts only where the task's tolerance is of the order of the coarsened feature.

## 7. Effective resolution: point spacing vs render pixels

Read from the code and config, not measured:
- SAM2Act maps `SCENE_BOUNDS` (1.0 × 1.0 × 1.0 m, `utils/peract_utils.py`) into a 2 × 2 × 2 cube (`place_pc_in_cube`, `place_with_mean: false`).
- It renders orthographic views covering 2 × 2 world units at `img_size: 224` px (`RVTBoxRenderer`, `img_sizes_w=[2, 2]`).
- Stage two re-centres on the stage-one estimate and scales the cloud by `st_sca: 4` (`trans_pc`) before rendering again at 224 px.

| stage | field of view | mm per pixel |
|---|---|---|
| 1 | 1.0 m | ≈ 4.5 |
| 2 (zoom ×4) | 0.25 m | ≈ 1.1 |

Implications:
- **Hypothesis, not tested:** in stage 1, detail finer than ~4.5 mm cannot be resolved however dense the cloud is.
- In stage 2 the pixel (~1.1 mm) is at or below the native point spacing on the part (0.8–2.7 mm), so there the cloud's spacing, not the pixel, is the limit.
- The sensitivity cliff (no effect at ≤ 5 mm, clear effect at ≥ 10 mm) sits above both scales. It matches the ring's 10 mm bar width, i.e. object shape, rather than either resolution limit.
- So adding points finer than ~1 mm on the part would be invisible to stage 2. Adding points finer than ~4.5 mm would be invisible to stage 1, which is the stage that fixes the grasp location. Whether stage 1 also fixes the grasp rotation was not checked.

## 8. Limits

- One checkpoint, one input setting: 128² × 4 cameras, noise-free rendered depth. A higher-resolution or noisier input could shift where the cliff sits.
- Coarsening changes geometry and density together. One point per voxel is the brief's "downsample"; a density-preserving variant (snap points to voxel means) was not run.
- Controls:
  - insert peg: the equal-volume control holds fewer points (median 121 vs 2352 over keyframes) because the distractor-pillar boxes are mostly air. `ctrlbig10` (whole distractor pillars, 219–232 points) and the ring/pillar split back the attribution: coarsening the pillar top, which has the same geometry and point count as the distractor tops, does nothing.
  - sort shape and stack cups: the controls are point-matched within ~3×.
- Sort shape and stack cups have one repeat each. RLBench's planner is not seeded from Python, but repeats agree within ±3 episodes on insert peg.
- As stated in §1, this says nothing about retries or closed-loop correction, nor about training-time allocation.

## 9. Cost and bookkeeping

- **Wall time:** ≈ 10 h sequential on the laptop (one job fits in the 8 GB GPU):
  - 31 closed-loop runs of 25 episodes;
  - 4 teacher-forced runs;
  - setup ≈ 1 h.
  - Well under the 48 h cap.
- **Disk** (final, measured):
  - free space: C: 95 → 97 GB (untouched by E15); D: 74 → 55 GB, i.e. ≈ 19 GB used, within the 40 GB budget and above the 30 GB floor.
  - WSL VHDX (`D:/WSL/UbuntuFinal/ext4.vhdx`, now 50.5 GB): used space inside went 32 → 45 GB, and the file grew ≈ 14.5 GB. Of that, `~/e15/env` is 13 GB and CoppeliaSim 0.46 GB; the rest is pip / conda temp files already deleted inside WSL but not returned to D: until the VHDX is compacted.
  - `third_party/sam2act`: ≈ 4.4 GB (test data for 3 tasks 3.3 GB, checkpoint 0.6 GB, code + libs ≈ 0.5 GB).
  - `runs/E15_sam2act_local_coarsening/`: 134 MB (per-episode jsonl, logs, example clouds for episode 0 steps 0–3 only).
  - Removed: downloaded zips, the HF download caches, the conda package cache (3.6 GB, inside the VHDX), the one-episode smoke run.
- **Kept for reuse, removable later:**

  | item | size | to free it |
  |---|---|---|
  | `~/e15/env` (WSL) | ≈ 13 GB | delete it, then compact the VHDX (`wsl --shutdown`, then `Optimize-VHD` or diskpart `compact vdisk`; RW's call, it touches the WSL disk) |
  | VHDX slack from deleted temp files | ≈ 1–4 GB | compact the VHDX |
  | `third_party/sam2act/sam2act/data/test` | 3.3 GB | delete directly |
  | checkpoint `third_party/sam2act/sam2act/runs/sam2act_rlbench` | 0.6 GB | delete directly |
  | CoppeliaSim `~/e15/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04` | 0.46 GB | delete, then compact the VHDX |

- **Downloads:** CoppeliaSim (coppeliarobotics.com), PyPI / download.pytorch.org, conda-forge + nvidia channel, Hugging Face (checkpoint, test zips), and openai/CLIP from GitHub (a dependency declared by the SAM2Act setup).
- **Code:** `third_party/sam2act` is unmodified; everything is wrapped from `run_e15.py`.
