# E12 · GT-state policy, Threading D1 (same DP head, data and schedule as E11)

2026-10-22 · code `experiments/E12_gt_state_policy/` (`lowdim_encoder.py`, `train.sh`, `eval_states.py`, `eval.sh`, `pipeline.sh`, `analyze.py`) · tables [tables.md](tables.md) · figures `figs/loss.png`, `figs/entry_offsets.png` · checkpoint, logs, rollouts in `runs/E12_gt_state_policy/` (1.6 GB)

**Type: frozen.**

## 0. Verdict

1. **The GT-state policy is clearly above E11's floor:** 17/100 (Wilson 95 % [0.109, 0.255]), against DP3 + LN 1/100 [0.002, 0.054] and Adapt3R xyz-only 0/100 [0, 0.037].
   - Under the strict threaded-through criterion (E13): GT-state 18/100 [0.117, 0.267] (all 17 lax successes are strict); E11 DP3 0/100. DP3's one E11 "success" is not a real threading, which confirms E11's suspicion.
   - Same 100 demos, same DP head, same 101 epochs / batch 64 / seed 10000, same eval protocol; one seed.
2. **So part of E11's floor is perception.** With the true needle and tripod pose, the grasp stage that sank E11 is mostly solved:

   | stage | E11 (both) | GT-state |
   |---|---|---|
   | no_grasp | 87 % | 16 % |
   | gripper closes at, mm from needle centre (p50) | 92–96 | 82 (demos 81) |
   | needle lifted ≥ 2 cm | 13–15 % | 85 % |
   | tip–ring closest approach, p50 | 413–421 mm | 15.5 mm |

3. **The floor is also a data/schedule problem, and the bottleneck moves to insertion.** 50 % of GT-state rollouts reach the ring and fail to thread (E11: 3–4 %).
   - Their first needle–ring contact is p50 11.6 mm off axis, the same as the demos (10.6 mm). The policy imitates the demos' land-on-the-face approach, but the slide-in does not follow.
   - **Successes vs failures at the ring face (ε = 0):**
     - Successes cross at worst-axis p50 2.4 mm; 65 % are inside 3 mm at ε = 0, and 100 % at ε = −2 mm.
     - Failures that cross at all cross at p50 17.5 mm (none inside 3 mm), with tilt p50 10.5°.
   - This matches E13: straight insertion works below ≈ 3 mm lateral error and not beyond. With 100 demos the policy has not learned the contact-sliding recovery the demos rely on.
4. **Answer to the E12 question:** neither "pure perception" nor "pure budget".
   - Removing perception (GT state) lifts success from ~0 to 0.17 and removes most grasp failures, so the point-cloud policies lose real information before the grasp.
   - Even with perfect state, 100 demos / 35 k steps leave the policy at 17 %, failing at insertion. A point-cloud comparison at this budget would be compressed into the 0–17 % range.
5. **Training loss again does not predict success:** 0.0513 at epoch 100, against 0.0548 / 0.0545 for the E11 encoders (`figs/loss.png`).

## 1. Configuration (from the saved `config.yaml`)

Common with E11 (E11 REPORT §1):
- `task=mimicgen task.task_name=threading_d1 algo=diffusion_policy task.demos_per_env=100 task.data_subfolder=core_depth_n100`
- `training.n_epochs=100` (101 epochs), batch 64, 345 batches/epoch, seed 10000, `rollout.enabled=false`, through E03's `launch.py`.

Changes (hydra overrides in `train.sh`; nothing in `third_party/` edited):
- `+task.shape_meta.observation.lowdim.object=28`:
  - The processed hdf5 already stores MimicGen's object vector as `obs/object` (28-d per frame): needle pos (3) + quat (4) + needle-in-EE pos (3) + quat (4), and the same four for the tripod.
  - It is added to E11's proprio keys (`robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`). Total input 37-d, min–max normalized like every low-dim key (`normalizer.py`).
  - At eval, the env's `object-state` equals hdf5 `obs/object` for demo 0, frame 0 to 1.5e-7 (logged by `eval_states.py:check_object_obs`).
- `algo.encoder._target_=lowdim_encoder.LowdimEncoder`:
  - Concatenates the low-dim keys and runs a 2-layer MLP (37 → 256 → ReLU → 128; `lowdim_encoder_factory.num_layers=2`, `hidden_size=256`).
  - No perception tokens. `obs_proj` (128 → 256) and the DP UNet are E11's.
  - In E11 the same proprio passed through a 1-layer MLPProj next to the point-cloud token.
  - 49.96 M parameters, all trainable (E11 DP3: 50.4 M).
- `algo.encoder.load_depth=false`, and `algo/aug=identity`: E11's image aug (color jitter + 4 px translation on the depth images) needs an image and is meaningless for state.
- The ring geometry and hole position are given implicitly: the ring sits at a fixed offset in the tripod frame, and the tripod pose is in `object`.

## 2. Evaluation

- `eval_states.py` keeps E11's protocol:
  - `threading_d1.init` state i for rollout i = 0–99, seed `10000+i`, horizon 300, stop at the first `info['success']`;
  - EMA weights loaded before `eval()`;
  - E11's `Recorder` (loaded by file path) logs the same per-step state.
- The env is built without cameras (`use_camera_obs=False`, no offscreen renderer), following `MimicGenWrapper.reset/step`. `hand_mat` / `hand_mat_inv` are computed as in `MimicGenWrapper.make_obs` because `postprocess_actions` reads `hand_mat`.
- Analysis: `analyze.py` uses E11's `analyze.py` functions (failure stages, entry plane ε = 0 / −2 mm with E09 settings, first contact) and a copy of `grasp_diag`. It recomputes E11's two variants from their saved rollouts, plus E13's strict criterion on all three.

## 3. Results

### Success

| variant | successes | rate | Wilson 95 % CI | strict (E13) | steps to success p50 |
|---|---|---|---|---|---|
| **GT-state** | 17/100 | 0.170 | [0.109, 0.255] | 18 [0.117, 0.267] | 229 |
| E11 DP3 + LN | 1/100 | 0.010 | [0.002, 0.054] | 0 [0, 0.037] | 279 |
| E11 Adapt3R xyz | 0/100 | 0.000 | [0, 0.037] | 0 | – |

Strict is checked only up to the lax-success frame (episodes stop there). The extra strict success threads through but never brings the needle centre within 12 mm.

### Failure stages (E11 definitions, n = 100 each)

| variant | success | no_grasp | grasped, not reached | reached, not threaded | pads touched needle |
|---|---|---|---|---|---|
| **GT-state** | 17 | 16 | 17 | 50 | 94 |
| E11 DP3 + LN | 1 | 87 | 9 | 3 | 15 |
| E11 Adapt3R xyz | 0 | 87 | 9 | 4 | 16 |

### Grasp diagnostics

| source | gripper closes | grip→needle-centre at closing, mm p10/p50/p90 | first close frame p50 | needle moved > 1 cm | lifted > 2 cm |
|---|---|---|---|---|---|
| demos 0–99 | 0.91 | 74.7 / 80.6 / 83.8 | 90 | 1.00 | 1.00 |
| **GT-state** | 0.82 | 70.6 / 82.1 / 105.8 | 87.5 | 0.99 | 0.85 |
| E11 DP3 | 0.97 | 40.1 / 92.4 / 170.9 | 72 | 0.27 | 0.13 |
| E11 Adapt3R | 1.00 | 30.1 / 95.5 / 193.3 | 72 | 0.33 | 0.15 |

GT-state closes on the handle at the demos' place and time.

### Entry plane at the first inward crossing (E09 settings; all episodes in the denominator)

| source | plane | reach | inside 3 / 1 mm | worst-axis mm p10/p50/p90 | tilt ° p50 | goes through |
|---|---|---|---|---|---|---|
| demos 0–99 | ε = 0 / −2 mm | 1.00 / 1.00 | 0.31 / 0.79 (3 mm) | p50 4.2 / 2.4 | 6.1 / 5.7 | 1.00 |
| **GT-state** | ε = 0 | 0.55 | 0.20 / 0.02 | 2.1 / 14.9 / 22.1 | 7.1 | 0.40 |
| GT-state | ε = −2 mm | 0.51 | 0.35 / 0.02 | 1.8 / 17.6 / 21.9 | 7.9 | 0.43 |
| GT-state · successes | ε = 0 / −2 mm | 1.00 / 1.00 | 0.65 / 1.00 (3 mm) | 1.2 / 2.4 / 4.9 · 1.2 / 2.3 / 2.7 | 5.9 / 5.8 | 1.00 |
| GT-state · failures | ε = 0 | 0.46 | 0.00 / 0.00 | 11.3 / 17.5 / 22.9 | 10.5 | 0.13 |

At first needle–ring contact (66/100 rollouts) the tip is p50 10.3 mm off axis: demos 10.6, GT-state failures 11.6. Closest tip approach p50 15.5 mm (demos 2.5, E11 ≈ 420). Scatter: `figs/entry_offsets.png`.

### Training

| variant | loss ep 0 → ep 100 | min/epoch | train wall |
|---|---|---|---|
| **GT-state** | 0.4945 → 0.0513 | 0.61 (0.48–0.66, CPU shared with E13) | 4801 s (1.33 h) |
| E11 DP3 | 0.520 → 0.0548 | 1.05 | 1.99 h |
| E11 Adapt3R | 0.517 → 0.0545 | 1.45 | 2.75 h |

## 4. What this means for the research question

- **Perception headroom exists, but this budget cannot measure it at insertion.**
  - Going from point clouds to true state moves the failure point from the grasp (87 % → 16 %) to insertion (3–4 % → 50 %). The point-cloud encoders lose information the policy needs *before* the fine phase, consistent with E10's coverage of 0.17–0.21 of the critical geometry.
  - At the fine phase, even true state does not deliver: the policy reaches the ring with demo-like 10–18 mm errors and fails to slide in. Success happens only when the policy is within ≈ 3 mm, which E13 identifies as the straight-insertion envelope.
- **RQ2 cannot be tested on this dataset at 100 demos.** A detail-preserving sampler could at best move the point-cloud policies toward the GT-state ceiling, and that ceiling is 17 % and limited by imitation of an imprecise, contact-sliding demo strategy.
  - Two routes:
    - (a) more data / longer training, so the GT-state ceiling rises (1000 demos was not feasible here; CHTC);
    - (b) precise demos from E13's expert (99 % inside 3 mm at the face), so the pre-contact alignment the representation should support is what the policy imitates.
  - (b) is cheap: the expert runs ≈ 4 s per episode on CPU. It also turns the entry-plane offset into a meaningful outcome, since precise demos make precision imitable. **Recommended next step:** GT-state on 100 expert demos, same schedule, as a new ceiling check before any point-cloud run.
- **Use the strict criterion.** The lax check let a non-threading DP3 rollout count as a success. GT-state's successes are real (17/17 strict).

**Suggested changes to documents I did not edit:**
- `docs/idea_exploration/IDEAS.md` / `GAPS.md`: E11's "floor is probably a budget effect" should become "partly perception (grasp), partly data: GT-state 17 %, failing at insertion".
- The "GT-state reference" candidate in `docs/experiments/README.md` is done: E12, informative, but not an upper bound worth comparing against at 100 MimicGen demos.
- Research plan §7 RQ1/RQ2: note that the testbed needs either more demos or precise (expert) demos before RQ2 is testable. Also: E12's GT-state ceiling of 17 % compresses any representation comparison.

## 5. Cost, disk, caveats

- **Cost:**
  - training 1.33 h GPU (peak 5.2 GB incl. desktop; E13 ran concurrently on the CPU);
  - eval 4915 s (1.37 h; 49 s/rollout, slower while E13 shared the CPU, ~36 s alone);
  - smoke tests ≈ 0.3 h.
  - Total ≈ 3 h wall / ≈ 3 GPU-h.
- **Disk:** `runs/E12_gt_state_policy/` 1.6 GB. `multitask_model.pth` and `_latest.pth` are near-duplicates (0.80 GB each), as in E11; not deleted. No installs or config changes.
- **Caveats:**
  1. One seed; CIs cover rollout noise only.
  2. The low-dim encoder (2-layer MLP) and the absence of augmentation differ from E11's encoders; the DP head, data and schedule are identical.
  3. Object quaternions are fed raw (sign ambiguity possible); positions only implicitly give the ring axis (through the tripod quat). A better state encoding (explicit ring frame, tip position) might do better than 17 %; this is a reference, not an upper bound.
  4. Failure stages are E11's heuristics; the strict criterion is checked only up to the lax-success frame.
