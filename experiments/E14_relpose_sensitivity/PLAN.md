# E14 · Relative-pose error sensitivity and representation usability (Threading D1, post-grasp) — plan

2026-11-02 · **Type: plan** (living until the first run starts; afterwards results go to REPORT.md and changes to this plan are dated notes at the end).

Origin: 2026-11-02 discussion of the "information-value upper bound" idea and an external review of it (summary in [DECISIONS](../../docs/idea_exploration/DECISIONS.md), 2026-11-02 row). The review's corrections are built in: this is a **sensitivity and usability diagnostic, not an upper bound**, and a comparison of two scalars (estimator error vs tolerated error) does not by itself say whether geometry is the bottleneck. The decisive step is the closed loop (Step 3).

## 1. Question and scope

**Question.** Under a state-estimation → control interface on Threading D1:

1. Which observation errors in the tool-tip → target relative pose (direction, size, bias vs per-step noise) is a learned alignment–insertion policy sensitive to?
2. How accurately can fixed-budget point sets (FPS, object quota, part quota) support an estimate of that relative pose, especially just before contact?
3. Do better point-set estimates, fed to the same policy, improve strict insertion success?

**What it can support.** "In this estimation–control interface, a better geometric estimate does / does not improve behaviour", plus the policy's error-sensitivity curves. It does not give a task-level precision requirement (another policy, history filtering or contact search may tolerate more), and it does not transfer automatically to end-to-end point-cloud policies.

**Scope limits.**
- Shapes are fixed, so the tip can be inferred from the whole needle's pose. This studies **relative localization**, the first of two ways fine detail can matter. The second (shape that varies per episode and changes the action) is deferred; see §8.
- Where local detail can still matter for localization: lever arm. The tip is ~13 cm from the gripper (E07), so a 1° error in the needle axis estimated from body points is ≈ 2.3 mm at the tip, close to the 3 mm clearance.
- In H1–H3 terms (slides): Step 3 is the first test of whether lost information limits behaviour (H1's open half) and whether more points on parts turn into better behaviour (H2), within this interface only. H3 (vs 2D zoom) is not tested.

## 2. Setting

- **Env:** `Threading_D1` built as in E13 (`experiments/E13_scripted_expert/expert.py`, `run.py`): OSC_POSE delta, 20 Hz, `RingShrink` for clearance, strict threaded-through criterion.
- **Clearance:** 3 mm per side (default, kept as a control; E13 does not establish that it cannot show a difference) and 1 mm (expert 0.98 on solved inits). 0.5 mm optional.
- **Start state: already grasped.** Alignment–insertion only, so that grasp failures (87 % in E11) do not mask the effect. Run the E13 expert through grasp + lift, save the sim state at a defined post-grasp point, then randomize: needle-in-gripper offset/tilt (within the E13 slip range, p50 1.9 mm) and ring pose. Define ranges before generating data and record them here.
- **Init splits:** disjoint seeds for demo inits, policy-test inits and estimator-test episodes. Report test-set rates over all test inits, and separately over expert-solvable inits (E13 rates are conditional on 98 solved inits; do not mix the two).
- **Demos:** E13 expert from the post-grasp states, ~100 per clearance to start (same as E12). Low-dim observations first. The E13 scripts run with `use_camera_obs=False` and save diagnostic trajectories only: trainable demos need actions + obs in the training hdf5 format, and point clouds need rendering turned on (Step 2).

## 3. Step 0 — prerequisite: GT-state policy on expert demos

- Same DP head and low-dim encoder as E12 (`experiments/E12_gt_state_policy/lowdim_encoder.py`, `train.sh`), trained on the expert demos above.
- **Gate:** strict success ≥ 70 % on held-out inits at each clearance used. This is an engineering threshold to start the diagnostic, not a ceiling on the task.
- If the gate fails: fix data / action interface / schedule before anything else (more demos, horizon, EMA weights). Known pitfalls: Adapt3R's `evaluate.py` never applies EMA weights (E11); use E13's strict criterion, not the lax one.
- **Check-in with RW after Step 0.**

## 4. Step 1 — small observation-error diagnostic (no ground-truth bypass)

**Bypass to remove.** E12's encoder concatenates the whole 28-d MimicGen `object` vector: needle pos/quat, tripod (ring) pos/quat, gripper→needle and gripper→tripod. Perturbing only one derived field leaves the true relation recoverable from the others.

- Treat the **needle world pose and ring world pose** as the estimated quantities. Perturb those base poses only.
- Recompute every derived field (gripper→needle, gripper→ring, and any relative-pose field added later) from the perturbed poses. Proprio stays true.
- Before running, list every obs key the policy sees and confirm none reveals the true needle/ring pose.

**Not the same as E13's offsets.** E13 moved the actual insertion target (changes the executed trajectory). Here only the policy's belief changes.

**Protocol (fixed for round 1):** train once on clean observations (Step 0 policy), test under injected error. This answers "what does the current policy do when its state is wrong" and includes distribution shift. Only if a meaningful drop appears, retrain with matched error for one or two conditions to see whether training removes it. Do not read either result as a task precision requirement.

**Conditions (3–4 plus clean), defined in the ring entry-plane frame:**
- per-episode constant bias, lateral (u and v separately; E13 found up / down / horizontal behave differently), e.g. 1 mm and 3 mm;
- one per-step i.i.d. noise condition at a comparable magnitude;
- one tilt condition (e.g. 5°).

**Outputs:** full curves with Wilson 95 % CIs (no single σ\* threshold; a "drop to 90 % of clean" summary can be added only as a pre-declared descriptive statistic), entry-plane error at ε = 0, failure stage, ring contacts, steps to success.

## 5. Step 2 — representation check (point set → pose estimate)

- **Data:** render RGB-D along expert demos and held-out episodes (ideal depth first; E04's stereo S-curve degradation can be added later). Measure rendering and storage cost on a small batch first and write it here before scaling.
- **Point sets (same budget N, e.g. 1024, unless noted):**
  1. FPS after the DP3-default world-box crop;
  2. Ren-style static object quota (needle, ring, background);
  3. part quota (needle tip region + ring opening rim), GT masks for now;
  4. **high-budget reference** (e.g. 8192 points or the full cloud) as an estimator-capacity check: if this one is also poor, the estimator, not the allocation, is the limit.
  Reuse `lodsampling.baselines` (E10).
- **Estimator:** one small point-set network (e.g. PointNet), same architecture and training for all point sets, predicting the **same base quantities perturbed in Step 1** (needle pose, ring pose); relative pose is derived.
- **Split:** by episode, never by frame.
- **Metrics:** error per direction and in tilt; binned by phase / distance to the ring face, with emphasis on the last few cm before contact; tails (p90, p99) and jump rate (e.g. per-step error > 5 mm), not only RMSE. Note the probe measures what is decodable from the point set, not what a policy encoder keeps.
- **Check-in with RW after Step 2, with a cost estimate for Step 3.**

## 6. Step 3 — closed loop (the key test)

Point set → estimator → **same low-dim policy interface** → strict insertion result.

- **Conditions:** GT state; FPS estimate; object-quota estimate; part-quota estimate; high-budget estimate. Same other inputs, data split and training protocol.
- **Cross-fitting:** train the policy on **out-of-fold** estimates of its training demos (K folds by episode), so training-time estimates are as noisy as test-time ones. At test time use an estimator trained on all training episodes, on held-out inits.
- **Metrics:** strict success, entry-plane error, failure stage, contacts, time.
- **Seeds:** 1 seed to screen; 3 seeds on the contrasts that matter (FPS vs object vs part quota).

## 7. How to read the results

| Observation | What it supports |
|---|---|
| Step 1: little drop at errors the point sets plausibly produce | This policy is tolerant in this regime; check smaller clearance before investing in allocation |
| Step 2: FPS estimate already accurate before contact | Simple point sets may already hold enough relative-pose information; next question is whether policies use it |
| Step 2: part quota clearly reduces pre-contact error | There is room to improve state estimation; worth the closed loop |
| Step 2: all point sets poor, including the high-budget reference | Check estimator capacity, data coverage and observability first; do not attribute to the sensor yet |
| Step 3: part quota improves estimates **and** success over FPS / object quota | Evidence that better geometry improves behaviour in this interface (H1/H2, scoped) |
| Step 3: estimates improve, success does not | Policy / control is the limit at this clearance; see C6 (contact search) |

## 8. Deferred (TODO): shape-variation route

Not planned in detail yet. The second way fine detail can matter: a shape attribute that differs per episode, sits in mm-scale local 3D structure, and changes the required action, so it cannot be inferred from pose. Leading idea: keyed insertion (key angle / cross-section randomized per episode, key width as a fineness knob separate from clearance), buildable from boxes like the Threading ring. Needle-length variation was considered and rejected as effectively 1-D localization. Revisit after Step 3.

## 9. Budget and approvals

- Step 0: ≈ 3 GPU-h per clearance (E12 measured 1.33 h training + evaluation, ≈ 3 h wall), plus CPU demo generation (E13: ~100 rollouts in ~2 min, without rendering).
- Step 1: evaluation only under the round-1 protocol.
- Step 2: rendering cost unknown; measure first.
- Step 3: ≈ 3 GPU-h per policy condition at 1 seed → ≈ 15 GPU-h for five conditions at one clearance, before extra seeds. Rough; not a full budget.
- Rule: ask RW before any run (or cumulative stage) over ~24 GPU-h or ~8 h on the laptop.

## Notes

### 2026-11-02 · Step 0 start-state definition and ranges (fixed before generating data)

Code: `postgrasp.py`, `make_states.py`.

- **Post-grasp point.** Fresh D1 reset per seed (`np.random.seed(s); env.reset()`), 5 zero-action steps, then E13's expert through pre / descend / close / lift. The state is taken when the expert leaves `lift`: grip site at ring height + 6 cm, needle held in a top-down handle pinch.
- **Needle in gripper.** Uniform and independent, applied to the needle body in the grip-site frame. The perturbations are chosen to keep the handle faces in the pad planes (pads 16 mm on a 40 mm handle cube), so the pinch stays a valid contact:
  - along the needle axis ±6 mm;
  - vertical ±4 mm;
  - pitch about the pinch axis ±5°, about the grip site. At the tip lever arm (14 cm) this is up to ±12 mm.

  This is followed by 10 settle steps with the gripper closed. A state is rejected if the needle touches anything but the fingers after the move, or if the grasp is lost.
- **Why these ranges.**
  - They are wider than the expert's own slip (E13: p50 1.9 mm, p90 3.9 mm) and of the order of the demos' (8.8 mm, tilt p50 6°).
  - They are also wider than the Step 1 errors (1–3 mm, 5°). The policy then has to read the needle pose to align: with a fixed grasp it could ignore `object` and align from proprio alone, and Step 1 would measure nothing.
  - Pitch is the only rotation that stays a valid pinch. Yaw or roll in the hand would push the handle through a pad.
- **Ring pose.** D1's own tripod placement distribution, drawn by each seed's reset (x 25 cm, y 10 cm, yaw 30–150°; `threading.py:513-537`), so it is independent of the in-hand draw. No extra perturbation: D1's range is already much wider than a local jitter would add.
- **Seeds (disjoint):**
  - demo inits 100000 + k (150 built);
  - policy-test inits 200000 + k (110 built, first 100 used);
  - Step 2 estimator episodes 300000 + k (reserved).

  The in-hand draw uses `np.random.default_rng(seed)`. Rollout i additionally seeds torch/numpy with 10000 + i for diffusion sampling.
- **Episode reset from a saved state.** Reset with the same seed, set the flattened state, set the gripper's internal command to closed (robosuite keeps it outside the sim state), apply `RingShrink`, then 5 steps with zero arm action and the gripper closed.
- **Demo and episode end.** Demos stop 10 steps after the first strict threaded-through frame. Policy rollouts stop at the first strict success, at 20 steps without grasp, or at 200 steps (expert from these states: max 173, p50 ≈ 75).

### 2026-11-02 · Step 1 obs-key bypass audit (written down, not run)

What the Step 0 policy sees (`lowdim_encoder.LowdimEncoder` concatenates exactly `shape_meta.observation.lowdim`, frame_stack 1, no history):

| key | dims | content (robosuite / mimicgen `threading.py:367-450`) | reveals true needle / ring pose? | Step 1 treatment |
|---|---|---|---|---|
| `robot0_eef_pos` | 3 | EE position | no (robot) | keep true |
| `robot0_eef_quat` | 4 | EE orientation | no (robot) | keep true |
| `robot0_gripper_qpos` | 2 | finger joints | no: set by the 40 mm handle width, constant while grasped | keep true |
| `object[0:3]` | 3 | needle body world pos | **yes** | perturbed base quantity |
| `object[3:7]` | 4 | needle body world quat (xyzw) | **yes** | perturbed base quantity |
| `object[7:10]` | 3 | needle pos in EE frame | **yes**, derived | recompute from perturbed needle pose and true EE pose |
| `object[10:14]` | 4 | needle quat in EE frame | **yes**, derived | recompute |
| `object[14:17]` | 3 | tripod body world pos | **yes** (ring = fixed offset in tripod frame) | perturbed base quantity |
| `object[17:21]` | 4 | tripod world quat | **yes** | perturbed base quantity |
| `object[21:24]` | 3 | tripod pos in EE frame | **yes**, derived | recompute |
| `object[24:28]` | 4 | tripod quat in EE frame | **yes**, derived | recompute |

Not seen by the network: `hand_mat` / `hand_mat_inv` are in the obs dict, but they are read only by `preprocess_actions` / `postprocess_actions`, and only when `algo.eecf` is true (it is false; `adapt3r/algos/base.py:166-215`). They are EE-only anyway.

Implementation rules for Step 1:
1. Define errors in the ring entry-plane frame (u, v, tilt). Apply them as a rigid transform:
   - a needle-pose error moves the needle body so that the *tip* moves by the error;
   - a ring-pose error moves the tripod body about the ring centre.
2. Recompute `*_to_eef_*` with mimicgen's own formula (`T.pose_in_A_to_pose_in_B(obj_pose, world_pose_in_gripper)`) from the perturbed world pose and the true EE pose. Do not perturb the four blocks independently.
3. Quaternion sign: MuJoCo's `body_xquat` is not sign-canonicalized. Pick the sign of each perturbed quaternion closest to the true one, so a sign flip the policy never saw in training does not show up as an "error".
4. Check: with zero error the recomputed 28-d vector equals `object-state` to < 1e-6. With error, assert that no block still equals its true value (except the EE keys).
5. Min–max obs normalization is fitted on clean demos. Report when a perturbed obs leaves the training range (extrapolation, part of the round-1 distribution shift).
6. Remaining indirect channel: proprio + the true dynamics of the held needle. With frame_stack 1 and no history the policy cannot integrate it within a step; state this rather than call it a leak.

### 2026-11-03 · E14 stopped after Step 0; superseded

- Step 0 failed its gate at 3 mm: 22/100 strict held-out vs 0.90 on training inits ([REPORT.md](REPORT.md)). The GT-state policy is limited by imitation coverage and missing recovery data, not by input precision, so Steps 1–3 would mostly measure BC failure.
- RW rejected both remedies that would keep E14 alive:
  - a scripted controller in the loop;
  - training new point-cloud policies.
  - Reasons: their outcomes are unpredictable, and the cap is 48 h total run time to a conclusion.
- The 1 mm run was aborted at epoch 31/254 and not evaluated. Steps 1–3 were not run. The §4 obs-key bypass audit above stays as a written design only.
- **Next:** an inference-only local-coarsening test on the released SAM2Act checkpoint (RLBench), in a separate session.
