# Results log

**Type: log** (append-only; corrections go in a new dated entry, as with the P2 erratum below).


Main-session summary of the experiment results. Details live in each `experiments/E0x_*/REPORT.md`.

## 2026-10-15 · Preliminary studies P1 / P2 / P3 / D (laptop, RTX 4060 8 GB)

Spot-checked by the main session: the 39 S1 tests pass in its venv; Adapt3R's `config/algo/encoder/adapt3r.yaml` has `do_hand_crop: true`, `num_points: 512`, `downsample_mode: feat`; `adapt3r.py:197-200` nearest-downsamples the xyz map to the feature-map size; the CLIP RN50 stops at layer1 (stride 4 → 128 px input gives 32×32); `dp3.yaml` has `do_hand_crop: false`.

### P1 · synthetic sampling (S1) → [experiments/E01_synthetic_sampling/REPORT.md](../../experiments/E01_synthetic_sampling/REPORT.md)
- Under uniform xyz-FPS, 1–10 mm cylinders get **~3 points at N=128 and 16–31 at N=2048 (1–2 % of samples)**; coverage 0.08 → 0.45. FPS allocates by geometric extent, so the count barely depends on diameter.
- At N=1024 on 1 mm, relative to FPS: camera quota ×1.5, gripper ball ×1.1 (depends on the task phase), weighted-max ×2.7, **hierarchical weighted ×3.7 (cov 0.94)**, mask-FPS cov 1.0 (privileged), oracle saturates at N=128.
- **For ≤2 mm, the ceiling is set by sensing**: the raw cloud holds only ~54 points on a 1 mm cylinder (10–25 at 84–128 px).
- The proposal heuristic's issues are confirmed numerically:
  - `max` swamps the hierarchy;
  - the kNN-linearity term gives the table weight ~0.3, which makes ε irrelevant, and 74 % of points stay on the table;
  - without the thin term, ε dominates the background share as predicted.
- The w² (surfaces) / w (lines) density law holds: fitted exponents 1.8–2.1 and 0.85–1.0.
- `lodsampling` (10 samplers, HANDOFF §9.3 interface) and the npz CLI are ready.

### P2 · MimicGen point-cloud audit (S2) → [experiments/E02_mimicgen_audit/REPORT.md](../../experiments/E02_mimicgen_audit/REPORT.md)
- **In the default Adapt3R pipeline, Threading's critical geometry is ≈0 points during align and insert.** The encoder actually sees a 32×32 grid per camera (2048 points). After the default hand-frame crop (keeps hand-frame z > 0, i.e. below the gripper), the needle has 0 points, the needle tip 0, and the ring rim 0–0.4 (corrected 2026-10-19; see below).
- At full 128 px the crop alone cuts the needle 47 → 0 (align) and 55 → 0.4 (insert), and the ring rim 23 → 0.2.
- **The wrist camera never sees the needle shaft in Threading** (the handle fills the view); in Square it does see the nut rim (1056 vs 247 points).
- **Explains Adapt3R's insensitivity to p**: candidates are capped at ~1500 after the crop, nearly all background. The bottleneck sits *before* sampling (grid resolution + hand crop + wrist occlusion).
- `encoder=dp3` uses the full 128×128×2 = 32k points, a world-box crop only, and xyz-FPS to 512.
- Data: depth is stored as uint16 mm, and back-projection in fp16 adds 0.35 mm median (max ~1 mm) error.
- 96 npz clouds in §6 format are in `data/p2_clouds/`.

### P3 · training cost (S2) → [experiments/E03_train_cost/REPORT.md](../../experiments/E03_train_cost/REPORT.md)
- Adapt3R + DP head on 100 Threading demos: 1.13 min/epoch, ~2.3 GB VRAM (3.1 GB at N=2048), 62 s per (failed) rollout, 1.12 GB per checkpoint. Data loading is not the bottleneck at 100 demos; untested at 1000 demos (34 GB on /mnt/d, 11 GB WSL RAM).
- Environment fixes needed:
  - pin `mujoco==2.3.7`;
  - `MUJOCO_GL=glx`, which renders on the CPU (llvmpipe);
  - an abstract-socket launcher so DataLoader works with TMPDIR on drvfs.
- Processing 1000 demos would take ~3.2 h with 12 processes and ~34 GB; only 100 were processed (3.4 GB).
- P4 estimate (N = 128/512/2048, 1 seed):
  - full settings: **~67 GPU-h**, so off this laptop;
  - reduced (100 demos × 102 epochs, 50 final rollouts): **~8.7 h**;
  - 200 demos × 50 epochs: ~8.6 h.
- Early-training loss was identical across N, consistent with P2.

### D · realistic stereo depth (S3) → [experiments/E04_stereo_depth_probe/REPORT.md](../../experiments/E04_stereo_depth_probe/REPORT.md)
- **SAPIEN 3.0.3 `StereoDepthSensor` runs natively on Windows on the RTX 4060** (CC 8.9), with two workarounds in our own code; ~75–100 ms per 720p frame. The CPU `ActiveLightSensor` is broken in SAPIEN 3.
- Thin-structure survival is governed by **width in pixels** (S-curve: ≤4.5 px → 0–10 %, 6–7 px → ~50 %, ≥7.6 px → 76–94 %, matching the 7×7 matching window).
  - With D415-like settings, 1 mm is lost at 0.3–0.6 m; 2 mm survives only at 0.3 m (56 %).
  - Lost pixels are **filled with the background depth** (+90–160 mm), not left as holes.
- Noise is not the cause (no-noise run gives the same result). Passive close-range stereo keeps thin objects but fattens them by about 2×; that result depends on texture.
- Not calibrated against a real sensor.

### Implications (main session)
1. **The pipeline, not the sampler, is the first bottleneck in default Adapt3R on Threading.** A P4 sweep over N inside default Adapt3R would very likely show nothing. P4 must first turn off the hand crop (`algo.encoder.do_hand_crop=false`) and/or use full-resolution clouds (`encoder=dp3`, or decouple the xyz map from the feature map).
2. This is itself a reportable course result: a concrete, code-located failure mechanism of the kind ANALYSIS.md asked for, and it explains Adapt3R Table 17.
3. Sensing caps ≤2 mm structures both in ideal sim (pixel count) and in simulated stereo (S-curve). The study should report the sampling share and the sensing share separately; P1 + D give the calibrated tools to do that.
4. Threading's wrist camera is occluded, so camera-quota ideas belong on Square, not Threading.

## 2026-10-15 · Reproductions #3 (Robo3R thin structures) and #4 (depth restoration on thin cylinders)

Spot-checked by the main session against `table_robo3r_wq_px.csv` and `scurve_fit.csv`. The numbers below match the reports.

### #3 Robo3R thin-structure stratified evaluation → [experiments/E05_robo3r_thin/REPORT.md](../../experiments/E05_robo3r_thin/REPORT.md)
- **The test sets contain almost no 1.5 mm objects.** Objects sit at a median of 1.11 m with fx ≈ 382, so 1 px ≈ 2.9 mm. Physically <2 mm pixels are 0.04 % of object pixels; with occlusion slivers removed, 0.009 %, or 9.3k px in 16k images. Objects are blocky toys, cups and 1–2 cm cylinders; no wires, needles or small holes. **The 1.5 mm claim cannot be tested on the paper's own test set.**
- **The paper's global metric reproduces** (6.4 mm vs the paper's 6 mm; π3 61.8 vs 61). But it is dominated by the table (82 % of valid pixels). Objects are 3.9 % of pixels, with L1 16.4 mm and a median 3D error of ~17 mm.
- **By pixel width Robo3R degrades smoothly (no stereo-style cliff), from a centimetre-level baseline.**
  - |dz|<5 mm: 13 % at 1–2 px → 28 % at >16 px.
  - rec@5mm: 15.7 % → 29 %.
  - After removing each object's depth offset, free on-table 1–2 px pixels have an 11.7 mm median residual vs 4.5 mm at >16 px.
  - Background-filling is rare (6–9 %); failures are wrong shape or whole-object depth offsets.
- Verdict: **the 1.5 mm claim is not supported quantitatively.**
- Cost: <1 GPU-h, 0.27 s/image, 6 GB VRAM. Disk: ~31 GB, of which 6.6 GB of tar.gz can be deleted.

### #4 Depth restoration / learned stereo on SAPIEN thin cylinders → [experiments/E06_depth_restore/REPORT.md](../../experiments/E06_depth_restore/REPORT.md)
- Tested FoundationStereo (ViT-S/L, full and half resolution), SwinDRNet (DREDS), CDM (D435/D405 models), plus hole filling and smaller SGM windows. 84 frames, 6 diameters (0.5–8 mm).
- **With active D415-like stereo, no model rescues structures under 6 px.**
  - Fraction of <6 px pixels within 5 mm: raw SGM 0.05, FS 0.02, CDM 0.06, SwinDRNet 0.02–0.04.
  - No model shifts the S-curve midpoint below raw SGM's w50 of 5.9 px.
  - **Background-filling gets worse**: 0.88 → 0.94–1.00. FS ViT-L at full resolution even flattens 5 mm cylinders. Its cost volume works at 1/4 resolution.
- **CDM is the exception**: it sees the cylinder in RGB and does not fill it with the background (bg 0.77), but its depth is offset by 20–45 mm and has heavy halos. This is likely an RGB domain gap with our renders, so it is not transferable to real cameras.
- **Turning the projector off is a strong control.** Passive raw SGM keeps <6 px structures at 0.64 (it fattens them about 2×); FoundationStereo on the passive pair keeps them (0.69) and removes the fattening.
  - So in this simulator, **the loss comes from the dot pattern and the matching window, not from missing learned priors.**
  - Caveat: this depends on our high-contrast texture and lighting.
- Cost: ~2 h 10 min of wall time. Disk: ~24 GB; CDM checkpoints could be slimmed to ~2.6 GB and preds/ (1.6 GB) regenerated.

### Implications (main session)
1. **Measurement loss is a separate loss term that current restoration models cannot fix**, at least with active stereo in simulation. It stays as an independent axis in the study design. The degradation model can use the raw-SGM S-curve directly.
2. **Robo3R-style feed-forward reconstruction trades "missing" for "centimetre-level wrong"** and its released test set does not exercise mm-level structures. A precision benchmark therefore has to be built by us (thin and tolerance-controlled objects at manipulation distances of 0.1–0.6 m), not taken from Robo3R-4M.
3. Passive stereo + FoundationStereo is the only promising "better sensing" configuration in sim. It is worth a real-camera check on a D415/D405 with the projector off, if hardware becomes available.
4. Disk: D: has 67 GB free (project ≈ 75 GB). About 10 GB is easy to reclaim (Robo3R tar.gz, r4 preds, slimmed CDM checkpoints).

### Cleanup (2026-10-15, at RW's request)
- Deleted the two Robo3R test-set tar.gz files (3.5 GB each). The extracted test sets (1000 scenes each) remain in `data/robo3r/test/`.
- Deleted `experiments/E06_depth_restore/preds/` (1.6 GB); it can be regenerated with the scripts in about 15 GPU-minutes.
- Slimmed the CDM checkpoints `cdm_d435.ckpt` / `cdm_d405.ckpt` to `{'state_dict'}` only (5.47 → 2.64 GB each). All 768 tensors were verified identical before replacing. The filename and load path are unchanged (`run_cdm.py` uses the `state_dict` branch).
- D: free space went from 67 GB to 81 GB.

### P2 erratum (2026-10-19) → [experiments/E02_mimicgen_audit/REPORT.md §8](../../experiments/E02_mimicgen_audit/REPORT.md)
- Found while building the result viewer (`viz/`): on the silhouette of thin parts, a few pixels were labelled as the object (needle, ring rim) while their depth was the table behind it. Back-projected, they became "needle" points lying on the table. The cause is probably MSAA on the depth render but not on the segmentation render (not verified separately). Adapt3R never reads segmentation, so only our labels were wrong, not the clouds Adapt3R sees.
- Fix: `audit.py` `clean_edge_labels` relabels object pixels that are ≥ 5 cm behind their nearest same-label neighbour as background. All 8 demos were re-run; points >15 cm from their part's main component dropped from 335 to 4.
- Effect: raw needle / ring counts drop 2–18 %. The survivors of the hand-frame crop were mostly these table points, so the conclusion gets stronger: in align/insert the needle has **0** points after the crop (was 0.2–0.4 in the Adapt3R input, 5.2 / 3.8 at full 128 px). Square changes by < 4 %. The P4 recommendations are unchanged.

## 2026-10-20 · E07 temporal anchor (offline, no training) → [experiments/E07_temporal_anchor/REPORT.md](../../experiments/E07_temporal_anchor/REPORT.md)

Setup: consecutive frames over reach → insert, MimicGen Threading and Square, demos 0–4 each (1215 frames; full 128 px cloud + Adapt3R input). Anchored samplers use a 50 % local / 50 % global quota with an 8 cm ball. Metrics are coverage and on-target within 5 mm.

- **The future-EE anchor helps little.** Numbers are at N = 512.
  - **Threading:** coverage now 0.13–0.22 → fut16 / EE-path 0.14–0.32. On-target ×1.6–2.1 in transport/align, ×1.05–1.3 in insert. Needle tip (0.01–0.03) and ring (0.07) stay uncovered in insert.
  - **Square:** single future point ×0.57–1.08; EE-path ball ×0.97–1.38.
  - **Cause:** the gripper holds the needle by the handle and stays 13–14 cm from tip and ring; 16 steps (0.8 s) ahead it is still 13.1 / 13.6 cm away.
- **A goal anchor closes the gap.** A ball on the static target (ring / peg centroid) plus the current EE gets coverage 0.91–0.97 in Threading align/insert. That is ≈ the privileged critical-centroid ball (0.98–0.99), with tip and ring 0.95–1.00. Square align/insert: 0.83–0.96.
- **Memory under synthetic occlusion.** All critical points are dropped, which gives 0.02–0.04 coverage; cached critical points from t−g… are then added.
  - Gap 2: Threading insert recovers 0.85–0.95 with any carry.
  - Gap 16: only the ground-truth per-part carry stays at 0.82–0.90. Static or gripper-rigid carry falls to 0.09–0.54 in align/insert.
  - Exponential forgetting (τ = 8) gains ≤ 0.05 and costs up to 0.4.
- **Adapt3R input, Threading:** still 0 critical points (median) in transport/align/insert, so anchors are moot there. Square has 22–53 points; future ≈ current, goal ×1.5–1.8.
- **Cost:** 5.5 min export + 34 min CPU evaluation; 349 MB in `runs/E07_temporal_anchor/`. New code: `lodsampling.anchor_balls`, `lodsampling.temporal`, `tests/test_temporal.py` (suite 46/46).

## 2026-10-20 · E08 tool-tip anchor (offline, no training; E07 §6.2 at RW's request) → [experiments/E08_tool_tip_anchor/REPORT.md](../../experiments/E08_tool_tip_anchor/REPORT.md)

Setup: E07's clouds and metrics, frames from the grasp frame (E07 `t_lift`) on, plus Square frames after closest approach. The anchor is `EE(t) · inv(EE(t_g)) · P_obj(t_g) · p_tool`: the needle free end, or the nut-rim centre. Versions:
- exact grasp-time pose;
- noisy pose: 2 / 5 / 10 / 20 mm + 1 / 3 / 5 / 10°, 3 draws per demo;
- the per-frame true tip as reference.

Anchored samplers use an 8 cm ball and a 50 % global quota (plus 4 / 2 cm balls for the tip alone). Release is taken from the gripper finger opening.

- **The tool-tip anchor reaches the interaction region.** Threading N = 512, r128:
  - align / insert: coverage tip 0.92 / 0.94, vs now 0.22 / 0.18, goal 0.82 / 0.93, now+goal 0.91 / 0.97, centroid 0.98 / 0.99. Needle tip and ring 0.97–1.00 (now: 0.01–0.07).
  - Distance to the needle tip is 0.8–1.1 cm (current EE: 13.6 cm).
- **`tip+goal` is the best non-oracle anchor across phases.**
  - Threading transport 0.98 vs now+goal 0.81.
  - Square transport 0.95 vs 0.83; align / insert 0.96–0.98.
- **Robust to the grasp-time estimate at the 8 cm scale.**
  - 20 mm / 10° error costs ≤ 0.06 coverage.
  - The needle itself settles 8–14 mm in the grasp after lift (demos 1, 3, 4); tip_r08 still equals tip_true_r08.
  - Error matters only for small balls: at 2 cm, needle-tip coverage falls 0.99 → 0.93 (10 mm) → 0.61 (20 mm). Small balls are worse overall here anyway.
- **It breaks after release.** In Square the gripper opens at t = 129–154; the carried point is then 8–10 cm off, and nut-rim coverage drops to 0.43 (true pose 0.84). tip+goal still gives 0.87, because the nut ends at the goal. A release test (gripper width) is required.
- **Adapt3R input:** Threading still has 0 critical points after the grasp. Square transport tip+goal 0.99 vs now+goal 0.93.
- **Cost:** 28 min CPU evaluation + ~1 min WSL rendering; 33 MB in `runs/E08_tool_tip_anchor/`. No library changes.

## 2026-10-21 · E09 demo audit (no training) → [experiments/E09_demo_audit/REPORT.md](../../experiments/E09_demo_audit/REPORT.md)

- **The demos are not aligned before contact.** Threading D1, 1000 demos, entry plane 1 mm outside the ring: reach 0.996; inside the 3 / 1 / 0.5 mm box 0.036 / 0.003 / 0.000; worst-axis offset p50 12.2 mm, p90 22.7 mm (hole half-width 8 mm). The tip lands on the ring face and slides in (p50 2 crossings, 25 frames from first contact to through; 0.4 % pass without touching).
- Plane at the ring face: 31 % inside 3 mm; 2 mm inside the opening: 73 %. Offsets are not explained by grasp or tripod pose (|r| < 0.13); two clusters, probably MimicGen source segments.
- Needle slip in the grasp after lift: p50 8.8 mm, p90 26 mm, settles ~1.75 s after lift; 42 % > 10 mm.
- Square D1: clearance 6.75 mm per side (hole 45.5, peg 32 mm); inside 3 mm 0.066; 58 % reach the bottom without contact.
- Implication: a pre-contact endpoint needs ε ≤ 0 or demos precise before contact. New code: `lodsampling.entry_plane` (5 tests).

## 2026-10-21 · E10 baseline-pipeline survival + fixed-budget allocation (no training) → [experiments/E10_baseline_survival/REPORT.md](../../experiments/E10_baseline_survival/REPORT.md)

- **DP3 default (Adapt3R `encoder=dp3`: loose world box + xyz-FPS) at 1024 keeps coverage 0.18–0.21 (Threading) / 0.17–0.19 (Square)**: 0.3–0.4 samples on the needle tip, 2.4–3.1 on the ring rim. iDP3 default (5 mm voxel + uniform, 4096, no crop): 0.41–0.44 / 0.49–0.53.
- Any mask-aware allocation reaches 1.00 at N = 512. Mask-free tool-tip+goal anchor: 0.92–0.98 after the grasp (0.59–0.76 in reach). EE-centred and FlowRAM-like ball-only allocations ≈ FPS on Threading (0.06–0.24).
- Thin (kNN linearity) term at equal mask and quota: Δ ≈ 0 when the quota suffices; +0.15 on Threading only when the quota is starved (q40/512); −0.04 on Square. E01's mask_fps ≥ hierarchical was a quota effect.
- E04/E06 D415 S-curve degradation is mild here: parts are 12–15 px at fx 920; ceilings 0.82–0.92 in Threading insert at 640–1280 px; ranking unchanged.
- Implication: the baseline loses ~80 % of the critical surface to sampling, not the sensor. The open question is where the mask/anchor comes from without privileged labels. New code: `lodsampling.baselines`, `lodsampling.degrade` (suite 57/57).

## 2026-10-21 · E11 baseline training (Threading D1, 100 demos, N = 1024, 1 seed) → [experiments/E11_baseline_training/REPORT.md](../../experiments/E11_baseline_training/REPORT.md)

- **Both baselines are at the floor.** DP3 + LayerNorm 1/100 (Wilson 95 % [0.002, 0.054]; the one success is suspect: tip never within 25 mm of the ring centre); Adapt3R xyz-only 0/100 ([0, 0.037]). Counts re-checked from `summary.json`.
- **They fail before the grasp:** no grasp 87/100 for both; the gripper closes 30–190 mm from the needle centre (demos 75–84 mm, on the handle) and earlier (frame 72 vs 90). Entry-plane / first-contact metrics are uninformative (1–2 crossings per policy).
- Training loss 0.52 → 0.055 for both encoders: loss does not separate them.
- Code findings: Adapt3R with `do_image=false` and default `downsample_mode=feat` collapses to one repeated point (use `pos`); `scripts/evaluate.py` calls `eval()` before loading, so trained EMA weights are never used (E03's eval used raw weights).
- Cost ≈ 9.9 GPU-h, wall 7.2 h, 3.7 GB (1.9 GB are duplicate checkpoints). Likely a data/schedule budget effect; next: 1000 demos or a longer schedule (CHTC), before any sampler comparison.

## 2026-10-22 · E12 GT-state policy (Threading D1, 100 demos, E11 schedule, 1 seed) → [experiments/E12_gt_state_policy/REPORT.md](../../experiments/E12_gt_state_policy/REPORT.md)

- **Above the floor:** 17/100 (Wilson 95 % [0.109, 0.255]); strict threaded-through (E13) 18/100. E11: DP3 1/100, Adapt3R 0/100. E11's one DP3 success is not strict-through.
- Same DP head, data, 101 epochs, batch 64, seed 10000 and eval protocol. Input: proprio + MimicGen `obs/object` (28-d, already in the processed hdf5) through a 2-layer MLP (`lowdim_encoder.py`, hydra override, no repo edits). No augmentation.
- **Failure moves from grasp to insertion:** no_grasp 87 % → 16 %; reached-not-threaded 3–4 % → 50 %. Closes on the handle like the demos (82 vs 81 mm from the needle centre). First ring contact p50 11.6 mm off axis in failures (demos 10.6).
- Successes cross the ring face at worst-axis p50 2.4 mm (100 % inside 3 mm at ε = −2 mm); failures p50 17.5 mm. Same envelope as E13.
- Loss 0.051 (E11 0.055): loss again does not predict success.
- Implication: E11's floor is partly perception (grasp) and partly data. At 100 MimicGen demos even true state reaches only 17 %, so a sampler comparison there is compressed; RQ2 needs more data or precise (expert) demos.
- Cost ≈ 3 GPU-h (train 1.33 h, eval 1.37 h), 1.6 GB.

## 2026-10-22 · E13 scripted expert + precision sweep (Threading D1, no learning, CPU) → [experiments/E13_scripted_expert/REPORT.md](../../experiments/E13_scripted_expert/REPORT.md)

- **Expert:** privileged per-step needle pose, OSC delta. 291/300 (0.970 [0.944, 0.984]), lax = strict on every rollout, median 164 steps. Entry plane ε = 0: worst-axis p50 0.71 mm, inside 3 / 1 mm 0.99 / 0.82; slip after lift p50 1.9 mm (demos 8.8).
- **Lateral offset held through straight insertion** (n = 98 solved inits per cell):
  - horizontal ≥ 0.97 to 2.5 mm, cliff at ≈ 3–3.5 mm realized offset, ≤ 0.06 from 5 mm;
  - downward 0.87 at 3 mm, 0.03 at 4 mm;
  - upward forgiven to 12 mm (0.99 strict, 0.43 lax): the needle pitches down in the pinch grasp and slides in.
- **Hole shrink (zero offset):** clearance 3 / 1 / 0.5 / 0.25 / 0.1 mm → 1.00 / 0.98 / 0.92 / 0.76 / 0.49. Ring contact before success 1 % → 98 %.
- Implication: Threading is a ≈ 3 mm (clearance) task for straight insertion and becomes sub-mm only with a shrunk hole. The MimicGen demos (31 % inside 3 mm at the face) succeed by sliding after contact, so they do not demonstrate pre-contact precision; the expert can generate precise demos.
- Cost: 5600 rollouts, 84 min wall on 10–12 CPU workers, 98 MB. No library changes (suite 57/57).

## 2026-11-03 · E14 Step 0, GT-state policy from post-grasp states (Threading D1, 3 mm, 1 seed); E14 stopped → [experiments/E14_relpose_sensitivity/REPORT.md](../../experiments/E14_relpose_sensitivity/REPORT.md)

- **Gate (≥ 70 % strict) failed at 3 mm:** 22/100 held-out (Wilson 95 % [0.15, 0.31]); 22/96 on expert-solvable inits. The same checkpoint scores 43/48 (0.90) on its own training inits. The expert scores 96/100 from the same states.
- Setup:
  - post-grasp starts (in-hand ±6 / ±4 mm, ±5° pitch; D1 ring placement);
  - 100 E13-expert demos (≈ 88 frames each);
  - E12's GT-state DP, ≈ 34.8 k steps.
- **Failures:**
  - 61 ring contact without threading, 17 never reached the ring plane, 0 drops.
  - Entry plane ε = 0, worst axis: p50 12.4 mm (successes 3.6, expert 0.75).
  - Lateral error stays flat at ≈ 15 mm over the last 25 mm, while the expert's goes from ≈ 3.6 to 0.75 mm.
  - Ring contact 0.87 (expert 0.01); the ring moved > 10 mm in 83/100.
  - Approach side −1: 4/42 vs 18/58.
  - Success by distance to nearest training init (terciles): 11/33, 9/33, 2/34.
- No temporal ensembling: 11/34 vs 8/34 with the default on the same inits. Lag is minor.
- 1 mm: demos built (expert 89/100 on test inits); training aborted at epoch 31/254; not evaluated.
- Implication: the bottleneck is BC memorization and missing recovery data, not input precision, so the policy cannot serve as the precision-limited probe E14 needs. RW stopped E14: no scripted controller in the loop, no new point-cloud policy training, 48 h total run-time cap. Next: an inference-only local-coarsening test on the released SAM2Act checkpoint (RLBench), in a separate session.
- Cost: ≈ 4.5 h laptop GPU wall, ≈ 10 min CPU, 3.1 GB (3.0 GB checkpoints, kept pending RW).

## 2026-11-03 · E15 SAM2Act local coarsening (RLBench, released checkpoint, inference only) → [experiments/E15_sam2act_local_coarsening/REPORT.md](../../experiments/E15_sam2act_local_coarsening/REPORT.md)

- **Gates:**
  - env runs in the existing WSL (CoppeliaSim 4.1 via WSLg, no sudo);
  - clearance: insert peg 2.5 mm/side + ±13° yaw; sort shape mixed (cube 1.6, cylinder ≈ 2.7 mm; star / moon ≥ 5 mm);
  - baseline insert peg 69/75 (0.92; paper 84 ± 5.7).
- **Intervention:** voxel-mean coarsening of the fused cloud inside the critical region (ring + target-pillar top; shape + hole; cup rims), before SAM2Act renders its views. Controls: the same inside equal-volume non-critical boxes.
- **Insert peg** (25 test episodes × 2–3 repeats):
  - success none 69/75; 2 / 5 / 10 / 20 mm = 46/50, 43/50, 51/75, 29/75; ctrl10 70/75; ctrl5 25/25; delete-region 1/25;
  - coarse10 vs ctrl10 p = 0.0001;
  - ring only at 20 mm 11/25, pillar top only 21/25;
  - failures are at seating, not grasping.
- **Mechanism (teacher-forced, same states for all conditions):**
  - positions move ≤ 2–4 mm (p90) even at 20 mm;
  - the grasp yaw read from the ring's shape changes > 5° in 64 % of episodes at 10 mm (controls 0–4 %), and the place keyposes do not compensate;
  - success is 0.92–0.94 below 10° grasp-yaw error, 0.54 at 10–15°, 0 above 25°;
  - at release, ring–pillar yaw > 13° in 28–33 % of coarse10 / 20 releases vs 0 % for none / control.
- **Sort shape** (1 repeat): none 16/25 (paper 64), 5 / 10 / 20 mm = 18 / 15 / 12, ctrl10 16. Losses only on the tight variations at 20 mm (9 → 4 of 17), star / moon unaffected.
- **Stack cups** (1 repeat): none 20/25 (paper 78); rims 5 / 10 / 20 mm = 22 / 20 / 20; cup-base control 18. No effect (loose task).
- Implication: the policy does use the critical part's local geometry, but at object-shape scale (5–10 mm voxels on 10 mm features, orientation), not sub-mm. Precision insertion in RLBench is limited by orientation from shape, which the coarse-to-fine keyframe policy reads once and does not re-check.
- Render resolution (from code / config): stage 1 ≈ 4.5 mm/px over 1 m, stage 2 ≈ 1.1 mm/px over 0.25 m (zoom ×4). The sensitivity cliff (≥ 10 mm) is above both scales and matches the ring's 10 mm bars. That the stage-1 pixel bounds the useful point density there is a hypothesis.
- Cost: ≈ 10 h laptop wall (sequential, one job fits in 8 GB). Disk ≈ 19 GB of D: (WSL VHDX growth ≈ 14.5 GB, mostly the reusable env; `third_party/sam2act` 4.4 GB incl. 3.3 GB test data; runs 134 MB); C: untouched. Removable later: env 13 GB + VHDX compaction, test data 3.3 GB.

## 2026-11-29 · Disk cleanup (at RW's request)

- Permanently deleted the local data, weights and venv of the finished E05 / E06 studies, plus two package caches (sizes in GiB): `data/robo3r` 17.6, `envs/robo3r` 5.2, `third_party/manip-as-in-sim-suite` 4.9, `third_party/FoundationStereo` 3.8, `third_party/DREDS` 1.9, `.cache/uv` 8.6, `.cache/pip` 2.8. The E05 / E06 numbers, small tables and figures stay in `experiments/`; re-running either study means downloading again (sources in each REPORT).
- D: free space went from 102.6 to 139.7 GB (+37.1, not the 44.9 listed). The gap is most likely files hardlinked between the uv cache and `third_party/Adapt3R/.venv` (`envs/wsl_env.sh` sets `UV_CACHE_DIR=.cache/uv`, and uv installs by hardlink on Linux by default), which stay on disk. After the deletion that venv still imports torch 2.4.0+cu121; `envs/win-p1` and `envs/r4_torch` still import too.
- Kept for now (≈ 25 GB, only needed if the MimicGen / Threading line continues): `third_party/Adapt3R` 8.5, `data/mimicgen` 6.7, `third_party/LIBERO` 0.7, and the E11 / E14 / E12 / E03 checkpoints in `runs/` 9.2. The WSL VHDX (`D:\WSL\UbuntuFinal\ext4.vhdx`, 61.3 GB, holds the E15 env) was not touched.

## 2026-12-01 · E16 LoD Token/Point Budget Study (Plan 1 PASS on RLBench 3DDA; Plans 2 & 3 Option 5 HARD NO-GO on ManiSkill3)

- **Plan 1 — RLBench · 3D Diffuser Actor (`exp/plan1-rlbench-3dda`, `D:\scripts\771-plan1\experiments\E16_3dda_token_budget\PLAN1_FINAL_RESULTS.md`):**
  - Minimal-diff single `gather` hook (`token_budget.py`, 0 edits to upstream 3DDA); oracle simulator GT region boxes (`regions.InsertPeg()` / `regions.ShapeSorter()`, fixed-budget upper bound); deterministic 25-episode clustered sign-flip permutation test (`n_perm=100,000, seed=0, +1`) with Holm correction across the two primary contrasts (`LoD vs Uniform`, `LoD vs LoD-ctrl`).
  - **Task 1 (`insert_onto_square_peg`, FT `step_10000.pth`, `N*=1024`, 4×75 = 300 primary / 900 total rollouts):** `dense 76.0% (57/75)` > **`lod_1024 58.7% (44/75)`** >> `uniform_1024 29.3% (22/75)` (**+29.3 pp**, Holm cluster $p=0.0099$) >> `lodctrl_1024 18.7% (14/75)` (**+40.0 pp**, Holm cluster $p=0.00024$). Same direction holds across frozen official weights (`49.3% vs 18.7% / 17.3%`, Holm $p \le 0.0040$) and `best.pth` (`53.3% vs 32.0% / 30.7%`, Holm $p=0.0321$).
  - **Task 2 (`place_shape_in_shape_sorter`, zero-shot frozen official weights, `0` Colab CU, 375 total rollouts):** Rep-0 exploratory sweep showed no bottleneck at `N=1024` (`dense 36%, uniform_1024 32%, lod_1024 44%`; GT post-FPS critical tokens `11.0/13.4` under uniform) and a clear bottleneck at `N=256` (16× compression). Extended `reps 1–2` at `N=256`:
    - **Held-out confirmation (`reps 1–2`, `n=50`):** `dense 48.0% (24/50)` > **`lod_256 26.0% (13/50)`** > `uniform_256 12.0% (6/50)` (`+14.0 pp`, cluster $p=0.120$) >> `lodctrl_256 4.0% (2/50)` (**+22.0 pp**, Holm cluster $p=0.0306$).
    - **Pooled descriptive (`reps 0–2`, `n=75`):** `dense 44.0% (33/75)` > **`lod_256 29.3% (22/75)`** >> `uniform_256 14.7% (11/75)` (**+14.7 pp**, Holm cluster $p=0.0377$) >> `lodctrl_256 6.7% (5/75)` (**+22.7 pp**, Holm cluster $p=0.0021$). GT keyframe `offline_cov` verified exact foreground-quota parity (`86.0 / 74.6` for both `lod_256` and `lodctrl_256`) while post-FPS critical tokens dropped `16.0/16.9 → 3.0/3.5 (uniform) / 2.0/2.3 (lodctrl)`.
- **Plans 2 & 3 — ManiSkill3 · DP3 / Lift3D (`exp/plan23-maniskill-lod @ 9159f5e`, `D:\scripts\771-plan23\experiments\E16_maniskill_lod\PLAN2_FINAL_REPORT.md`) — CLOSED (Option 5 HARD NO-GO):**
  - Gate G2-a PASS (float32 unprojection `1e-5 mm`, `z_min=+0.003 m` table=0%, 500/500 `physx_cpu` replay verified, `FPS` unsaturated `24 pts` vs `LoD 493 pts`).
  - Gate G2-b FAIL across all point-cloud models on `PegInsertionSide2mm-v1` (`100` frozen paired starts): World-DP3 `FPS 0/100` vs `LoD 1/100` (McNemar $p=1.0$); D0 `[15,17.5) mm` `0/27` both; 2×2 early-stop/chunking `0/20` all 6 cells; Hand-Frame + Adapt3R `AttentionExtractor` `FPS 0/100` vs `LoD 1/100` (`exec=2`) and `0/20` × 2 (`exec=8`).
  - 34D Oracle-State DP3 upper-bound probe (`probe_oracle_state_dp.py`, exact simulator GT state, 8k steps, `best@7k`, `exec=8`, stopped early at `n=30/50` on T4): `grasp 25/30 (83.3%)`, `ever 5/30`, **`final 4/30 (13.3%)`** (interim Wilson 95% CI `[5.3%, 29.7%]`, interim one-sided binomial $p=0.00151$ vs 40% pass bar). Removing perception error lifts success from ~0–1% to ~13.3% (Fisher $p=0.0101$ vs `1/100`), leaving insufficient headroom to compare LoD vs FPS. Plan 3 (`Lift3D`) gated off and not executed (code audit also confirmed XYZ-only slicing + random `Point_PN_scan` + single-step `bnmlp`). Unanimously approved by 3-model Round-3 review (`Gemini Pro` + `Claude Opus high` + `Codex gpt-6.2-astra high`).

## 2026-12-06 · E16 v2 & v3 Zero-Oracle VLM-LoD on 3D Diffuser Actor (Final Mainline Results)

- **E16 v2 — Hook H2 (`4096 → 204`, `bypass_fps=True`, [`V2_FINAL_RESULTS.md`](../../experiments/E16_3dda_token_budget/V2_FINAL_RESULTS.md)):**
  - Replaced simulator-oracle GT boxes with blind Step-0 VLM 2D grounding (`25/25` held-out target spoke ID, median 3D center error `2.09 mm` ring / `1.07 mm` target) + causal grasp-anchored rigid tracking (`vlm_grounding.py`, `vlm_tracker.py`).
  - Bypassing 3DDA's native `5×` FPS at Hook H2 caused severe `step=0` validation shock (`val_loss 6.19–9.82`) and yielded a null contrast after `10k` fine-tuning (`vlm_lod_fixed_204 50.7%` vs `feat_fps_204 49.3%`, `vlm_lod_stage_204 48.0%`, cluster $p=1.00$).
- **E16 v3 — Hook H1 (`bypass_fps=False`, unmodified 3DDA, 25% / 50% / 100% Frontier, [`V3_FINAL_RESULTS.md`](../../experiments/E16_3dda_token_budget/V3_FINAL_RESULTS.md)):**
  - Moved zero-oracle VLM-LoD back to **Hook H1** (immediately after `CLIP + FPN`, preserving native `5×` FPS and zero edits to `third_party/3d_diffuser_actor@4faf00b`), evaluated over `n=75` paired held-out test rollouts (`step_10000.pth`, exact $2^{nz}$ 25-scene cluster permutation with Holm-Bonferroni correction across the 2 pre-registered primary contrasts):
    - **`vlm_lod_h1_1024` (Ours, 25% `1024 → 204`):** **`43 / 75 = 57.3%`** `[46.0%, 67.9%]`, `100%` lift, `75/75` latched, Step-4 Post-FPS critical points `65.0`, Step-2 grasp yaw median `5.28°`.
    - **`stride2_1024` (Uniform Grid, 25%):** `25 / 75 = 33.3%` `[23.7%, 44.6%]` — **Primary H1 PASS:** **`+24.0 pp`**, Holm **`p = 0.03661`** (`25W / 7L`; `n=70` excluding 5 below-floor mover errors gives `p = 0.0588`).
    - **`uniform_1024` (Random, 25%):** `22 / 75 = 29.3%` `[20.2%, 40.4%]` — **Primary H2 PASS:** **`+28.0 pp`**, Holm **`p = 0.01101`** (`29W / 8L`; `n=70` Holm `p = 0.0185`).
    - **Oracle & Full References:** `lod_1024` (GT boxes, 25%) `58.7% (44/75)` (`−1.3 pp`, `p = 1.00`); `dense` (100%) `76.0% (57/75)`.
    - **50% Tier (`2048 → 409`, Colab A100 10k FT):** `checker_2048 52.0% (39/75)` vs `vlm_checker_2048 48.0% (36/75)` (`−4.0 pp, p = 0.795`, null), Pareto-dominated by 25% `vlm_lod_h1_1024` (`57.3%`).
    - **Systems Benchmark (RTX 4060, `B=1, L=1`, 50 interleaved rounds):** `vlm_lod_h1_1024` cuts encoder latency `2.68×` (`160.7 → 60.0 ms`, `2.8 ms` selection), total GFLOPs `72.4%` (`505.34 → 139.35`), post-CLIP GFLOPs `86.4%` (`423.73 → 57.74`), and model-only E2E latency `14.0%` (`1911.4 → 1643.3 ms`).
  - Interactive archived dashboards: [`e16_v3_dashboard.html`](e16_v3_dashboard.html), [`e16_3d_pointcloud_viewer.html`](e16_3d_pointcloud_viewer.html).
