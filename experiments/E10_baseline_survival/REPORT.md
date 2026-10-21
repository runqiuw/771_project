# E10 · Critical-geometry survival under the baselines' default preprocessing (Threading D1 / Square D1, no training)

2026-10-21 · code `experiments/E10_baseline_survival/` · clouds: E07's (`runs/E07_temporal_anchor/clouds/`, 128 px, both cameras) · degradation inputs `runs/E10_baseline_survival/degrade/` (165 MB) · per-frame csv `runs/E10_baseline_survival/survival.csv` (13 MB) · all tables [tables.md](tables.md), width statistics [width_stats.md](width_stats.md)

**Type: frozen.** Saved by the main session from the subagent's returned report text (subagents return findings as text).

## 0. Verdict

1. **The DP3 default does not keep enough critical geometry at 1024. iDP3's default keeps about twice as much, still under half.** Coverage is the share of true critical points with a sample within 5 mm, ideal depth, per phase (reach / transport / align / insert):

   | | DP3 default 512 | **DP3 default 1024** | iDP3 default 4096 | mask_fps 512 | tool-tip+goal 512 |
   |---|---|---|---|---|---|
   | Threading | 0.08–0.14 | **0.18–0.21** | 0.41–0.44 | 1.00 | 0.59 / 0.98 / 0.92 / 0.94 |
   | Square | 0.08–0.10 | **0.17–0.19** | 0.49–0.53 | 1.00 | 0.60 / 0.95 / 0.97 / 0.92 |

   - **In absolute points (Threading, DP3 at 1024):** 0.3–0.4 samples on the needle tip and 2.4–3.1 on the ring rim. Before sampling, the box-cropped cloud holds 2–5 and 27–36 points on these parts.
   - **iDP3 at 4096** puts 0.5–1.0 samples on the needle tip and 6–8 on the ring rim. 13 % of its samples (524 of 4096) land outside the world box, on walls and floor, because it has no crop.
   - **The sampling line has a lot of headroom:** 0.2 → 1.0 at the same N.
2. **Which allocation wins:**
   - **Ideal depth:** any allocation that knows the object mask saturates the metric at N = 512: mask_fps, mask + thin, and oracle all give 1.00. Without a mask, the tool-tip+goal anchor (E08) is the best: 0.92–0.98 after the grasp, 0.59–0.76 in reach (no tip before the grasp).
   - **Losers:** the EE-centred balls are no better than FPS on Threading. The 50 %-local ball gives 0.13–0.24, and the FlowRAM-like ball-only crop gives 0.06–0.19, because it fills the budget with gripper surroundings. On Square these give 0.26–0.41. Voxel + uniform gives 0.07–0.20.
   - **Degraded depth:** the ranking is unchanged, and every method is capped by what the sensor kept.
3. **Degraded depth hardly matters for MimicGen geometry at D415 pitch.** The needle is a 1 cm box and the ring rim is 4 mm thick, seen from about 0.6 m. At fx 920 that is 12–15 px wide, on the flat part of the S-curve (§2).
   - Depth loss on the critical parts: 1–19 % at 1280×720 and 14–40 % at 640×360.
   - Pre-sampling ceilings in Threading insert: 0.92 at 1280×720, 0.86 at 848×480, 0.82 at 640×360.
   - mask_fps at N = 1024 reaches these ceilings exactly. tool-tip+goal stays within 0.06.
4. **At equal mask and equal object quota, the thin term adds nothing once the quota saturates.**
   - q = 90 %, N = 512 / 1024, ideal: Δ coverage ≈ 0.000 on both tasks.
   - **It helps only when the object quota is too small**, and only on Threading: q = 40 %, N = 512: +0.15, better in 427 of 452 frames; degraded 640×360, q = 90 %, N = 512: +0.045.
   - **It hurts Square:** q = 40 %, N = 512 gives −0.04, worse in 253 of 285 frames. The nut rim and the peg are plate- and box-like, so the linearity term chases their edges.
   - E01's "mask_fps ≥ hierarchical" was a quota effect. With matched quotas, the thin term is a tie at a sufficient quota, a Threading-only gain at a starved quota, and a Square loss.

**Implication for the plan.** The baseline we will train (DP3-style xyz-FPS at 512–1024) loses 80 % of the critical surface to sampling, not to the sensor. Any object-aware allocation recovers it. The open question is therefore not "which weighting" but **where the mask/anchor comes from without privileged labels**. The tool-tip+goal anchor is the mask-free candidate that is already at 0.92–0.98 after the grasp. The kNN thin term is not worth carrying as a separate contribution on these tasks.

## 1. Setup

- **Frames:** E07's anchor-study frames: MimicGen `threading_d1` / `square_d1`, demos 0–4, every 2nd frame in reach / transport and every frame in align / insert.
  - Threading: 461 frames (reach 101 / transport 118 / align 109 / insert 133).
  - Square: 285 frames (102 / 155 / 20 / 8). Square align / insert are short, as in E07 / E08.
- **Clouds:** E07's `r128` clouds, both cameras, 128 px, every pixel valid (2 × 16384 points, checked per frame).
- **Phases:** E07's per-frame labels. E07's `t_lift` is the grasp frame.
- **Truth:** the cloud's critical points under ideal depth, inside the Adapt3R/DP3 world box (E07 / E08 metric; critical parts as in E02). Coverage: share of true critical points with a sample within 5 mm. On-target: samples within 5 mm of a part. Degraded conditions are scored against the same ideal truth.
- **Seeds:** one FPS seed per frame. The degradation Bernoulli seed is `1000·demo + t`.

### 1.1 Baseline emulations (R9: code read; `src/lodsampling/baselines.py`)

**DP3 as run by Adapt3R (`third_party/Adapt3R`)**
- `config/algo/encoder/dp3.yaml:19,22-23`: `num_points: 512`, `do_rgb: false`, `do_hand_crop: false`.
- `adapt3r/algos/encoders/point_cloud_base.py:18`: `do_crop=True`. Lines 51-53: MimicGen box `((-1,-1,0),(1,1,2))`.
- `adapt3r/algos/encoders/dp3.py:45-47`: all pixels of both cameras, flattened.
- `dp3.py:51,53`: the crop mask is applied as `pcd * mask`, so out-of-box points move to the origin and stay in the cloud.
- `point_cloud_base.py:89`: `dgl_geo.farthest_point_sampler(pcd, num_points, 0)`, i.e. xyz-FPS starting at index 0 over the zeroed cloud.
- Emulation: zero the out-of-box points, then FPS from index 0. Measured waste: exactly 1 sample per frame (the single origin point). The world box is loose (2 × 2 × 2 m), so the crop removes only walls and floor: about 31 k of 32.8 k points stay. Depth is used at float precision; Adapt3R's uint16-mm storage is irrelevant at 5 mm.

**iDP3 (`YanjieZe/Improved-3D-Diffusion-Policy`, branch main)**
- Read on 2026-10-21 through the GitHub raw pages (WebFetch). There is no local clone, so the line numbers come from that read.
- `diffusion_policy_3d/common/multi_realsense.py:77-101` (`grid_sample_pcd`): keys `floor(xyz/0.005)`, first point per voxel (`np.unique(..., return_index=True)`).
- Lines 229-242: grid sampling, then `np.random.choice(n, num_points, replace=True)` (zero padding if short), then shuffle. Line 250: `front_num_points=4096`.
- The only spatial limit is a camera-frame depth clip (near 0.1 m, far 1.0 m for the head camera), specific to the real L515 and **not emulated**. `idp3_default` therefore has no crop, and `idp3_box` adds the DP3 box.
- The training dataset re-samples uniformly to `num_points` (`dataset/gr1_dex_dataset_3d.py:91`, `point_process.uniform_sampling_numpy`).
- Emulation: `idp3_voxel_uniform`, first point per voxel, sampling with replacement. Padding is marked −1; it never occurred here.

### 1.2 Fixed-budget samplers (N = 512, 1024; inside the world box)

| name | what |
|---|---|
| FPS (DP3 default) | as above |
| voxel+uniform | iDP3 procedure inside the box |
| mask_fps (q90) | 90 % xyz-FPS inside the object mask (part id ≥ 2, simulator labels), 10 % global |
| mask q{90,40} ± thin | `weighted_fps_hier`, object tier = same mask, quota q, no EE tier, w = 1 + β·linearity; β = 3 (thin) vs β = 0. Same mask, same quota, same global fill. kNN linearity (k = 16, 2 cm) computed once per cloud |
| tool-tip+goal 8 cm | E08's tip carried from the grasp-time pose (`E08 evaluate.tip_tracks`) + E07's goal ball, 50 % local. Before the grasp and after release, the tip ball is replaced by the current-EE ball |
| EE ball 8 cm (50 %) | E07's `now_r08` |
| EE ball only (FlowRAM-like stand-in) | all N in the 8 cm EE ball, gripper points excluded, global fill only if the ball runs out. Stands in for a gripper-centred region allocation; not FlowRAM's method |
| oracle | 50 % on the critical labels of the condition's cloud |

## 2. Degraded depth (E04/E06 raw SGM): model and approximation

**Curve.** `experiments/E06_depth_restore/scurve_fit.csv`, group D415, method raw: correct(w) = 0.917 / (1 + exp(−(w − 5.89 px)/0.907 px)). The plateau is normalised to 1, so only width-driven loss is modelled. A lost pixel takes the depth of what lies behind it (E04: 88 % of lost sub-6 px pixels were background-filled).

**Width per pixel, from the segmentation** (`render_degrade.py`, reusing E07's set_state / camera code):
1. Re-render the MuJoCo segmentation at the angular pitch of a D415-class depth stream: fx = 920, res = 2·920·tan(fovy/2) — 762 px for agentview (fovy 45°), 1412 px for the wrist camera (fovy 75°).
2. Local thickness per mask (needle shaft, handle, ring rim, tripod; nut rim, nut handle, square peg): largest inscribed disk, radii 1–8 px in 0.5 px steps, width = 2r − 1, capped at 15 px. Tested in `tests/test_baselines_degrade.py`.
3. Per 128 px pixel: p_keep = mean of p(w) over the sensor pixels of its block that belong to an object (0 if none; only on aliased edge pixels).
4. Each object pixel (part id ≥ 2) of the 128 px cloud is lost with probability 1 − p_keep and moves to the 128 px point rendered with all task objects hidden (geom group 5 off), back-projected with E07's K and E.
5. Labels are kept, so mask samplers can be fooled.
6. 848×480 (`sgm848`) and 640×360 (`sgm640`) approximated by scaling the width by 0.663 and 0.5.

**Approximations:** same D415 curve for the wrist camera (a real wrist sensor would be D405-like, E04 §4.2); no projector shadow band and no 1–2 mm noise on kept pixels; hiding all objects for the background ignores a needle in front of the ring; per-pixel losses independent; widths from crisp simulator segmentation.

**Widths found** ([width_stats.md](width_stats.md), agentview):

| part | phases | width (px at fx 920) | p_keep at 1280 / 848 |
|---|---|---|---|
| needle shaft | reach → align | 14.2–14.7 | 0.98 / 0.92–0.97 |
| needle shaft | insert | 12.7 | 0.88 / 0.80 |
| needle tip | insert | 12.1 | 0.85 / 0.75 |
| ring rim | align / insert | 13.2 / 12.7 | 0.89–0.87 / 0.85–0.80 |
| nut rim, square peg | all | 13–15 | 0.92–1.00 |

Share of critical-part pixels moved to the background:

| | Threading needle tip / ring rim | Square nut rim / peg |
|---|---|---|
| sgm (1280) | 0.01–0.19 / 0.01–0.12 | 0.01–0.07 / 0.00–0.05 |
| sgm848 | 0.04–0.28 / 0.02–0.20 | 0.04–0.16 / 0.01–0.13 |
| sgm640 | 0.14–0.40 / 0.16–0.34 | 0.17–0.31 / 0.15–0.25 |

Losses are largest in Threading insert: the needle tip is seen end-on and the ring obliquely.

## 3. Part 1: survival under the default preprocessing

**Threading, ideal** (coverage; per part tip / ring; on-target points tip / ring):

| sampler | N | reach | transport | align | insert |
|---|---|---|---|---|---|
| box-cropped input | ~30.7 k | 1.00 (2.9 / 36 pts) | 1.00 (2.3 / 36) | 1.00 (4.0 / 28) | 1.00 (5.2 / 27) |
| DP3 default | 512 | 0.08 | 0.10 | 0.14 | 0.10 |
| **DP3 default** | **1024** | **0.21** · 0.22 / 0.22 · 0.4 / 2.9 | **0.21** · 0.35 / 0.24 · 0.4 / 3.1 | **0.21** · 0.29 / 0.27 · 0.4 / 2.8 | **0.18** · 0.13 / 0.21 · 0.3 / 2.4 |
| iDP3 default (no crop) | 1024 | 0.13 | 0.14 | 0.14 | 0.13 |
| **iDP3 default (no crop)** | **4096** | **0.41** · 0.29 / 0.42 · 0.7 / 7.6 | **0.42** · 0.34 / 0.43 · 0.5 / 7.5 | **0.44** · 0.47 / 0.44 · 1.0 / 6.2 | **0.42** · 0.42 / 0.42 · 1.0 / 5.9 |
| iDP3 + DP3 box | 4096 | 0.50 | 0.46 | 0.47 | 0.46 |

**Square, ideal:**

| sampler | N | reach | transport | align | insert |
|---|---|---|---|---|---|
| DP3 default | 512 | 0.09 | 0.08 | 0.08 | 0.10 |
| **DP3 default** | **1024** | **0.17** · 0.20 / 0.18 | **0.17** · 0.19 / 0.17 | **0.19** · 0.18 / 0.20 | **0.19** · 0.18 / 0.21 |
| iDP3 default | 1024 | 0.18 | 0.18 | 0.19 | 0.17 |
| **iDP3 default** | **4096** | **0.53** · 0.49 / 0.49 | **0.51** | **0.53** | **0.49** |
| iDP3 + box | 4096 | 0.57 | 0.55 | 0.54 | 0.54 |

- Under degraded depth these numbers barely move: at 640×360, DP3 at 1024 gives 0.14–0.21 (Threading) and 0.16–0.18 (Square); iDP3 at 4096 gives 0.34–0.38 and 0.44–0.50.
- Pre-sampling ceiling for Threading, reach → insert: sgm 1.00 / 1.00 / 0.97 / 0.92; sgm848 1.00 / 0.99 / 0.95 / 0.86; sgm640 0.96 / 0.97 / 0.92 / 0.82. Square ≥ 0.98 in all conditions.
- **The 128 px render is itself a bottleneck for the needle tip:** only 2–5 points per frame before any sampling.

## 4. Part 2: fixed budget (coverage, mean over frames)

**Threading:**

| sampler | ideal 512 | ideal 1024 | sgm640 512 | sgm640 1024 |
|---|---|---|---|---|
| FPS (DP3 default) | 0.08–0.14 | 0.18–0.21 | 0.07–0.11 | 0.14–0.21 |
| voxel+uniform | 0.07–0.08 | 0.14–0.17 | 0.05–0.06 | 0.11–0.14 |
| mask_fps q90 | **1.00** | **1.00** | 0.93 / 0.87 / 0.84 / 0.75 | **0.96 / 0.96 / 0.92 / 0.82** (= ceiling) |
| mask q90 + thin | 1.00 | 1.00 | 0.95 / 0.94 / 0.89 / 0.79 | 0.96 / 0.96 / 0.92 / 0.82 |
| mask q40, no thin / + thin | 0.69–0.75 / 0.86–0.87 | 1.00 / 1.00 | 0.35–0.49 / 0.41–0.60 | 0.65–0.87 / 0.77–0.94 |
| EE ball 8 cm (50 %) | 0.13 / 0.13 / 0.22 / 0.18 | 0.15–0.24 | 0.12–0.20 | 0.14–0.23 |
| EE ball only (FlowRAM-like) | 0.06–0.17 | 0.08–0.18 | 0.06–0.16 | 0.08–0.19 |
| **tool-tip+goal 8 cm** | 0.59 / **0.98 / 0.92 / 0.94** | 0.72 / 0.98 / 0.93 / 0.94 | 0.55 / 0.95 / 0.84 / 0.76 | 0.68 / 0.95 / 0.84 / 0.76 |
| oracle (labels) | 1.00 | 1.00 | 0.96 / 0.96 / 0.92 / 0.81 | same |

Per part, ideal, N = 512, align / insert: tool-tip+goal covers the needle tip at 1.00 / 1.00 and the ring rim at 0.97 / 0.97 (4.0 / 5.2 samples on the tip — all the tip points there are). The EE ball gives 0.21 / 0.01 (tip) and 0.06 / 0.07 (ring).

**Square:**

| sampler | ideal 512 | ideal 1024 | sgm640 512 | sgm640 1024 |
|---|---|---|---|---|
| FPS (DP3 default) | 0.08–0.10 | 0.17–0.19 | 0.08–0.09 | 0.16–0.18 |
| voxel+uniform | 0.09–0.10 | 0.16–0.20 | 0.09–0.11 | 0.16–0.19 |
| mask_fps q90 | **1.00** | **1.00** | 0.94 / 0.84 / 0.90 / 0.94 | 0.97–0.99 |
| mask q90 + thin | 0.99–1.00 | 1.00 | 0.84–0.94 | 0.97–0.99 |
| mask q40, no thin / + thin | 0.87–0.95 / 0.83–0.92 | 1.00 / 0.99–1.00 | 0.56–0.76 / 0.52–0.71 | 0.81–0.93 / 0.81–0.93 |
| EE ball 8 cm (50 %) | 0.27–0.39 | 0.33–0.41 | 0.25–0.38 | 0.32–0.40 |
| EE ball only (FlowRAM-like) | 0.26–0.37 | 0.27–0.40 | 0.26–0.36 | 0.26–0.40 |
| **tool-tip+goal 8 cm** | 0.60 / **0.95 / 0.97 / 0.92** | 0.76 / 1.00 / 1.00 / 0.99 | 0.56 / 0.93 / 0.94 / 0.88 | 0.75 / 0.99 / 0.97 / 0.96 |
| oracle (labels) | 0.93–0.99 | 1.00 | 0.72–0.86 | 0.88–0.97 |

The oracle drops below mask_fps under degradation because it spends 50 % on points that still carry critical labels but now lie on the table; mask_fps's 90 % budget also covers the remaining true points.

## 5. Thin term at equal mask and quota (paired, Δ = thin − no thin)

| | q90 N512 | q90 N1024 | q40 N512 | q40 N1024 |
|---|---|---|---|---|
| Threading ideal | −0.001 (0 better / 26 worse / 426 tied) | 0.000 (all tied) | **+0.149** (427 / 5 / 20) | −0.002 |
| Threading sgm640 | **+0.045** (299 / 43 / 110) | 0.000 | +0.084 | **+0.105** (389 / 14 / 49) |
| Square ideal | −0.004 (0 / 130 / 155) | −0.000 | **−0.043** (0 / 253 / 32) | −0.006 |
| Square sgm640 | −0.000 | +0.001 | −0.032 | −0.005 |

All conditions in tables.md §thin. Once the mask quota covers the object at 5 mm spacing, nothing is left for the thin term to redistribute (Threading objects are ~0.7–1.5 k points at 128 px; 460 points already cover them). When the quota is short, the linearity term concentrates on the needle and ring; on degraded clouds it down-weights the moved planar table points. On Square it chases plate edges and loses.

## 6. Caveats

- **The mask is privileged** (simulator part labels). mask_fps = 1.00 shows the sampling budget is not the limit once the object is known, not that a mask is available. The tip anchor uses a privileged grasp-time pose (E08 §5).
- **Coverage at 5 mm saturates** once a sampler spends ≳ 400 points on a small object; differences above 0.95 between mask variants are not meaningful (on-target counts in tables.md).
- **The degradation model is mild for these tasks:** MimicGen parts are 4–10 mm thick at ~0.6 m. A 1–2 mm needle or wire at the same distance would be at 1.5–3 px, where E04 measured near-total loss; that needs an MJCF change.
- Square align / insert have only 20 / 8 frames. Single FPS seed, one Bernoulli draw per frame.
- The iDP3 depth-range clip, Adapt3R hand crop (off for dp3) and uint16-mm quantisation are not emulated.

## 7. Cost, disk, R8

- Compute: `render_degrade.py` 10 demos in two WSL processes, ~7 min wall; `survival.py` 3 conditions × 10 demos on 10 Windows processes, 712 s, plus sgm640 304 s; `width_stats.py` + `summarize.py` < 2 min. ~4 h wall in total including writing and a usage-limit pause.
- Disk: `runs/E10_baseline_survival/` 177 MB; `experiments/E10_baseline_survival/` ~0.1 MB.
- R8: [r8_baseline.txt](r8_baseline.txt) vs [r8_after.txt](r8_after.txt) — WSL `.cache` 1735761387, `.local` 762689332, `%LOCALAPPDATA%\pip` 8738765, `%USERPROFILE%\.cache` 2315707338 bytes, identical before and after; no new files; no installs. iDP3 code read over the network, nothing downloaded.

## 8. Reproduction

```bash
# WSL (Adapt3R venv): sensor-pitch widths, survival probability and background depth (~7 min)
for t in threading square; do wsl -e bash -lc "cd '/mnt/d/scripts/771 project' && MUJOCO_GL=glx bash experiments/E02_mimicgen_audit/run.sh '/mnt/d/scripts/771 project/experiments/E10_baseline_survival/render_degrade.py' --task $t"; done
# Windows (envs/win-p1)
source envs/win-p1/env.sh
"$PY" experiments/E10_baseline_survival/survival.py --out runs/E10_baseline_survival          # ideal, sgm, sgm848, sgm640 (~17 min)
"$PY" experiments/E10_baseline_survival/summarize.py runs/E10_baseline_survival experiments/E10_baseline_survival
"$PY" experiments/E10_baseline_survival/width_stats.py > experiments/E10_baseline_survival/width_stats.md
"$PY" -m pytest -q tests      # 57 passed
```

`render_degrade.py` was refactored after the run to import `local_thickness` / `scurve_keep` from `lodsampling.degrade`; a re-render of 3 frames is bit-identical to the stored output.
