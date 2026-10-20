# E07 · Temporal anchor for point sampling (MimicGen Threading / Square, no training)

2026-10-20 · code `experiments/E07_temporal_anchor/` · clouds `runs/E07_temporal_anchor/clouds/` (2440 npz, 326 MB, gitignored) · per-frame csvs `runs/E07_temporal_anchor/eval/` (23 MB) · all tables [tables.md](tables.md)

**Type: frozen.**

## 0. Verdict

**The future-EE anchor beats the current-EE anchor only a little, and only on Threading. It never reaches the parts that matter at insertion.** At N = 512 on the full 128 px cloud (8 cm ball, 50 % local / 50 % global quota):
- **Threading:** coverage of the critical surface rises from 0.13–0.22 to 0.14–0.32. The gain is largest in transport and align (on-target ×1.6–2.1 for k = 16; coverage ×2.5 while the needle tip is 6–12 cm from the ring) and smallest in insert (×1.05–1.3).
- **Square:** a single future point is neutral to harmful (×0.57–1.08). The EE path ball (path16) is ×0.97–1.38.
- **Why the gap stays open:** the gripper holds the needle by its handle, and through align and insert the gripper stays 13–14 cm from the needle tip and the ring. The demo EE 16 steps (0.8 s) ahead is still 13.1 / 13.6 cm away, so needle-tip coverage stays at 0.01–0.03 and ring coverage at 0.07.
- **What closes the gap is anchoring at the interaction point, not at the future gripper.** A ball on the static task target plus the current EE gives coverage 0.91–0.97 in align and insert, close to the privileged critical-centroid ball (0.98–0.99), and needle-tip and ring coverage of 0.95–1.00.
- **Memory recovers coverage under occlusion when the carry is right.** Dropping every critical point in the current frame cuts coverage to 0.02–0.04. Adding cached critical points (memory-quota sampler) recovers the following:

  | Gap / carry | Threading insert | Square (all phases) |
  |---|---|---|
  | 2-frame gap, any carry (static, gripper-rigid, ground-truth) | 0.85–0.95 | 0.87–0.94 with ground-truth part motion |
  | 16-frame gap, ground-truth part motion (no decay) | 0.82 | 0.82–0.90 |
  | 16-frame gap, static or gripper-rigid carry (align / insert) | 0.21–0.54 | 0.09–0.34 |

  Exponential forgetting (τ = 8 frames) raised coverage by at most 0.05 (Square transport, gripper-rigid carry, 16-frame gap), and it cost up to 0.4 at long gaps.
- **On the default Adapt3R input none of this matters for Threading:** there are 0–1 critical points per frame (E02), so no anchor has anything to select.

## 1. Setup

- **Data:** MimicGen `threading_d1` and `square_d1`, demos 0–4. Every frame from E02's `reach` timestep (half the lift time) to closest approach, 2.5–4.7 s at 20 Hz: 678 Threading frames, 537 Square frames.
- **Rendering:** the code reuses E02 `audit.py` unchanged: rendering, back-projection, part labels including the 2026-10-19 `clean_edge_labels` fix, and the Adapt3R-input emulation. E07's frame `threading_d0_t113` is bit-identical to E02's (points, part ids, `ee_pos`).
- **Two cloud variants per frame (PRELIM_PLAN §6 schema):**
  - `r128`: both cameras, full 128 px, about 32k points. The evaluation applies the Adapt3R / DP3 world box.
  - `adapt3r`: the 32×32 grid, uint16 mm, fp16, world + hand crop, about 1.5k points.
  - Extra keys: `ee_mat` and `part_pose` (the pose of the rigid body each part belongs to). A per-demo `*_traj.npz` holds EE and part poses for every frame.
- **Phases:** the per-frame rule extends E02's three timesteps:
  - `reach`: before the object is lifted by 2 cm;
  - `transport`: until the tip–target distance last exceeds 6 cm;
  - `align`: from there while the distance is > 2 cm (Threading) or > 3 cm (Square);
  - `insert`: below that distance.
  - The Square drop is fast, so Square has only 20 align frames and 8 insert frames (§5).
- **Evaluated frames:**
  - Anchor study: every 2nd frame in reach/transport and every frame in align/insert, which gives 461 Threading and 285 Square frames.
  - Memory study: every 4th frame in reach/transport and every frame in align/insert.
- **Samplers** (`lodsampling`; 50 % local / 50 % global safety quota in every anchored variant; robot points excluded from the local tier):

| name | local tier anchored at | free at test time? |
|---|---|---|
| `fps` | none (uniform xyz-FPS) | yes |
| `now_r08` | current EE, ball 8 cm (`anchor_balls`, = `global_plus_gripper` with 50 %) | yes |
| `fut{4,8,16}_r08` | demo EE at t+k | **no**: the action label (upper bound for a predicted EE) |
| `path16_r08` | union of balls at EE(t), EE(t+4) … EE(t+16) | no |
| `goal_r08` | centroid of the static target part (ring rim / square peg), averaged over the demo window | stands in for a detected target; no action leak |
| `now+goal_r08` | union of current-EE ball and goal ball | as above |
| `centroid_r08` | centroid of the current frame's critical points | no (best a single ball can do) |
| `mask_fps`, `oracle` | object mask (90 %) / critical mask (50 %) | no |

  The `_r04` variants use a 4 cm ball.
- **Metrics:**
  - on-target = number of samples within 5 mm of a critical point;
  - coverage = fraction of the frame's (visible) critical points that have a sample within 5 mm, overall and per part;
  - anchor distance = distance from the anchor to the nearest critical point.
- **Critical parts** are as in E02: needle, needle_tip, ring_rim for Threading; nut_rim, peg_square for Square.

## 2. Anchor → critical distance (cm, r128, mean over frames)

| Threading | now: needle / tip / ring | fut16: needle / tip / ring | path16 (nearest of 5) | goal: needle / tip / ring |
|---|---|---|---|---|
| reach | 7.8 / 15.1 / 39.4 | 8.0 / 14.0 / 37.7 | 5.9 / 12.7 / 36.3 | 39.3 / 43.1 / 0.8 |
| transport | 8.0 / 13.4 / 26.3 | 8.0 / 10.6 / 19.9 | 4.8 / 8.5 / 19.8 | 17.7 / 16.5 / 0.8 |
| align | 5.9 / 13.6 / 16.8 | 5.3 / 11.5 / 15.3 | 4.6 / 11.4 / 15.0 | 3.7 / 3.5 / 2.8 |
| insert | 7.2 / 13.6 / 14.5 | 6.9 / 13.1 / 13.6 | 6.6 / 12.8 / 13.4 | 1.9 / 1.1 / 1.5 |

| Square | now: nut rim / peg | fut16 | goal |
|---|---|---|---|
| reach | 4.9 / 27.1 | 9.0 / 25.4 | 21.8 / 0.8 |
| transport | 4.1 / 11.0 | 6.8 / 7.1 | 8.2 / 0.8 |
| align | 5.0 / 6.6 | 6.2 / 7.5 | 2.3 / 1.8 |
| insert | 4.8 / 6.4 | 7.0 / 7.9 | 2.8 / 0.8 |

The E01 observation (EE 4–24 cm from the target) holds here too. Moving the anchor 0.2–0.8 s into the future shortens the Threading tip and ring distance by only 0.5–6 cm. In insert the shortening is under 1 cm, because by then the gripper barely moves and the tool offset (≈ 13 cm) dominates.

## 3. Future vs current anchor (r128, N = 512)

Coverage of all critical points (on-target count in brackets):

| Threading | fps | now | fut4 | fut8 | fut16 | path16 | goal | now+goal | centroid | mask_fps | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reach (101 fr.) | 0.09 (2.7) | 0.13 (5.1) | 0.15 (6.1) | 0.15 (7.1) | 0.14 (5.9) | 0.17 (7.1) | 0.64 (37.5) | 0.59 (19.5) | 0.35 (14.9) | 1.00 | 1.00 |
| transport (118) | 0.10 (2.4) | 0.13 (6.8) | 0.18 (11.7) | 0.19 (12.6) | 0.21 (14.2) | 0.25 (18.2) | 0.78 (37.4) | 0.81 (39.4) | 0.83 (42.5) | 1.00 | 1.00 |
| align (109) | 0.14 (3.3) | 0.22 (17.2) | 0.25 (21.5) | 0.28 (24.5) | 0.30 (27.0) | 0.32 (28.3) | 0.82 (63.6) | 0.91 (73.0) | 0.98 (87.4) | 1.00 | 1.00 |
| insert (133) | 0.11 (2.6) | 0.18 (14.7) | 0.19 (15.4) | 0.20 (16.1) | 0.22 (18.9) | 0.23 (19.3) | 0.93 (63.5) | 0.97 (67.0) | 0.99 (70.7) | 1.00 | 1.00 |

| Square | fps | now | fut4 | fut8 | fut16 | path16 | goal | now+goal | centroid | mask_fps | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reach (102) | 0.09 | 0.27 | 0.26 | 0.22 | 0.18 | 0.26 | 0.51 | 0.60 | 0.75 | 1.00 | 0.93 |
| transport (155) | 0.08 | 0.39 | 0.42 | 0.38 | 0.30 | 0.54 | 0.71 | 0.83 | 0.80 | 1.00 | 0.96 |
| align (20) | 0.08 | 0.36 | 0.34 | 0.32 | 0.31 | 0.42 | 0.98 | 0.96 | 0.97 | 1.00 | 0.99 |
| insert (8) | 0.10 | 0.37 | 0.29 | 0.21 | 0.21 | 0.39 | 0.98 | 0.83 | 0.97 | 1.00 | 0.98 |

**Per part, Threading, N = 512:**

| part (insert) | now | fut8 | fut16 | path16 | goal | now+goal |
|---|---|---|---|---|---|---|
| needle shaft | 0.28 | 0.31 | 0.36 | 0.36 | 0.89 | 0.98 |
| needle tip | 0.01 | 0.02 | 0.03 | 0.01 | 1.00 | 1.00 |
| ring rim | 0.07 | 0.07 | 0.07 | 0.07 | 0.97 | 0.97 |

The modest gains of the future anchor come almost entirely from the needle shaft next to the gripper. In align the shaft goes 0.34 → 0.51 with fut16, while tip and ring stay flat.

**Phase-free view** (Threading, binned by needle-tip-to-ring distance, N = 512): the future anchor helps most in the 6–12 cm bin (33 frames, the end of transport). There, coverage goes now 0.17 → fut16 0.43 (×2.5) and the needle shaft goes 0.25 → 0.87. In the 0–2 cm bin the gain is 0.18 → 0.22.

**Robustness across demos:** on Threading, fut16 ≥ now in every demo, phase and N. Demo 1 is flat at 0.07 for both: its critical points are mostly the ring, far from the EE. On Square the sign depends on the demo. In align, demos 1 and 3 drop (0.42 → 0.06, 0.44 → 0.12) while demo 4 rises (0.62 → 0.81), because the nut is already at the gripper and the EE path then moves away from the rim.

**Budget and radius:**
- The ranking is the same at N = 256 and 1024 (see [tables.md](tables.md) §3–4). At N = 1024, uniform FPS catches up with the current-EE ball on Threading (0.18–0.21 vs 0.15–0.24).
- A 4 cm ball is worse than 8 cm for every EE-based anchor (Threading insert: now 0.09, fut16 0.11), because the EE ball then holds mostly the needle handle. It is fine for the centroid (0.89).

**Adapt3R-input variant:**
- **Threading:** the median number of critical points per frame is 0 in transport, align and insert (mean 0.05–0.13; 88–95 % of frames have none), and 1 in reach. Every sampler is therefore equivalent there. That is E02's result, unchanged.
- **Square:** 22–53 critical points per frame. The future anchors match now (×0.99–1.05; insert fut8/16 0.74 vs 0.62 over 8 frames). Goal / now+goal reach 0.92–0.97 in transport, align and insert.

## 4. Occlusion + memory (r128)

**Protocol:**
- At frame t, all critical points are dropped.
- The memory is the critical points of frames t−g, t−g−2 and t−g−4, carried to t in one of three ways:
  - **identity**: assume they are static;
  - **ee_rigid**: move them with the EE motion;
  - **gt_pose**: move them with the ground-truth motion of their own part.
- Each cached point is kept with probability exp(−age/τ), τ ∈ {8, ∞}.
- The memory points are appended to the current cloud.

**Samplers:**
- `mem_quota` gives the memory points the 50 % local quota and falls back to FPS when there is no memory.
- `now_r08` and `fps` are memory-unaware.

**Metric:** coverage of the true current critical points. `visible` is the unoccluded frame with `oracle_critical`, which is the ceiling of mem_quota.

Coverage with `mem_quota`, N = 512 (τ = 8 / τ = ∞):

| Threading | occluded | gap 2: id / ee / gt | gap 8: id / ee / gt | gap 16: id / ee / gt |
|---|---|---|---|---|
| reach | 0.03 | .93/.94 · .56/.60 · .98/.99 | .78/.91 · .13/.21 · .84/.98 | .46/.89 · .04/.07 · .51/.97 |
| transport | 0.04 | .77/.78 · .31/.32 · .96/.98 | .68/.75 · .16/.20 · .81/.91 | .45/.75 · .07/.12 · .50/.86 |
| align | 0.03 | .81/.85 · .75/.78 · .89/.91 | .39/.49 · .47/.53 · .74/.82 | .21/.37 · .23/.41 · .43/.75 |
| insert | 0.03 | .85/.88 · .85/.88 · .93/.95 | .44/.57 · .50/.62 · .77/.89 | .21/.49 · .30/.54 · .46/.82 |

| Square | occluded | gap 2: id / ee / gt | gap 8: id / ee / gt | gap 16: id / ee / gt |
|---|---|---|---|---|
| reach | 0.02 | .81/.81 · .46/.44 · .92/.92 | .75/.79 · .27/.27 · .87/.90 | .57/.75 · .19/.19 · .72/.89 |
| transport | 0.02 | .50/.49 · .52/.50 · .92/.92 | .39/.40 · .42/.38 · .85/.88 | .24/.35 · .36/.31 · .66/.84 |
| align | 0.03 | .50/.49 · .66/.65 · .93/.94 | .26/.27 · .53/.56 · .87/.91 | .22/.28 · .28/.34 · .71/.90 |
| insert (8 fr.) | 0.02 | .38/.36 · .21/.20 · .87/.89 | .29/.31 · .14/.14 · .79/.87 | .24/.31 · .09/.15 · .58/.82 |

Median carry error against the ground-truth carry, in mm, for gap 2 → 16:
- Threading insert: identity 3.3 → 18, ee_rigid 2.7 → 8.7.
- Threading transport: identity 5.5 → 42, ee_rigid 40 → 180. In transport, ee_rigid wrongly moves the static ring with the hand.
- Square insert: about 30–80 for both. The nut is released and drops, so it follows neither the world nor the hand.

**Reading:**
1. Memory is what restores coverage under occlusion. Without it every sampler falls to 0.02–0.06, and anchoring alone cannot fix that.
2. Coverage is limited by the carry, not by sampling. mem_quota tracks the memory's own ceiling within 0.01–0.1.
3. A single global carry model is only right for part of the scene:
   - identity is right for static parts (ring, peg, the needle before grasp);
   - ee_rigid is right for the held part while it is held;
   - only per-part motion (gt) stays above 0.8 at 0.4–0.8 s gaps.
   - A practical memory therefore needs at least a held-vs-static split, i.e. which points move with the gripper.
4. Memory-unaware samplers keep only what they had anyway. With memory, `now_r08` on Threading insert recovers 0.17 of its 0.18 visible coverage, which is still low.
5. Exponential forgetting barely helps coverage (at most +0.05, only for a wrong carry) and costs up to 0.4 with a right one. Its job is to bound how long wrong points persist, which this metric does not reward. Whether that matters has to be judged on the policy side.
6. Even ground-truth memory is below 1 at gap 2 (0.89–0.95), because the visible faces change with the viewpoint and the wrist camera moves.

## 5. Caveats

- **Future EE positions are the demo's own future actions.** This is an upper bound: a policy's predicted chunk is noisier, and early in training it is wrong.
- **The goal anchor comes from labelled target-part points** averaged over the demo window. It stands in for a target pose or detector, which is cheap here (ring and peg are static) but not free.
- **Square align and insert have few frames** (20 and 8; the nut drops in about 0.3 s). The Square conclusions rest mainly on reach and transport and on the distance bins (tables.md §5b).
- **The occlusion is synthetic.** All critical points are removed and no occluder geometry is added. Memory points are selected with the critical labels (privileged). The carry uses ground-truth EE and part poses. No depth noise.
- **"Critical" includes the whole 12 cm needle shaft.** The shaft is next to the gripper, which inflates every EE-anchored on-target count relative to the tip and ring that matter for threading. The per-part tables separate them.
- Single FPS seed per frame. Results are pooled over frames, so demos with longer phases weigh more (per-demo spread in §3).

## 6. Implications

1. Temporal guidance should point at the **interaction region**: the tool tip and the target, i.e. FoveaVLA-style "next interaction region". It should not point at the future gripper position. With a held tool the two differ by the tool length (≈ 13 cm in Threading), which is larger than any ball radius we would use.
2. A non-privileged version needs (a) the target location, which is static and can be detected once, and (b) the held-tool offset, i.e. where the tip is relative to the hand. Both are cheaper to estimate than a future trajectory. Testing (b) offline is the obvious next step: an anchor at the current tool tip from the grasp-time object pose, carried with the EE.
3. Memory is necessary under occlusion. It works only with a held-vs-static split of the carry, and decay does not buy coverage.
4. None of this reaches the policy in the default Adapt3R Threading pipeline until the hand crop and the 32×32 grid are changed (E02 §5). Any policy test of temporal anchors needs that change first.

## 7. Cost and reproduction

- Export: 5.5 min for 1215 frames × 2 variants (llvmpipe, about 0.3 s/frame). Evaluation: 34 min wall on 10 CPU processes (Windows, `envs/win-p1`). No GPU, no training.
- Disk: clouds 326 MB and csvs 23 MB in `runs/E07_temporal_anchor/`. The repo gets about 100 KB (code + tables).
- Commands: [README.md](README.md). Unit tests: `tests/test_temporal.py` (anchor_balls, carry, decayed_memory); the full suite passes (46 tests).
