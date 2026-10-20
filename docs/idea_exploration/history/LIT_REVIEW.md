# Literature review, round 2: what each branch claimed, whether the evidence supports it, and what's still open

> **类型：冻结**（2026-10-15 原文，2026-10-19 移入 history/，正文未改）。其中仍有效的结论已并入现状文档：[lit/README](../../lit/README.md)（各分支结论）、[experiments/README](../../experiments/README.md)（建议复现的结果）。这里的“没人做过”类判断以现状文档为准。


2026-10-15 · Combined by the main session. Detailed reports for the five branches are in `lit/`. The criterion throughout is RW's: **someone having done it does not mean they solved it.** For each work we ask what it claims, whether the experiments support that claim, and what its limitations are.

| Branch | File | Coverage |
|---|---|---|
| A1 Robo3R and its dataset | [lit/A1_robo3r.md](../../lit/A1_robo3r.md) | Full paper, repo source, HF file listings |
| A2 Does better geometry/depth improve manipulation | [lit/A2_geometry_depth.md](../../lit/A2_geometry_depth.md) | 23 papers, 2017–2026 |
| B Point-cloud representation, downsampling, point budgets | [lit/B_pointcloud_sampling.md](../../lit/B_pointcloud_sampling.md) | About 25 papers, 2017–2026 |
| C Coarse-to-fine / 3D zoom | [lit/C_coarse_to_fine.md](../../lit/C_coarse_to_fine.md) | 22 papers, 2021–2026 |
| D 2D active vision, foveation, token budgets | [lit/D_active_foveation_tokens.md](../../lit/D_active_foveation_tokens.md) | 18 papers, 2022–2026 |

Items the main session re-checked against the source are marked ✔.

---

## 1. Conclusions per branch

### A1 Robo3R (RSS 2026): RW's criticism largely holds, with one correction
- ✔ **Only one table has a fair baseline, and it shows the gain comes mostly from the data.** In Table I, zero-shot MapAnything has a point error of 0.078. Fine-tuned on the same Robo3R-4M data (MA-FT) it drops to 0.010, versus 0.006 for Robo3R. About 94 % of the gap is explained by "training on the same data". MA-FT appears in no other table and in no downstream experiment; the downstream "Other FFs" baselines are all zero-shot.
- ✔ **The test set is rendered by the same pipeline**, with only objects, textures and environment maps held out. There is no quantitative real-world reconstruction test.
- **The 1.5 mm thin-object claim rests on figures only.** The point-error metric averages over the whole image, so it would hide thin structures.
- **The downstream experiments are small** (n = 16, motion planning n = 5, single run):
  - Insert Screw 7 → 15/16 is significant (p ≈ 0.006);
  - thin-object motion planning 2/5 → 5/5 is not (p ≈ 0.17);
  - grasping is not significant either.
- **The depth baseline is weak:** only a D455, no D405, no FoundationStereo; depth completion appears only in a qualitative figure.
- **Dataset Robo3R-4M** (Apache-2.0, 427.5 GB):
  - Franka FR3 only; 10 timesteps × 4 cameras per scene; ground truth is perfect rendered depth, masks, keypoints and camera parameters.
  - **No per-object metadata** (material or size labels), so the share of thin or transparent objects is unknown.
  - The test sets are 2 × 1k scenes (3.5 GB each) and can be used on this laptop; the training set cannot.
- **Implication:** to use it as a "fine reconstruction" dataset, we have to stratify by thin-structure pixel width ourselves.

### A2 Does better geometry improve manipulation
- **Established:** for transparent and reflective objects, restoring depth clearly improves grasping (ClearGrasp, DREDS, ASGrasp, D3RoMa, SimNet: +25–60 points, a few dozen trials each). SimSense (the SAPIEN active-stereo simulator we already use) raised zero-shot real grasping from 61 % to 96 %.
- **Controlled "depth quality → policy" evidence only appears from 2025:**
  - R3DP: DP3 drops from 57.6 % with GT depth to 28.2 % with Depth Anything V2 depth;
  - StereoPolicy: ToolHang drops from 84 % to 28 %;
  - CDM: sim-to-real goes from 0/30 with raw depth to 14–26/30.
- **Open:**
  - No paper sweeps thin-structure width (px/mm) × sensor × policy success.
  - Nobody separates sensing loss from pipeline loss.
  - Nobody has tested whether restoration models can fix the case where a thin structure gets background depth instead of a hole (our depth probe D).
  - Cable and thread papers mostly avoid depth altogether.

### B Point clouds, downsampling, point budgets
- **No published point-count ablation uses a precision task.** The existing curves come from ModelNet, LIBERO-90, real Pick&Place, RoboCasa and RoboTwin Easy.
- **"256/512 points is enough" has no experiment behind it.** DP3, EquiBot, Canonical Policy and EquiForm all just assume it. EquiForm contradicts itself: its own failure analysis blames uniform downsampling for losing small objects.
- **Where points go matters a lot under xyz-FPS:**
  - DP3 crop 78.3 → 45.3;
  - ✔ Ren et al. 2024 (MetaWorld, 10 hard tasks, 10 demos): equal points per category vs uniform sampling, 97.6 vs 61.4;
  - Point Cloud Matters: encode-then-FPS beats FPS-then-encode.
  These are not precision tasks, but **any allocation method must include "equal points per category" (Ren) as a baseline**.
- **Flat versus rising is probably decided by the setup:** curves are flat once the background is removed or the encoder can't use fine detail (PointNet max-pool only keeps a limited set of critical points), and rise when there is no crop (iDP3 1024 → 4096: 43 → 54 %, single-run p ≈ 0.08).
- ✔ **DP3's floor on MimicGen may partly come from Adapt3R's implementation:** its `dp3.yaml` sets `use_layernorm: false`, while original DP3 uses LayerNorm. EquiDiff reports DP3 at 12–23 % on Threading D2. Unconfirmed, because the settings also differ.

### C Coarse-to-fine / 3D zoom
- **The zoom itself has only been ablated on 18-task averages, never on insert peg:**
  - RVT-2 without multi-stage: 81.4 → 63.9;
  - VIHE without zoom: 77 → 63, the cleanest isolation;
  - Act3D going from 3 to 2 stages: −4.5.
  - ActiveVLA does not separate zoom from view selection; CLAP has no ablation of the crop.
- **With zoom held fixed, insert peg moves far more:**
  - changing SAM2Act's encoder: 28 / 58 / 69 / 84;
  - ARP → ARP+: 42.7 → 97.3;
  - 3D Diffuser Actor, without zoom: 65.6;
  - Act3D input resolution 256 → 512: 29 → 47;
  - other groups re-running RVT-2's 40.0 get only 28–31.
  So the precision gain cannot be attributed mainly to the zoom.
- **All 3D zoom methods are keyframe + motion planner; none are closed-loop.**
  - The zoom only re-renders the existing point cloud and adds no new measurement.
  - All of RVT-2's plug failures are small errors at insertion.
  - The only 0.5 mm result (Valassakis 2021) uses closed-loop wrist RGB; its depth variant scores 0 at 0.5 mm.
- **Open:** closed-loop, per-step 3D allocation evaluated on millimetre-level insertion, which nobody has done.

### D 2D active vision, foveation, token budgets
- **Six works compare allocations at the same budget**: LFA, Eye Robot v1, FoveaVLA, GridS, VLA-Pruner and DepthCache. All of them **only beat uniform, random or pruned baselines, not the dense model**, and their benchmarks are coarse or saturated: ✔ on LIBERO, GridS with a single token matches dense (96.6 vs 96.7), so LIBERO cannot test whether allocation preserves detail.
- **Only LFA in simulation beats dense** (ThreadNeedle 57 → 74), and the real robot goes the other way (Toothbrush 24 → 18). Its gaze network is also trained on extra human eye-tracking data.
- **No paper tests millimetre-level tolerance.** LFA's ThreadNeedle has 5 mm clearance per side, and its peg is 20 mm in a ~36 mm hole.
- ✔ **EyeRobot 2.0 has no physically moving camera.** It uses a static stereo camera, and the gaze views are synthesized by warping 1600×1200 images, while the baselines were trained on 256-resolution images. Its "replaces the wrist camera" conclusion is therefore confounded with input resolution.
- AV-ALOHA and "Active Vision Might Be All You Need" are the same paper (ICRA 2025).

---

## 2. Across branches: what the field has shown and what it hasn't

**Shown:**
1. Spending the budget on task-relevant regions beats spending it uniformly or on the background (DP3's crop, Ren's category sampling, RVT-2's multi-stage, LFA's fixed-budget foveation).
2. For transparent and reflective objects, better depth improves grasping.
3. Swapping in a better geometry module helps on the same data distribution (Robo3R, R3DP and others).

**Not shown, and why:**
1. **Nobody has turned precision demand into a variable.** No paper sweeps object width or task tolerance (mm) together with information budget (px, points, tokens) or sensing quality, and measures policy success. The "precision" tasks people use are loose: LFA's clearance is 5 mm per side, and none of the RVT-2 line reports a tolerance.
2. **Nobody separates sensing loss from pipeline loss** (cropping, grid resolution, downsampling, encoder). Our P2 shows that Adapt3R's pipeline erases Threading's critical geometry before sampling even happens; no paper reports a crop deleting critical geometry.
3. **Comparisons are systematically weak:**
   - baselines without the same training (Robo3R);
   - confounded resolution (EyeRobot 2.0);
   - saturated benchmarks (LIBERO);
   - only beating uniform or pruned baselines rather than dense ones (branch D);
   - small n with no significance tests (Robo3R, iDP3);
   - baseline implementations that may be broken (DP3 with LayerNorm off).
4. **Closed loop is missing.** 3D zoom is all keyframe; closed-loop local methods get detail from new wrist measurements or 2D attention. Nobody does per-step 3D allocation with millimetre insertion results.

**Implication for the project:** the open problem becomes more concrete and better backed than in ANALYSIS.md. A measurable research object would be: **"for a given tolerance and sensing quality, how much geometric information does a policy need, and how should it be allocated within a budget?"** The evaluation should report sensing loss and pipeline loss separately and compare against Ren-style category sampling, the dense model, and crop baselines. This is a first contribution that stands without needing a new algorithm, and it gives any later allocation method a fair yardstick.

---

## 3. Key results each branch should reproduce (not all papers; ordered by information/cost)

| # | Branch | Result to reproduce | Why | Laptop cost | Risk |
|---|---|---|---|---|---|
| 1 | C | **Evaluate the released RVT-2 checkpoint** (`ankgoyal/rvt`, 868 MB, non-commercial licence) on insert peg, plus an inference-time sweep of point-cloud density and noise | The flagship 3D zoom result. No training needed, so it shows directly how density and noise affect precise insertion | Inference only; setup about 1 day | CoppeliaSim/PyRep needs headless WSL2; the suggested cu113 PyTorch may not support sm_89 |
| 2 | D | **LFA sim ThreadNeedle**, Coarse vs Foveated (20 tokens each), adding the controls the paper lacks: centre, random and oracle gaze, plus a smaller hole | The only result that beats dense at a fixed budget; code fully released (MIT) | ~4 GB of GPU memory, 2–4 h per run (unverified); the Fine baseline needs about 21 GB and won't fit | Fine has to be skipped or trained elsewhere |
| 3 | A1 | **Thin-structure stratified evaluation on Robo3R's test sets**: stratify by pixel width and report thin-structure recall and Chamfer distance per stratum | Tests the 1.5 mm claim, which only has figures, and could become our "fine reconstruction" benchmark | 2 × 3.5 GB of data; inference with ~3.9 GB of weights, bf16 should fit in 8 GB (unverified) | No object metadata, so thin structures must be labelled by our own rules |
| 4 | A2 | **Run SwinDRNet / CDM / FoundationStereo (ViT-S, quarter resolution) on our SAPIEN thin-cylinder scenes** and see how far each shifts the width S-curve | Tests whether restoration models can fix "background-filled depth" | Inference only, 1–2 days | Checkpoint and environment compatibility |
| 5 | B | **Reproduce Ren et al.'s category sampling vs uniform** (MetaWorld, 10 demos, 97.6 vs 61.4), then move it to a precision task | Becomes the required baseline | DP3-level compute on MetaWorld, a few hours per run (to confirm); whether code is released is unknown | Reimplementation may be needed |
| 6 | B | Adapt3R on Threading: xyz-FPS, hand crop on/off × p ∈ {128, 1024}; plus a no-training critical-point analysis (which max-pool winners land on the needle) | Turns P2's mechanism into a policy-level conclusion; separates "points absent" from "points present but unused" | About 8 h; the analysis about 2 h | Success may be near 0 at 100 demos, so also log phase-wise action error |

Suggested order: #3 and #4 (inference only, decides whether the "sensing side" is worth pursuing) in parallel with #1 (setup risk, but no training) → #2 → #5 / #6. **None of these need large-scale training.**

---

## 4. Corrections to earlier documents

- **Robo3R as evidence:** ANALYSIS.md previously used Robo3R's "thin-object motion planning 2/5 → 5/5" as evidence that thin-structure failure is mainly a measurement problem. That difference is not significant (p ≈ 0.17), so the evidence is downgraded to "suggestive". Better-backed evidence now comes from our own depth probe D and from R3DP / StereoPolicy.
- **EyeRobot 2.0:** the earlier description of physically turning cameras was wrong. It warps views from a static stereo camera, and its conclusion is confounded with resolution.
- **DREDS** renders with Blender, not SAPIEN. SAPIEN's active-stereo simulation comes from SimSense (T-RO 2023).
- **DP3 floor:** "DP3 is about 0 % on MimicGen" may partly come from Adapt3R's implementation (LayerNorm off). When citing it, state the implementation source.
