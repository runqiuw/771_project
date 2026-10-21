# Experiment index

**Type: living.** This folder holds experiment *management* (index, results log, plans). Code, REPORTs and figures are in the top-level [../../experiments/](../../experiments/). Results log: [RESULTS.md](RESULTS.md) (append-only). Original P1–P5 plan: [PRELIM_PLAN.md](PRELIM_PLAN.md) (frozen).

One row per experiment. Phase / status live here, not in the directory tree. Code + REPORT + figures + small tables are in `experiments/<ID>/`; big outputs (logs, checkpoints, npz) are in `runs/<ID>/` (gitignored).

| ID | Question | Phase | Status | Conclusion (see REPORT) | Env | Old name |
|---|---|---|---|---|---|---|
| E01_synthetic_sampling | How many points does uniform FPS give thin structures, and what do weighted samplers change? | prelim | done | 1–10 mm cylinders get ~3 pts at N=128; sensing sets the ceiling for ≤2 mm | `envs/win-p1` (CPU) | p1 |
| E02_mimicgen_audit | Does the Adapt3R/DP3 pipeline keep the critical geometry before sampling? | prelim | done | Threading needle/ring ≈ 0 pts after grid + hand crop; bottleneck is before sampling | `third_party/Adapt3R/.venv` (WSL) | p2 |
| E03_train_cost | What does a P4 policy-training run cost on this laptop? | prelim | done | ~8.7 h reduced P4; full ~67 GPU-h | `third_party/Adapt3R/.venv` (WSL) | p3 |
| E04_stereo_depth_probe | Can realistic stereo depth run locally; how much thin structure is lost? | prelim | done | SAPIEN 3 stereo runs on the 4060; survival is an S-curve in px width (≤4.5 px lost, ~6 px half); lost pixels get background depth | `envs/sapien` | depth_probe |
| E05_robo3r_thin | How well does Robo3R recover thin structures? | prelim | done | Test sets have almost no <2 mm structures (1.5 mm claim untestable); object error ~17 mm; no cliff but cm-level errors | `envs/robo3r` | r3 |
| E06_depth_restore | Can depth-restoration models recover thin cylinders? | prelim | done | No model rescues <6 px under active stereo; background-filling gets worse; only passive stereo + FoundationStereo works | `envs/r4_torch`, `envs/sapien` | r4 |
| E07_temporal_anchor | Does a temporal anchor (future EE k steps ahead, cached points from earlier frames) steer sampling onto critical geometry better than the current-EE anchor? | prelim | done | Future EE gives only ×1.05–1.6 on Threading and none on Square; the gripper stays ~13 cm from the needle tip/ring, so a goal/interaction-point anchor (cov 0.91–0.97) is what helps. Memory restores occlusion loss only with a per-part (held vs static) carry | `third_party/Adapt3R/.venv` (WSL) + `envs/win-p1` | – |
| E08_tool_tip_anchor | Does a tool-tip anchor (one grasp-time object pose carried with the EE) reach what E07's EE anchors miss; how sensitive is it to the estimate and to release? | prelim | done | Yes: Threading align/insert cov 0.92–0.94 (now 0.18–0.22), tip+goal best non-oracle in transport (0.98 vs now+goal 0.81); 20 mm/10° error costs ≤ 0.06 at 8 cm (matters only for ≤ 2–4 cm balls); breaks after Square's release (nut rim 0.43 vs 0.84) | `third_party/Adapt3R/.venv` (WSL) + `envs/win-p1` | – |
| E09_demo_audit | Are the MimicGen demos themselves aligned before contact (entry-plane metric)? | prelim | done | No: Threading worst-axis offset p50 12.2 mm at ε = 1 mm (3 mm clearance), 3.6 % inside 3 mm, demos land on the ring face and slide in; Square clearance is 6.75 mm, 6.6 % inside 3 mm. Needle slips p50 8.8 mm in the grasp after lift. Pre-contact endpoint needs ε ≤ 0 or precise demos | `third_party/Adapt3R/.venv` (WSL) | – |
| E10_baseline_survival | How much critical geometry survives DP3 / iDP3 default preprocessing, and which fixed-budget allocation recovers it (ideal + E04/E06 stereo degradation)? | prelim | done | DP3 default at 1024: coverage 0.17–0.21; iDP3 4096: 0.41–0.53; any mask-aware allocation 1.00 at 512; mask-free tool-tip+goal 0.92–0.98 after grasp; EE-centred / FlowRAM-like balls ≈ FPS; thin term adds nothing at equal sufficient quota; degradation mild (parts 12–15 px at D415 pitch) | `third_party/Adapt3R/.venv` (WSL) + `envs/win-p1` | – |
| E11_baseline_training | Do DP3 (+LayerNorm) and Adapt3R xyz-only train above the floor on Threading D1 (100 demos, N = 1024), and where do they fail? | prelim | done | Both at the floor: 1/100 and 0/100; 87 % fail before the grasp (close 30–190 mm from the needle centre vs 75–84 mm in demos); losses nearly identical. Found: Adapt3R feat-FPS collapses with do_image=false; repo evaluate.py never applies EMA weights. Likely a budget effect (100 demos) | `third_party/Adapt3R/.venv` (WSL) | – |

New experiment: copy `experiments/_template/`, take the next ID, add a row.

## Candidate experiments (not approved; anything over ~24 GPU-h or ~8 h on the laptop needs RW first)

From the 2026-10-19 reviews ([../idea_exploration/reviews/](../idea_exploration/reviews/README.md)) and the 2026-10-15 lit review. Each is a diagnostic, not a decision rule; how to read the results is in [GAPS §11](../idea_exploration/GAPS.md).

| Candidate | Question | Notes / cost |
|---|---|---|
| ~~E01 same-quota thin ablation~~ (done on MimicGen: E10 §5) | Does the thin term help beyond the mask, at the same mask and the same object quota? | Offline, existing E01 code, CPU minutes |
| P4 minimal (Threading + Square) (first pass: E11, at the floor) | Default vs hand crop off / full-res cloud; uniform N sweep | The P4 of [PRELIM_PLAN](PRELIM_PLAN.md); also the mid-term's required trained comparison. Cost must be re-estimated per config (E03's ~8.7 h covers three specific Threading runs only) |
| Image-channel ablation | How much task information reaches the policy through image features rather than geometry points? | Adapt3R `do_image` off, or mask the needle pixels before the backbone; rides on P4 |
| GT-state reference | Is there perception headroom? | Only informative if the GT-state policy itself trains well; not an automatic upper bound |
| Encoder factor | Do frequency scale / normalization change the point-count curve? | Default is already NeRF encoding in the hand frame; vary its scale, not its presence |
| P5 inference probe | Which inputs does a trained policy depend on? | Needs P4 models; meaningless in the default pipeline (critical points are already 0) |
| Depth degradation (sampling-level done: E10; policy loop open) | Does E04-style stereo loss matter in the policy loop? | Apply the E04 S-curve as a degradation model to MuJoCo depth, or port the task to ManiSkill3; SAPIEN stereo is not available inside MimicGen |
| Tolerance knob | How does success change with clearance? | Shrink the hole and filter replayed demos (plan in [lit/D](../lit/D_active_foveation_tokens.md)); changes the data distribution |
| Lit reproductions | RVT-2 checkpoint on insert peg; LFA ThreadNeedle with centre/random/oracle gaze; Ren category sampling | From [history/LIT_REVIEW §3](../idea_exploration/history/LIT_REVIEW.md); #3 and #4 there became E05 / E06 |

Added 2026-10-20 from the independent VLA literature search ([lit/E](../lit/E_vla_fine_geometry.md) §6). None needs policy training.

| Candidate | Question | Notes / cost |
|---|---|---|
| ~~Demo noise floor~~ (done: E09) | How accurate are the MimicGen demos themselves at the alignment point? | Read demo states from the hdf5 only: needle-tip offset from the ring axis (Threading) and nut-to-peg offset (Square) when crossing the entry plane. Also measure Square's real clearance from the robosuite model files. If demo error is close to the clearance, policy failures need not come from perception |
| ~~Entry-plane metric~~ (done: E09, `lodsampling.entry_plane`) | A continuous, contact-free precision metric for any later rollout | Plane at margin ε outside the ring/peg opening, normal to its axis; record radial offset and tilt at the first inward crossing, with a speed gate; report reach rate and the share inside 3 / 1 / 0.5 mm virtual rings. Validate first on demo trajectories; reuse for P4 rollouts |
| Relative-pose probe on frozen features | Does the needle-tip → ring offset survive in the features that reach the policy? | Adapt3R's CLIP backbone is frozen by default (`finetune: false`): train a light probe on CLIP layer1 features at the surviving points (after crop), with and without image features, to regress the local offset. Tests the image-feature channel without P4. Post-FPN probes need P4 models. No full-image depth probes |
| Visual-fineness scaling | Where does a thin structure stop surviving in the representation, at a fixed physical clearance? | Thin only the visual geoms of the ring rim / needle tip (MuJoCo renders visual geoms; collision geoms unchanged), e.g. 3 → 0.5 mm. Reuses the E02 audit to count surviving points/tokens; connects the E04/E06 mm-scale sensing results to the policy testbed |
