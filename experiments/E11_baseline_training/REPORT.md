# E11 · Baseline training: DP3 (+LN) and Adapt3R xyz-only, Threading D1, N = 1024

2026-10-21 · code `experiments/E11_baseline_training/` (`train.sh`, `eval.sh`, `eval_states.py`, `pipeline.sh`, `analyze.py`, `grasp_diag.py`, `r8_check.sh`) · tables [tables.md](tables.md) · figures `figs/loss.png`, `figs/entry_offsets.png` · checkpoints, logs and rollouts in `runs/E11_baseline_training/`

**Type: frozen.** Saved by the main session from the subagent's returned report text; success counts re-checked against `runs/E11_baseline_training/eval_*/summary.json` (100 rollouts each, 1 and 0 successes).

## 0. Verdict

**2026-11-02 补充说明（依据 E12 的后续复核）：** 本实验用 100 条示范训练机器人“抓起针，再穿过环”，然后测试 100 次。DP3 原先记录的 1/100（1%）使用模拟器自带的宽松判定：针的位置满足条件就可能被算作成功，并不保证针真正穿过环。后续按“针确实穿过环”的严格标准检查，这唯一一次也不合格，因此 **DP3 的严格穿孔成功率为 0/100（0%）**。下方原始表格保留当时的宽松判定统计；后续复核见 [E12 REPORT §0](../E12_gt_state_policy/REPORT.md)。两种策略约 87% 的测试没有完成抓取，因此这个实验尚不能证明“点云细节不足导致插入失败”：多数测试还没到插入阶段。

1. **Both baselines are at the floor at this budget** (100 demos, 101 epochs ≈ 35 k steps, 1 seed):

   | variant | success (original simulator criterion) | Wilson 95 % CI |
   |---|---|---|
   | DP3 + LayerNorm, 1024 | 1/100 | [0.002, 0.054] |
   | Adapt3R xyz-only, 1024 | 0/100 | [0.000, 0.037] |

   Both are under 5 %, so the planned comparison between them cannot be made here.
2. **They fail before the grasp, not at insertion.** No grasp in 87 % of rollouts for both; grasped but never reached the ring in 9 %; reached but not threaded in 3–4 %.
   - The gripper closes in 97–100 % of rollouts, but at the wrong place: closing-frame distance to the needle centre is p10/p50/p90 = 40/92/171 mm (DP3) and 30/96/193 mm (Adapt3R), against 75/81/84 mm in the demos (they close on the handle).
   - The policies also close earlier: frame 72 against 90 for the demos.
3. **The entry-plane and first-contact metrics are not informative here.** Only 1–2 rollouts per policy cross the plane, all 18–29 mm off axis. The 3–4 first contacts sit 14–117 mm laterally off, against demo p50 10.6 mm.
   - The demo baseline from E09 reproduces exactly: ε = 0 → 31 % inside the 3 mm box, ε = −2 mm → 73 %.
   - These metrics need a policy that gets past the grasp.
4. **The two encoders give almost the same training loss** (`figs/loss.png`: 0.520 → 0.0548 for DP3, 0.517 → 0.0545 for Adapt3R). This matches E03's remark that the point-cloud token barely affects the DP loss. Training loss does not tell the encoders apart.

## 1. Configurations (from the saved `config.yaml`)

Common to both runs:
- `task=mimicgen task.task_name=threading_d1 algo=diffusion_policy task.demos_per_env=100 task.data_subfolder=core_depth_n100`
- `training.n_epochs=100` (the loop is `range(0, n+1)`, so 101 epochs run; `scripts/train.py:133`), batch 64, 345 batches per epoch, seed 10000
- `rollout.enabled=false training.save_all_checkpoints=false logging.mode=disabled`, `hydra.run.dir` set inside `runs/`
- Launched through E03's `launch.py` (abstract AF_UNIX sockets)

**(a) `dp3_ln`:** `algo/encoder=dp3 algo.encoder.num_points=1024 algo.encoder.pointcloud_extractor_factory.use_layernorm=true`
- Repo default is `use_layernorm: false` (`config/algo/encoder/dp3.yaml:11`). The LayerNorms sit between the MaxExtractor MLP layers (`adapt3r/algos/utils/pointnet_extractor.py:83-94`). `final_norm` stays `"none"` (`dp3.yaml:12`); original DP3 also puts a LayerNorm on the final projection, not changed here.
- Inputs: xyz only (`do_rgb: false`, `dp3.yaml:22`; `dp3.py:22`), all pixels of both 128×128 cameras (`dp3.py:45-47`); world-box crop applied as `pcd * mask` (`dp3.py:50-53`), MimicGen box `((-1,-1,0),(1,1,2))` (`point_cloud_base.py:51-53`); xyz FPS (`downsample_mode` defaults to `"pos"`, `point_cloud_base.py:23,87-90`); world frame, no hand crop (`dp3.yaml:23`).
- 50.4 M parameters, all trainable.

**(b) `adapt3r_xyz`:** `algo/encoder=adapt3r algo.encoder.num_points=1024 algo.encoder.do_image=false algo.encoder.do_hand_crop=false algo.encoder.downsample_mode=pos`
- With `do_image=false` the CLIP backbone is skipped and the image features are a constant zero tensor `torch.zeros((B*n_cam, 60, 32, 32))` (`adapt3r/algos/encoders/adapt3r.py:170, 192-193`).
- Depth is nearest-interpolated onto that 32×32 grid (`adapt3r.py:197-199`): 2 cameras × 1024 = 2048 candidates before cropping; N = 1024 keeps half.
- Per-point input (`adapt3r.py:225-239`): NeRF sinusoidal embedding of xyz in the hand frame, 60-d (`hand_frame: true`, `adapt3r.py:220-221`), plus a 60-d language embedding identical for every point (single task). `pc_in = 120` (`adapt3r.py:90-94`). In effect xyz only. CLIP is still built and frozen (`adapt3r.py:75, 119-122`).
- Crop: world box only (`do_hand_crop=false` turns off `point_cloud_base.py:158-169`).
- **Default `downsample_mode=feat` collapses with `do_image=false`:** FPS on `rgb_features[..., :30]` (`point_cloud_base.py:92-97`), all zero here; dgl FPS returns index 0 every time (checked on GPU: 1 unique index of 1024). Hence `downsample_mode=pos`.
- 89.1 M parameters, 50.8 M trainable. AttentionExtractor keeps `use_layernorm: false`.

## 2. Evaluation

- `eval_states.py` uses the same model/env construction and deterministic init states as `scripts/evaluate.py` and `MimicGenRunner` (`adapt3r/envs/mimicgen/runner.py:60-74`; `threading_d1.init` has 300 states, rollouts i = 0–99). Horizon 300, stop at first `info['success']`, seed `10000+i`.
- Logged per step: `threading_state` (`src/lodsampling/entry_plane.py`), grip-site pose, finger opening, needle–ring contact (E09 definition), needle-vs-other contact, robosuite `_check_grasp(gripper, needle)`, `sim.get_state().flatten()`, actions → `runs/E11_baseline_training/eval_<variant>/rollout_XXX.npz`, `summary.json`.
- **EMA fix.** `scripts/evaluate.py:59-62` calls `model.eval()` before `model.load_state_dict()`. `DiffusionPolicy.train(False)` (`adapt3r/algos/diffusion_policy.py:55-69`) copies the EMA weights into the network only on the train→eval switch, so in the repo's order the trained EMA is never used. This script loads first, then calls eval() (log: `using EMA weights: True`). E03's 5-rollout eval ran raw weights; no raw-vs-EMA comparison was run.
- Analysis (`analyze.py`): no_grasp = needle never rises ≥ 2 cm while `_check_grasp` holds; grasped_not_reached = lifted but no needle–ring contact and no entry crossing at ε = +1 mm (30 mm window); reached_not_threaded = the rest of the failures. Entry plane with E09 settings at ε = 0 and −2 mm; first contact = tip offset in the ring frame at the first needle–ring contact. Same code on `runs/E09_demo_audit/raw/threading_*.npz` (all 1000 demos and demos 0–99 = the training set).

## 3. Results

### Training

| variant | epochs | loss ep0 → ep100 | min/epoch | train wall time |
|---|---|---|---|---|
| dp3_ln | 101 | 0.520 → 0.0548 | 1.05 | 7148 s (1.99 h) |
| adapt3r_xyz | 101 | 0.517 → 0.0545 | 1.45* | 9883 s (2.75 h) |

\*Slowed by the concurrent DP3 eval (llvmpipe rendering on the CPU); alone ≈ 1.07 min/epoch. Peak GPU memory ≈ 5.9 GB including the desktop's 2.1 GB and the concurrent process.

### Success

| variant | rollouts | successes (original simulator criterion) | rate | Wilson 95 % CI |
|---|---|---|---|---|
| dp3_ln | 100 | 1 | 0.010 | [0.002, 0.054] |
| adapt3r_xyz | 100 | 0 | 0.000 | [0.000, 0.037] |

DP3's one success (rollout 49, step 279) is suspect: the tip never came within 24.9 mm of the ring centre and never crossed the entry plane. MimicGen's check is needle **centre** within `ring_size[1]` = 12 mm of the ring centre (`mimicgen/envs/robosuite/threading.py:456-474`; `ring_tripod.py:75-83`), larger than the 8 mm hole half-width, so it may be a needle lying across the ring. Not checked visually; state in `rollout_049.npz`.

### Failure stages (n = 100 each)

| variant | success | no_grasp | grasped, not reached | reached, not threaded | pads touched needle at any time |
|---|---|---|---|---|---|
| dp3_ln | 1 | 87 | 9 | 3 | 15 |
| adapt3r_xyz | 0 | 87 | 9 | 4 | 16 |

Grasp diagnostics (`grasp_diag.py`):

| source | gripper closes | grip→needle-centre at closing, mm p10/p50/p90 | first close frame p50 | needle moved > 1 cm | needle lifted > 2 cm |
|---|---|---|---|---|---|
| demos 0–99 | 0.91 | 74.7 / 80.6 / 83.8 | 90 | 1.00 | 1.00 |
| dp3_ln | 0.97 | 40.1 / 92.4 / 170.9 | 72 | 0.27 | 0.13 |
| adapt3r_xyz | 1.00 | 30.1 / 95.5 / 193.3 | 72 | 0.33 | 0.15 |

### Entry plane at the first inward crossing (all episodes in the denominator)

| source | plane | reach | inside 3 / 1 mm box | worst-axis offset, mm p10/p50/p90 | tilt p50 |
|---|---|---|---|---|---|
| demos, 1000 | ε = 0 | 1.00 | 0.31 / 0.01 | 2.3 / 3.8 / 20.9 | 6.1° |
| demos, 1000 | ε = −2 mm | 1.00 | 0.73 / 0.02 | 1.5 / 2.4 / 19.5 | 5.6° |
| demos 0–99 | ε = 0 / −2 mm | 1.00 / 1.00 | 0.31 / 0.79 (3 mm box) | p50 4.2 / 2.4 | 6.1° / 5.7° |
| dp3_ln | ε = 0 / −2 mm | 0.01 / 0.01 | 0 / 0 | 27.7 (n = 1) | 40° / 37° |
| adapt3r_xyz | ε = 0 / −2 mm | 0.01 / 0.02 | 0 / 0 | 29.0 (n = 1) / 18–29 (n = 2) | 4.5° / 9–39° |

### Needle tip at first needle–ring contact

| source | with contact | worst-axis lateral, mm p10/p50/p90 | share ≤ 8 mm |
|---|---|---|---|
| demos, 1000 | 1000 | 4.4 / 10.6 / 17.5 | 0.33 |
| demos 0–99 | 100 | 3.8 / 10.1 / 17.0 | 0.36 |
| dp3_ln | 3 | 22.8 / 46.7 / 108.5 | 0.00 |
| adapt3r_xyz | 4 | 13.7 / 15.8 / 76.7 | 0.00 |

Closest tip approach to the ring centre, p50: demos 2.5 mm, DP3 421 mm, Adapt3R 413 mm — in most rollouts the needle never leaves the table. Scatter vs demos: `figs/entry_offsets.png`.

## 4. Cost, disk, R8

- Process time: training 1.99 + 2.75 h; evaluation 2.89 h (DP3, ~104 s/rollout with concurrent training) + 1.97 h (Adapt3R, ~70 s/rollout); smoke tests ~0.35 h; **total ≈ 9.9 GPU-h**, no single run over 3 h. Wall 09:02 → 16:12 (≈ 7.2 h).
- Disk: `runs/E11_baseline_training/` = 3.7 GB. `multitask_model.pth` and `_latest.pth` are byte-identical duplicates (2 × 0.81 GB DP3, 2 × 1.12 GB Adapt3R); one of each pair could be deleted (not done). Rollouts 11 MB per variant. Smoke outputs and a stray `third_party/Adapt3R/outputs/2026-10-21` Hydra directory were deleted.
- R8 (`r8_baseline.txt` 09:02 → `r8_after.txt` 16:11): WSL `.cache` 1,735,761,387, `.local` 762,689,332, `%LOCALAPPDATA%\pip` 8,738,765, `%USERPROFILE%\.cache` 2,315,707,338 bytes — unchanged; no new files; no installs or config changes.

## 5. Problems and caveats

1. Adapt3R feature-FPS collapse with `do_image=false` (§1b): any xyz-only ablation must set `downsample_mode=pos`.
2. The repo's `evaluate.py` never uses the trained EMA weights (§2); earlier E03 eval numbers used raw weights.
3. Git Bash path mangling: `wsl.exe -e bash /mnt/...` needs `MSYS_NO_PATHCONV=1`.
4. **The floor is probably a budget effect, not an encoder property.** 100 demos and ~35 k steps vs the reference 1000 demos. Next: 1000 demos (34 GB processing, E03 §4 I/O risk) or a longer schedule, preferably on CHTC.
5. DP3 differs from the paper: no final LayerNorm, out-of-box points kept at the origin (`dp3.py:53`), loose MimicGen box.
6. Failure stages use a heuristic grasp test (pad contact + 2 cm lift); grasp location inferred from grip-site → needle-centre distance. Full sim states are saved for offline refinement.
7. One seed: CIs cover rollout noise only.
