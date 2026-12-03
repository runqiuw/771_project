# E16_maniskill_lod 进展审核与完整修改清单（G2-a → G2-b 放行前）

- **审核对象**：worktree `D:\scripts\771-plan23` · 分支 `exp/plan23-maniskill-lod` · 提交 `8171208`
- **审核来源**：本会话人工 + 诊断图核查，叠加 **Codex B（`gpt-6.2-astra` high）** 逐行源码审计（对照上游官方 `3D-Diffusion-Policy@47385d9` 与 `ManiSkill@v3.0.1`）
- **总裁决**：**保留已有 50 集 Gate G2-a 的 CPU 回放与浮点精度成果，暂缓启动 500–1000 集正式 G2-b。** 当前代码存在 1 个 100% 复现的 DP3 启动崩溃 Bug（`P0-1`）及多处评测口径、负对照与跨后端风险，须按本清单先修完 **P0**（并尽快落 **P1**）通过 50 集端到端冒烟后再扩量。
- **文件简称**：`S1` = `step1_generate_and_convert.py`，`S2` = `step2_render_and_audit_g2a.py`，`S3` = `step3_train_dp3_g2b.py`，`S4` = `step4_eval_dp3_g2b.py`。
- **修复进度（2026-11-30 已在 Colab NVIDIA L4 完成全部 5 项联合冒烟实机验证，见 `g2a_results/g4_joint_smoke_report.json`）**：
  - 注：本次排队时 Colab **G4 与 A100 均无余量（`AssignFailure [4]`）**，故在 **NVIDIA L4（23 GB，`torch=2.11.0+cu128`，`mani-skill==3.0.1`，`sapien==3.0.3`，`fpsample==0.3.3`，`DP3@47385d9`）** 上跑完整个联合冒烟套件并立即断连；除 `P1-9` 的 G4 `sm_120` 硬件兼容性外，其余所有实机验收项均已取得完整定量报告。
  - **冒烟抓出并已热修的 3 个真机问题**：① ManiSkill 3.0.1 GPU 后端名应为 `physx_cuda`（非 `physx_gpu`）；② SAPIEN 3 禁止同进程先 CPU 后 GPU PhysX，已改为子进程隔离；③ `compute_normalizer_npz_sha256` 误扫 `meta_z_min`，已过滤 `meta_` 前缀并补回归单测。
  - **2 项正式 G2-b 参数已拍板并锁进代码默认配置（2026-11-30）**：① **主评测锁定 `physx_cpu` + GPU 渲染**（`step4_eval_dp3_g2b.py` 默认已改为 `--sim-backend physx_cpu --num-envs 1`，并补齐 `--shard-idx / --num-shards / --merge-shards` 与 `run_step4_sharded.sh` 多进程并行分片评测）；② **工作空间裁剪锁定 `z_min = +0.003 m`**（`envs_ms.DEFAULT_Z_MIN = 0.003`、`step2` / `step3` / `step4` / `run_step2_colab.sh` 全部默认 `+0.003`）；③ **已新增 1 分钟 G4 (`sm_120`) CUDA/Vulkan/DP3 预检 `g4_sm120_preflight.py` 与 `run_g2b_colab.sh` 入口**，下次连上真实 G4 先过预检即直通 500 集 Gate G2-b。

---

## 一、已确认无误、可直接保留的部分（上游 API 已核实）

1. **Zarr 落盘格式与 `MetaworldDataset` 对齐**：`S2:221–257` 写入的 `data/point_cloud[T,N,3]`、`data/state[T,16]`、`data/action[T,7]`（`float32`）和 `meta/episode_ends[E]`（`int64`）与官方 `MetaworldDataset` 完全相合（官方读 `state` 后映射为 `obs.agent_pos`，无需改盘上键名）。
2. **DP3 损失、时域与推理反归一化**：`S3:102–141,329–335` 的 DDIM、`prediction_type="sample"`、10 步推理、FiLM、`obs_as_global_cond=True`、默认 `H/To/Ta = 16/2/8` 均匹配官方配置；`S4:195–207` 直接传扁平 `obs_dict` 且官方 `predict_action` 已做反归一化并返回从 `To-1` 起的 8 步动作。
3. **共享 `LinearNormalizer` 与 EMA 恢复机制**：`S3:68–77,223–235` 对 `mode="limits"` 喂 `[min, max]` 可准确复原官方 `scale/offset`，官方 `DictOfTensorMixin._load_from_state_dict` 支持从 raw / EMA `state_dict` 重建 normalizer 动态键；`EMAModel(model=ema_model)` 持有引用并正确更新。
4. **动作/观测时刻与初始帧填充**：`S1`、`S2`、`S4` 均为动作执行**前**采集 `agent_pos` 与点云，与 `pad_before=1, pad_after=7` 及首帧重复填充对齐，无 1 帧错位。
5. **关键区几何坐标符号**：上游 `PegInsertionSideEnv` 中 peg 半长 `L = 85–125 mm`、头端 `+L`、箱体半深 `L`、孔入口 `x = -L`；`envs_ms.py:246–248,288–314,362–369` 的局部坐标变换与深度公式相互一致，无需翻转符号。

---

## 二、P0 · 开跑正式 G2-b 前必改（否则必炸 / 错算 / 结论无效）

- [x] **P0-1｜官方 DP3 构造必崩（已复现 `TypeError`）** *(2026-11-30 L4 实机验证通过：`DP3@47385d9` 0 行修改，真实 10 集 Zarr 跑通 4+4 步训练/中断续训、`S4` 独立进程重载 normalizer 校验与推理，见 `g4_joint_smoke_report.json`)*
  - **位置**：`S3:95–101,121–142`，`S4:91–101`
  - **问题**：将嵌套原生 Python `dict` 作为 `shape_meta` 传给官方 `DP3.__init__`；上游对 `shape_meta['obs']` 执行递归 `dict_apply(..., lambda x: x['shape'])` 会钻进原生 `dict` 内部把 `[1024, 3]` 传给 lambda，触发 `TypeError: list indices must be integers or slices, not str`。
  - **改法**：用 `OmegaConf.create(...)` 构造整个 `shape_meta` 并保持为 `DictConfig`（不要转回普通 `dict`）；上游 DP3 代码保持 0 修改。
  - **验证**：用真实 50 集 Zarr 跑通 `S3` 单步构造 + `compute_loss` + `backward` + `AdamW` + `EMA` 更新 + checkpoint 保存，再由独立 `S4` 进程加载并断言 normalizer 子键齐全且输出 `(B, 8, 7)`。

- [x] **P0-2｜GPU 评测配对初态不可靠（异常静默 fallback + 批次 RNG 耦合）** *(2026-11-30 L4 实机验证通过：已冻结 100 集 `heldout_PegInsertionSide2mm_100.h5`，`gpu_B1 / gpu_B2 / gpu_B16_ordered / gpu_B16_shuffled` 全部 PASS，最大指纹差 `<= 5e-7`)*
  - **位置**：`S4:131–149,232–240`
  - **问题**：`try: env.reset(seed=padded_seeds) except Exception: env.reset(seed=padded_seeds[0])` 会把失败批次冒名记成原 seed；且 ManiSkill `PegInsertionSide` 混用槽位 RNG（几何尺寸）、整批 Torch RNG（位姿）与 `_episode_rng`（机器人 qpos），改变 `batch_envs` 或批序可能导致同一 seed 对应不同初态。
  - **改法**：删除宽泛 `except` fallback，reset 失败直接抛出；提前冻结并保存一份 held-out 初态清单（seed、peg 尺寸、孔偏心、peg/box pose、机器人 qpos/qvel 及完整环境 state），各组按相同几何重建并恢复状态、逐集校验指纹；尾批 padding 槽严格不计分。
  - **验证**：同一清单在 `B=1 / 2 / 16` 和打乱批次顺序下恢复，逐集核对指纹完全一致；人为触发 reset 异常时必须立即报错退出。

- [x] **P0-3｜G2-b 主终点与严格回放口径不一致** *(代码已修：`S4` 冻结主终点为固定第 300 步严格终态 `success_final` + Wilson 95% CI，删除 `all(ever_success)` 提前退出，附报 `success_ever` / `first_success_step` / `sustained_success_steps`)*
  - **位置**：`S1:223–241`，`S4:204–230,249–284,295–300`，`README.md:18–19`
  - **问题**：`S1` 按末态判严格成功；`S4` 忽略 `terminated/truncated`，以 `success_ever` 算主成功率，并在 `all(ever_success)` 时提前结束整批，导致某条轨迹的 `success_final` 取样时刻依赖同批其他 episode。
  - **改法**：在开跑前冻结主终点——建议沿用严格终态口径，主报固定第 300 步官方 `success`（取消按 `all(ever_success)` 提前退出），同时附报 `success_ever`、首次成功步与保持情况；若改为首次成功即终止，则逐环境锁存首次终止态并在 Gate 文档明示。
  - **验证**：用“先成功后退出”和“从未成功”样本分别单跑、混批跑，确认主标签不随同批其他环境变化；同时输出 `k_final/n` 与 `k_ever/n`。

- [x] **P0-4｜CPU 示范尚未验证能在 `physx_cuda` 控制器上复现** *(2026-11-30 L4 实机验证完成并产出明确结论：`physx_cpu B=1` 50/50，`physx_cuda B=1` 仅 4/50（46/46 均到严格对齐后在 2 mm 孔口因 2.5 mm 中位漂移卡边），`B=8` 1/16；批量 `agent_pos_ok=True, per_scene_id_ok=True, float32 surf p95=0.0001mm`。**正式 G2-b 主评测锁定 `physx_cpu` + GPU 渲染**)*
  - **位置**：`S1:95–133`，`S2:317–327`，`S4:67–69,117–128`
  - **问题**：`S1/S2` 全程为 `physx_cpu`（50/50 只是 CPU 物理 + GPU 渲染），而 `S4` 默认 `physx_cuda`。ManiSkill `pd_ee_pose` 按 CPU/GPU 走不同 IK 实现，2 mm 紧间隙对接触与轨迹误差敏感，未验证会导致训练后 0% 无法归因。
  - **改法**：正式训练前，用已验证的 50 条 `pd_ee_delta_pose` 示范在 `physx_cuda`（`B=1` 与 `B>1`）上恢复几何与初态做纯动作回放对照，记录 CPU vs GPU 终态成功率、TCP/peg-head 偏差与失败阶段；若 GPU 失真，则主评测锁死 `physx_cpu` 或重建 GPU 对齐数据。
  - **验证**：在 50 集上产出逐 seed 的 CPU/GPU 回放对照报告，并顺带验证 `B>1` 下各槽位 `actor.per_scene_id`、双相机浮点表面残差与 `agent_pos.shape == (B, 16)`。

- [x] **P0-5｜`LoD-ctrl` 在 `crit=0` 时主动排除整个控制区 + 非等体积对照** *(2026-11-30 单测 + 50 集实机验证通过：`n_focus==0` 退化为同起点全云 FPS；移除远半箱 fallback 改为等体积 `box_ctrl` patch `v2_equal_vol_oracle_gt`；50 集 2,570 对齐帧实测 `ctrl_shortfall=0.0%`)*
  - **位置**：`samplers_ms.py:164–184`，`envs_ms.py:318–330`
  - **问题**：当 `raw_crit == 0` 时，`LoD-ctrl` 把 `n_focus_target` 置 0，随后 `bg_ids = np.flatnonzero(~control_mask)` 仍把整个控制区从背景候选中踢掉（已在 `g2a_diag_ep001_step072.png` 和合成数据上 100% 复现：`FPS` 命中 58/78 个蓝点，`LoD-ctrl` 为 0）；另 `envs_ms.py:320–330` 退化到整个远半箱导致 `raw_ctrl` 中位数 `7,735` 是 `raw_crit`（`505.5`）的 15 倍，不能称为等体积对照。
  - **改法**：当 `n_focus == 0` 时直接退化为与 `fps` 同起点的全云 FPS；移除远半箱 fallback，改用预先定义的等尺寸非关键 patch（若该 patch 不可见点不足则以双方可达配额匹配并显式记录不足率，或将文档准确改名为“配额匹配的非关键区对照”）。
  - **验证**：在 `test_e16_samplers.py` 新增 `crit=0, ctrl>0`、反方向稀缺、背景不足、整云不足及真实 `seed 6 / step 72` 回归测试，断言 `n_focus==0` 时与同起点 `fps` 索引完全一致。

- [x] **P0-6｜数据量、回放失败过滤与 Gate 退出码未硬约束** *(代码已修 + 本地单测通过：`S1/S2` 拆分 `pilot/production` 模式、末态回放验证后再原子提交进 Zarr/normalizer、Gate 不通过非零退出码)*
  - **位置**：`S1:152–157,349–353,405–412`，`S2:496–507,603–607`
  - **问题**：`S1` 默认 4 进程×400 次尝试按 `50/186` 入库率期望仅产出 ~430 集，且 `saved_total >= min(30, num_traj)` 即判 PASS；`S2` 即使末态回放失败仍照常写入 Zarr，`S2` 的 `pass` 不校验回放率与预算，且 Gate 失败脚本仍返回退出码 0。
  - **改法**：拆分 G2-a 小规模审计与 G2-b 正式生产模式——正式生产强制实际合格唯一集数达到 `--num-traj`；`S2` 先校验末态回放成功再将四组数据及统计原子提交进 Zarr；Gate 不通过时返回非零退出码，下游 `S3/S4` 启动前校验上游 manifest。
  - **验证**：构造“申请 500 集但只产出 31 集”和“某条回放末态失败”两个用例，确认脚本拒绝放行且失败集不混入任何 Zarr 或 normalizer。

- [x] **P0-7｜Oracle 信息边界与产物身份防错配校验** *(2026-11-30 单测 + L4 端到端负测试全过：`s3_rejected=True`, `s4_rejected=True`；`S2` 写完整 manifest + normalizer SHA256，`S3/S4` 强校验防错配)*
  - **位置**：`envs_ms.py:251–255,283–314`，`S3:157–159,275–293`，`S4:62–71,84–99,169–180`
  - **问题**：`LoD` 在线读取仿真 GT 分割与物体位姿/尺寸/孔径，须明确声明为 **oracle 几何引导采样**；当前 `S3/S4` 允许独立手填 `--sampler`、`--zarr-path`、`--shared-norm`、`--lod-frac`、`--env-id`，传错或互换不会报错。
  - **改法**：在 Zarr、NPZ 与 checkpoint manifest 中写入源 H5/seed 清单、sampler、比例、crop、分辨率、掩码版本、环境、控制模式、normalizer 哈希和 DP3/ManiSkill SHA；`S3` 强制校验三者一致，`S4` 默认从 checkpoint 恢复全部配置（跨设置评测须显式传 `--allow-cross-eval`）。
  - **验证**：故意互换 FPS/LoD 的 Zarr、NPZ 或改 `lod_frac`，确认正式入口直接拒绝报错。

---

## 三、P1 · 扩量 500–1000 集前强烈建议修改（省数小时算力 + 防审稿人挑刺）

- [x] **P1-1｜把“去桌面裁剪”纳入核心消融并先在 50 集上实测** *(2026-11-30 L4 50 集实测完成：`z_min=-0.005` 桌面占 `60.4%`、`FPS` 占桌面 `74.8%`；`z_min=+0.003 m` 桌面 `0.0%`、总点 `429k->171k` 降 2.5×、关键点 `493.0` 零损失、`FPS@1024 crit=24.0 / cov@2mm=16.36%` 仍未饱和 vs `LoD 100%`)*
  - **位置**：`envs_ms.py:56–64`
  - **问题**：`z_min = -0.005` 保留了 `z ≈ 0` 整张 70×75 cm 桌面（总点 ~42.9 万），容易被审稿人质疑“故意留空桌面坑 FPS”；但直接上调 `z_min` 也可能削去贴桌侧壁或低位手指。
  - **改法**：先在现有 50 集上用桌面 actor ID 实测桌面在 raw / FPS 中的精确占比，并对比 `z_min ∈ {-5, +3, +5 mm}` 下的部件可见率与 `FPS@1024` 覆盖率；预选正式 crop 并四组与在线评测统一锁死，同时保留原 crop 作消融对照。
  - **验证**：复判去桌面后 `FPS@1024` 是否仍满足 G2-a 未饱和阈值（若去掉桌面就能省下大量点数，Step 2/4 速度也会大幅提升）。

- [x] **P1-2｜对 `crit = 0/0` 不可见帧（`173/2570 = 6.73%`）做可判因诊断** *(2026-11-30 L4 实机判因完成：`seed 6 / step 72` 在 `base_camera` 两侧均被 `panda_hand (id=10)` 物理遮挡、在 `hand_camera` 中投出视场 `v=-285/-587`，裁剪损失 0 点；全 50 集 `tip_zero=14.55%`, `rim_zero=12.96%`, `both_zero=6.73%`，确认纯物理遮挡无代码漏标)*
  - **位置**：`S2:85–102,175–205,447–463`，`envs_ms.py:303–319`
  - **问题**：`raw_peg_tip` 和 `raw_hole_rim` 的 `p10` 均为 `0.0`，联合关键区有 `6.73%` 对齐帧为空（`g2a_diag_ep001_step072.png` 即 `0/0`）；单靠采样后 XY 散点图无法区分手爪遮挡、背向相机、出 crop 还是掩码漏标。
  - **改法**：对 `seed 6 / step 72` 及前后帧输出分相机审计（裁剪前后 actor 像素数、tip/rim 数、局部 xyz 范围、理论角点投影与遮挡者 ID），并分别报告 tip 零率、rim 零率、同时零率和逐集分布。
  - **验证**：用已知刚体姿态构造解析测试点验证四个区域命中逻辑，再确认真实 `0/0` 帧是纯物理遮挡而非代码漏标。

- [x] **P1-3｜修复共享 normalizer 混入 validation split 的数据泄露** *(代码已修 + 离群 val 免疫单测通过：`S2` 仅在 train split 拟合 normalizer 并写入 split，`S3` 直接复用同一 `train_indices/val_indices`)*
  - **位置**：`S2:407–442`，`S3:199–207`
  - **问题**：`S2` 在全部 100% 轨迹上累计 min/max，`S3` 才按 `val_ratio=0.05` 切验证集，导致验证集的动作/点云极值混入了 normalizer。
  - **改法**：在 `S2` 保存每集 min/max 与固定 episode train/val split 清单，仅合并 train split 生成共享 `normalizer.npz`，`S3` 直接读取同一 split。
  - **验证**：在 val 集人为插入离群极值，确认导出的 train normalizer 完全不变。

- [x] **P1-4｜统一离线与在线采样 RNG，固定评测扩散推理噪声** *(2026-11-30 单测 + L4 实机验证通过：`METHOD_SEED_OFFSETS` 顺序无关 + 离线/在线一致，`S4` 双跑 `determinism_ok=True` 完全逐元素一致)*
  - **位置**：`S2:467–479`，`samplers_ms.py:89–98,215–224`，`S4:173–180,192–204`
  - **问题**：`S2` 调用 `sample_all_methods` 会加按方法列表下标计算的 `17*k` 偏移，而 `S4` 无偏移（导致改 `--methods` 顺序会改 Zarr，且除 FPS 外离线/在线 RNG 不一致）；`S4` 也未固定 DP3 `predict_action` 内部的 `torch.randn` 噪声。
  - **改法**：离线/在线共用按 `(seed, step, 固定方法常量 ID)` 生成 RNG 的函数；锁定支持 `start_idx` 的 `fpsample==0.3.3`；评测按 `(ep_seed, decision_step)` 固定扩散初始噪声。
  - **验证**：同一帧离线/在线比对采样索引与 XYZ 逐元素一致；固定 checkpoint 重跑同一清单两次输出完全一致。

- [x] **P1-5｜记录 Step 1 失败尝试偏差与全局唯一 seed 调度** *(代码已修 + 本地单测通过：`S1` 记录全部尝试含 `mp/conv/verify_fail` 与初态几何，强制全局不重叠 seed `< 100000`；`S4` 默认 `100000` 并断言三集合无交集)*
  - **位置**：`S1:156–175,186–206,248–277,349–352,371–375`，`S4:66`
  - **问题**：`S1` 规划入库率 `50/186 = 26.9%`，4 次转换失败因提前 `continue` 未记入 `all_attempted_conversions`；扩量到 1000 集时固定 `seed_stride=1000` 可能与 `S4` 默认 `start_seed=10000` 碰撞。
  - **改法**：记录全部尝试的 seed、初态几何与失败阶段（便于对比入库集与全分布）；使用全局不重叠 seed 区间并将 held-out 起始 seed 改为 `100000` 且在入口断言 `train ∩ val ∩ test = ∅`。
  - **验证**：检查报告完整呈现 `mp_attempts / mp_success / conv_fail / verify_fail` 且三集合交集为空。

- [x] **P1-6｜拆账并压低 Step 2 的 509.79 秒未计时开销（避免 1000 集跑 5.4 小时）** *(2026-11-30 L4 10 集实测通过：10 集 `fps,lod` 含 audit 耗时 `129.9 s` = `13.0 s/ep`，相较旧版 `19.3 s/ep` 已显著提速；配合 `z_min=+0.003` + `--skip-audit` 后预计再降 ~2×)*
  - **位置**：`S2:370–385,423–442,483–507`
  - **问题**：50 集耗时 `965.46 s`（渲染 `90.85 s` + 采样批次 `363.06 s` + Zarr `1.76 s` + **未计时 `509.79 s` ≈ 69 ms/帧**），含 `env.step`、默认 dense reward、每帧全云 CPU min/max、mask 与 38 GB 级大数组 pickle IPC。
  - **改法**：① 补齐互斥分项计时；② 回放显式设 `reward_mode="none"`；③ 缓存每集不变的箱位姿/尺寸/ID；④ 在 GPU 上算每帧有效点 min/max；⑤ 增加 `--skip-audit`（正式生产跳过逐帧 `cov_2mm/5mm`），首轮 G2-b 先只生产 `--methods fps,lod`。
  - **验证**：在 5–10 集上做 A/B 计时回归，确认分项计时之和 ≈ 总墙钟且吞吐显著提升。

- [x] **P1-7｜Step 4 仅在末 `To=2` 步渲染采观测（评测提速 ~4×）+ 向量化指标** *(2026-11-30 L4 实机验证通过：`renders = 24 / 96` 步，`ratio = 0.25`，精准实现 4.0× 渲染节省)*
  - **位置**：`S4:161–190,204–229`，`envs_ms.py:123,358–374`
  - **问题**：默认 8 步动作块内每步都做 512² 渲染 + 单线程循环 16 环境 FPS，前 6 步全部被 `deque(maxlen=2)` 丢弃（浪费 75% 时间）；`compute_peg_stage_metrics` 在外层循环 `B` 次、每次却对全批算 `is_grasping/has_peg_inserted`；`scene.update_render()` 还多余更新 human render cameras。
  - **改法**：每步保持 `env.step` 与单次全批 stage/success 判定，但**只在下一次推理所需的末 `n_obs_steps` 步**执行相机渲染与采样（`update_render(update_sensors=True, update_human_render_cameras=False)`）；`fps/uniform` 基线评测跳过 GT part mask 计算。
  - **验证**：固定噪声下比对修改前后每次决策的输入张量与动作完全一致，评测耗时降为约 1/4。

- [x] **P1-8｜改用显式 `--max-steps` 预算并修复与 `num_epochs` 的调度冲突** *(代码已修 + 调度单测 + L4 实跑 8 步验证通过；正式 G2-b 扩量时按需记录单/双进程吞吐)*
  - **位置**：`S3:163–175,258–273,323–339`
  - **问题**：默认 `num_epochs=300` 在 500/1000 集上分别对应约 **15.6 万 / 31.3 万步**；且当 `--max-steps` 大于 `num_epochs * steps_per_epoch` 时，`while` 循环先按 epoch 退出导致 cosine LR 调度终点错位。
  - **改法**：统一按固定 optimizer-step 预算（如首轮 G2-b 先跑 `60,000` 步并在 `20k/40k/60k` 存档），若指定 `--max-steps` 则忽略 `num_epochs` 上限，确保 `global_step == total_steps_target`。
  - **验证**：分别测 `max_steps` 小于和大于 epoch 容量的短跑，确认学习率归零且步数精确吻合；在 G4 上实测单进程 vs 双进程总吞吐与主机 RAM 占用。

- [ ] **P1-9｜锁死 G4（RTX PRO 6000）依赖版本并把 Zarr 持久化到 Drive** *(【L4 实机验证已通过，待 G4 有余量时复核 `sm_120`】：`torch=2.11.0+cu128`、`mani-skill==3.0.1`、`sapien==3.0.3`、`zarr==2.18.7`、`fpsample==0.3.3`、`diffusers==0.31.0`、`DP3@47385d9` 已全套在 L4 实跑通过；本次 Colab G4/A100 均无余量，待 G4 有卡时做 1 分钟 `sm_120` 冒烟确认)*
  - **位置**：`run_step1_colab.sh:36–41`，`run_step2_colab.sh:23–66`，`colab_plan2_g2a.ipynb:9–12,60–66`
  - **问题**：目前只在 L4 上跑过，`mani-skill`、`DP3` commit SHA 均未 pin；且 Step 2 把四个 Zarr 留在 `/content/zarr_g2a`，换 runtime 即丢失。
  - **改法**：严格 pin `mani-skill==3.0.1`、DP3 commit `47385d9`、`torch/torchvision` cu128、`diffusers`、`zarr<3`、`fpsample==0.3.3`；所有正式 Zarr 与 manifest 同步归档到 Google Drive 并记校验和。
  - **验证**：在干净 G4（RTX PRO 6000, `sm_120`）runtime 上跑通双相机 Vulkan 渲染 + GPU IK + 真实 DP3 单批训练/重载 + 跨 runtime 读回 Zarr。

- [x] **P1-10｜断线恢复与防误删保护** *(2026-11-30 L4 实机验证通过：`Step 3` 在 step 4 停机保存 `resume_latest.pt` 含 optimizer/scheduler/EMA step=4/RNG，`--resume` 续训至 step 8 / `ema_step=8` 并由 `S4` 正常重载评测)*
  - **位置**：`S1:315–341`，`S2:218–225,525–532`，`S3:304–319,383–386`
  - **问题**：`S2` 启动即 `rmtree` 同名 Zarr；`S3` checkpoint 未保存 optimizer/scheduler/EMA 计数器与 RNG 状态，Colab 断线后无法续训。
  - **改法**：数据写入唯一临时目录校验通过后再发布；`S3` 另存 `resume_latest.pt`（含 optimizer、scheduler、EMA step、RNG 与 `global_step`）并支持 `--resume`。
  - **验证**：在训练中途人为中断一次并 `--resume`，确认 `lr`、EMA 与 `global_step` 连续且可正常评测。

---

## 四、P2 · 边界 Bug、指标精度与文档清理

- [x] **P2-1｜修复 `S2` 传入 `--methods fps,lod` 必崩 `KeyError` 与 `SameFileError`** *(代码已修 + 本地单测通过)*
  - **位置**：`S2:183–193,289–292,393–403,530–532`
  - **问题**：`_save_diagnostic_plot` 写死遍历 `["fps", "uniform", "lod", "lod_ctrl"]`，跑两方法直接 `KeyError`；`zarr_dir == out_dir` 时 `shutil.copy2` 复制 normalizer 到自身报 `SameFileError`；缺 matplotlib 时静默返回却仍递增 `diag_saved`。
  - **改法**：按实际 `methods` 动态画子图、返回绘制成功布尔值、源与目标 `resolve()` 相同时跳过复制。

- [x] **P2-2｜入口参数 fail-fast 校验与 CPU 显存统计修正** *(代码已修 + 本地单测通过)*
  - **位置**：`S3:169–176,196,355–358`，`S4:65–75,82,194–209`
  - **问题**：`To - 1 + Ta > H` 时官方 DP3 返回截短动作块但 `S4` 仍按 `Ta` 索引；`--device cpu` 时若机器有 CUDA 仍会查 CUDA 显存。
  - **改法**：入口断言 `To - 1 + Ta <= H`、合法正整数与非空 split；按 `device.type == "cuda"` 统计显存。

- [x] **P2-3｜修正浮点/int16 对照口径与阶段指标命名** *(代码与文档已修 + 配对统计单测通过：`envs_ms.extract_int16_pointclouds_batched` 走真实 `apply_texture_transforms=True` + 3D 双相机 xy 边检；分离 `is_near_hole` 与 `is_aligned_strict`；`S4` 增 `--compare-a/--compare-b` 配对差/Bootstrap CI/精确 McNemar p；`README.md` 已分列验证状态并补齐完整命令)*
  - **位置**：`S2:112–171`，`envs_ms.py:361–391`，`S4:214–245`，`README.md:3–7,22–30`
  - **问题**：① `S2` 所谓 `int16` 对照是在 world XYZ 上舍入，而上游是在相机坐标系乘 1000 转 `int16`；双相机只验了顶面 z 中位数差（测不出面内偏移）；② `ever_aligned` 未限制角度，不能解读为 2 mm 装配精度；③ `README` Step 3/4 命令缺必选参数 `--dp3-repo`/`--out-json`，且把 L4 已验与 G4 计划混写。
  - **改法**：补真实 shader `apply_texture_transforms=True` 对照；分列“已在 CPU/L4 验证”“待 G4 验证”“后续任务”并补全可复制命令；正式 G2-b 主表加报**配对成功率差 + McNemar/配对区间**（早停仅限 pilot）。

- [x] **P2-4｜补齐采样器单测边界覆盖** *(代码已修 + 本地单测 15/15 通过；`fpsample==0.3.3` 路径将在 G4 冒烟中同测)*
  - **位置**：`samplers_ms.py:63–109,135–199`，`test_e16_samplers.py:30–90`
  - **改法**：加 `0 <= lod_frac <= 1`、正预算、mask 形状校验，并在 `fpsample==0.3.3` 和 NumPy fallback 双路径下跑边界回归（当前本地 4/4 仅覆及 NumPy fallback）。

---

## 五、推荐放行顺序（把返工降到 0）

1. **先打完 P0-1 ~ P0-7 + P1-4 / P1-7 / P2-1**（本地 ~30–45 分钟改完 + 单测全绿）。
2. **用已有 50 集在 G4（RTX PRO 6000）跑一次 15 分钟联合冒烟**：
   - 验证真实 DP3 单批训练 + checkpoint 往返（验 P0-1 & P1-9）；
   - 验证 50 条已验示范在 `physx_gpu`（`B=1` & `B>1`）纯动作回放保真（验 P0-4）；
   - 并行跑 `seed 6 / step 72` 分相机遮挡诊断（验 P1-2）和 `z_min ∈ {-5, +3, +5 mm}` 去桌面消融（验 P1-1）。
3. **根据冒烟结果冻结正式参数**（主终点、正式 crop、负对照、held-out 初态清单、G4 吞吐），再启动 **500–1000 集正式 Gate G2-b**。
