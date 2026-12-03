# E16 / Plan 1 独立双审修改清单（Colab H100 微调前门禁）

- **审计对象**：`D:\scripts\771-plan1`（分支 `exp/plan1-rlbench-3dda`，commit `b654033`）
- **独立审计来源**：
  1. **Codex B (`gpt-6.2-astra` · `high`)** — 只读源码、全量 125 个 `.dat` 解码、`episodes.jsonl`/`offline_cov.jsonl` 重算、上游 `3d_diffuser_actor@4faf00b` 逐行核对
  2. **Claude Code (`claude-opus-5-5` · `high`)** — 独立只读源码、数据/权重校验、上游对齐与 Colab 就绪度核对
  3. **主控复核**：对照时间戳、上游 `diffuser_actor.py` / `encoder.py` / `datasets/utils.py` / `utils_with_rlbench.py` 与 `final_experimental_plan.md` 过滤必要性
- **核心结论**：**主干工程与 Gate G1 结论（`dense 69.3%` vs `uniform_1024 18.7%`，锁定 $N^* = 1024$，0 处魔改上游 3DDA，1.4 GB 训练集零损坏/零泄漏）完全过关；但先暂停启动 Colab H100，修完 1 项共识 P0（`lodctrl_1024` 对照组配额退化）+ 5 项极简 P1 后再开跑。总计改动不到 50 行代码，不需要重建 1.4 GB 数据集。**
- **修复与本地验收状态（2026-11-30 全部完成，可直接上 Colab H100）**：
  - [x] **P0-1**：`token_budget.py` 已改为世界系距 `ctrl_boxes` 中心最近的严格 `k_crit` 个非关键（`~cm`）token，并补记 `n_fg_kept` / `n_fg_post_fps`。本地 WSL 125 关键帧 `offline_cov` 实测：`lodctrl_1024` **FG Kept = `132.0 / 135.6`**（与 `lod_1024` 100% 精确一致）、**FG Post-FPS = `72.0 / 70.5`**、`Crit Kept = 27.0 / 28.9`；新版冻结权重闭环 rep-0 实测 **`6/25 = 24.0%`**（vs 配对 `dense` 17/25 `-44.0 pp, p=0.0034`；vs 配对 `lod_1024` 14/25 `-32.0 pp, p=0.0386`；配对 `uniform_1024` rep-0 为 `3/25 = 12.0%`），已写入 `G1_RESULTS.md`。
  - [x] **P1-1**：`README.md` 与 `finetune_e16.py`（`train_args.json["eval_protocol"]`）已锁死主表评等预算终点 `step_10000.pth`、`best.pth` 作补充诊断；`step=0` `val_loss` 已写入 `train_log.jsonl` 并初始化 `best_val` / `best.pth`。
  - [x] **P1-2**：`finetune_e16.py` 新增 `_atomic_save`（`.tmp` + `os.replace`）用于 `best.pth` / `last.pth` / `step_*.pth`；`--resume` 在覆盖 `train_args.json` 之前先断言 `state["cond"] == args.cond`（已在本地负测试验证拒绝错配且不损坏原 `train_args.json`）。
  - [x] **P1-3**：`colab_h100_finetune.ipynb` Cell 5 已改为生产参数并发冒烟最重对 `dense + lodctrl_1024`（`bs=32, workers=2, bf16, 10 steps`）+ 断言 `rc == 0` / loss 有限 / CLIP `bn1.num_batches_tracked == 600000`；Cell 6 新增 fail-fast 同伴终止与 `SERIAL_HEAVY_PAIR` 开关。本地 3 步 `finetune_e16.py` 实测确认 `bn1.num_batches_tracked == 600000` 严格冻结。
  - [x] **P1-4**：`colab_h100_finetune.ipynb` Cell 2 已锁定上游 `3d_diffuser_actor@4faf00bdf89a3b3d07e266a59a28f9fbd02c7844` 并打印 `token_budget.py` / `finetune_e16.py` SHA-256；Cell 4 断言 `train=100`、`val=25`、instructions 与 bounds 齐全。
  - [x] **P1-5**：`run_e16.py` 每条 `episodes.jsonl` 写入 `"checkpoint": basename` 并追加 `args_history.jsonl`，复用同 `--tag` 时若 checkpoint 不一致直接抛 `ValueError`（已通过本地单测）。
  - [x] **Drive 同步核对（`MyDrive/771_plan1`）**：
    - `code/token_budget.py` SHA-256: `7E27D9CD325A722FD1C23C47A2C1DE3BD96B1A90D3FA4975B29AB846746ED290`
    - `code/finetune_e16.py` SHA-256: `1990694874D012406EC832643255CDD196B95D1A3DA30535BD4884DA17BC3F5D`
    - `colab_h100_finetune.ipynb` SHA-256: `EE02CB65752D759D5A07BE917F27FBB7763436CEB72FB3B6F7904655A328E77D`

---

## 一、P0 — 上 Colab H100 前必须修复（1 项，双审完全共识）

### P0-1. `lodctrl_1024`（及 `lodctrlbig_1024`）实际退化为 `uniform_1024`，无法论证“同配额分配给非关键区”

- **双审实测证据**（`g1_cov/offline_cov.jsonl` 全量 125 关键帧 & 499 训练帧）：
  - `regions.InsertPeg()` 按**三维包围盒体积**而非**token 数量**定义 `ctrl`（两个干扰柱顶盖位于 $z \approx 0.867$，面积很小；而 `crit` 中的方环在抓起后占满腕部相机近景）。
  - `token_budget.py:178` 写的是 `k_fg = min(km.sum(), k_crit)`，因此当 `ctrl` 盒内点数远小于 `k_crit` 时，实际只集中了寥寥几个 token，其余全部回退为全场景均匀采样：

| 条件（$N = 1024$） | 原始池中位数 / 均值 | 前景实际保留（中位数） | 关键区保留（中位数） | 二次 FPS 后关键区（中位数） | 填满 `k_crit` 帧比例（125 离线 / 499 训练） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `uniform_1024` | — | — | 32 | 19 | — |
| **`lod_1024`** | `crit`: **133 / 135.6** | **133** | **133** | **40** | 100% / 100% |
| `lodctrl_1024`（现状） | `ctrl`: **7 / 8.6** | **7** | 31 | 17 | **0/125 (0%)** / **0/499 (0%)** |
| `lodctrlbig_1024`（现状） | `ctrlbig`: 26 / 31.7 | 25 | 31 | 16 | 20/125 (16%) / 89/499 (18%) |

  - 闭环 rep-0 也印证了这一点：`lodctrl_1024` = **4/25** vs 配对 `uniform_1024` = **3/25**。
- **为什么必须改**：如果不改，Colab H100 四路微调里花 25% 算力训出来的 `lodctrl_1024` 只是 `uniform_1024` 的近乎重复版，无法区分“**集中到关键几何区域有效**”与“**只要把 ~133 个 token 集中到任意紧凑区域就有效**”。
- **最小修复方案（约 10 行，改 `token_budget.py`，无需重建 1.4 GB 数据集）**：
  1. 因为每条 `.dat` 已保存世界系 `ctrl_boxes` 中心，直接把 `token_budget.py:174-179` 的 `lodctrl` 分支改为**按世界系欧氏距离选取距 `ctrl_boxes` 中心最近的、严格等于 `k_crit` 个非关键区（`~cm`）token**，剩余 `N - k_crit` 沿用现有均匀背景采样规则：
     ```python
     elif kind == "lodctrl":
         kb = _boxes_for_batch(ctrl_boxes, b, B)
         if kb and k_crit > 0:
             ctr = torch.stack(
                 [torch.as_tensor(t, dtype=pts.dtype, device=device) for _, t, _ in kb],
                 dim=0,
             )
             d = torch.cdist(pts, ctr).min(dim=1).values
             d[cm] = float("inf")  # 绝不占用关键区 token
             n_avail = int((~cm).sum().item())
             k_fg = min(k_crit, n_avail)
             sel = torch.topk(d, k_fg, largest=False).indices
             fg_mask = torch.zeros(M, dtype=torch.bool, device=device)
             fg_mask[sel] = True
         else:
             fg_mask = torch.zeros(M, dtype=torch.bool, device=device)
             k_fg = 0
     ```
  2. 在 `token_budget.py` 的 `info` 中补充记录 `n_fg_kept` 与 `n_fg_post_fps`（直接反映实际选中的前景池，不再只靠小盒子的 `n_ctrl_kept`）。
  3. **本地 0 Colab 额度验证**：
     - 重跑 `--mode offline_cov`（约 2 分钟），确认 `lodctrl_1024` 满足 `n_fg_kept == n_crit_kept(lod)`（中位数 ~133）且 `n_crit_kept ≈ 30–32`；
     - 用新 `lodctrl_1024` 重跑本地冻结权重闭环 rep-0（约 20 分钟），更新 `G1_RESULTS.md` 第 20 行与第 40 行（同时注明与 `uniform_1024` 同 rep-0 配对基线为 `3/25`）。
  4. **同步 Drive**：务必把更新后的 `token_budget.py` 重新上传覆盖 `MyDrive/771_plan1/code/token_budget.py`（见 P1-4）。
- *（备选降级方案：如果明确决定论文只声明“等体积非关键框”而非“等配额非关键区”，则可不改代码但必须同步修改 `G1_RESULTS.md`/`README.md` 措辞；**强烈建议采用上面的 10 行代码修复**，论证严格得多且成本几乎为零。）*

---

## 二、P1 — 高价值、极简必做项（5 项，总计 ~35 行）

### P1-1. 开训前锁死 4 路评测的 Checkpoint 选择规则 + 修正 `step=0` 的 `best_val`
- **证据**：10,000 steps × batch 32 / 499 keyframes ≈ **641 epochs**，单任务微调有后期过拟合风险；但 `finetune_e16.py:312-314` 计算了 `step=0` 验证损失却未赋值给 `best_val`（初始为 `inf`），导致即便微调使 val loss 变差，`step=1000` 也会覆盖写入 `best.pth`；且文档未预先声明最终 75 集主表评 `step_10000.pth` 还是 `best.pth`。
- **最小修复**：
  1. 在 `README.md` / `train_args.json` 提前写死主实验规则：**主表统一评测同预算终点 `step_10000.pth`（消除“diffusion 噪声损失选点与闭环成功率失配”偏差），同时保留 `best.pth`（按 val loss 选）作为补充诊断**。
  2. 在 `finetune_e16.py:312-314` 将 `step=0` 的 `val_loss` 写入 `train_log.jsonl`（若决定改用 `best.pth` 作主表，则顺手初始化 `best_val = vloss` 并保存 `step=0` 基准）。

### P1-2. `finetune_e16.py` 原子写盘 + `--resume` 条件校验
- **证据**：`finetune_e16.py:388, 401` 直接向 Google Drive 挂载目录覆盖写入 168–191 MB 的 `best.pth` / `last.pth`，若 Colab 断连正好发生在写盘中途，`last.pth` 会损坏且 `--resume` 在 `torch.load` 崩溃；`finetune_e16.py:228` 在读取 `last.pth` 之前就覆盖了 `train_args.json`，且 line 303 未校验 `state["cond"] == args.cond`。
- **最小修复（~8 行）**：
  - 封装 `_atomic_save(obj, path)`：先写入同目录 `path + ".tmp"` 再 `os.replace(tmp, path)`，用于 `best.pth` 与 `last.pth`。
  - `--resume` 时先校验 `assert state.get("cond") == args.cond`，再加载权重与优化器；改完 P0-1 后的 `lodctrl_1024` 使用干净的 `--out-dir`。

### P1-3. 强化 Colab Cell 5 冒烟：覆盖现版代码 + 最重并行对 `dense + lodctrl_1024` + 检查 CLIP BN 冻结
- **证据（主控独立核实）**：
  - 本地 `local_train_smoke/*/last.pth` 生成于 `22:58:48`，而 `finetune_e16.py` 最后修改于 `23:00:43`（滞后 2 分钟）；实查全部 4 个本地 smoke 权重，`encoder.backbone.bn1.num_batches_tracked` 均从 `600000` 变成了 `600003`（55 个 BN running stats 全被改写），说明当前版本里的 `model.encoder.backbone.eval()` 以及 `batch_size=32, num_workers=2` 从未实际跑过冒烟。
  - 当前 Notebook Cell 5 只用 `!python`（Colab 中非零退出码**不会抛异常阻断后续 Cell**）单跑了最轻的 `lod_1024`（204 token），而 Cell 6 会先烧 10,000 步 `{uniform, lod}`，最后才尝试注意力矩阵大 **16×**（`820²` vs `205²`）的 `{dense, lodctrl_1024}` 双进程并发——万一 H100 显存 OOM 或某个子进程报错，会浪费半场 H100 算力。
- **最小修复（~15 行，改 `colab_h100_finetune.ipynb` Cell 5 & Cell 6）**：
  - Cell 5 改用 `subprocess.run(..., check=True)`，以生产配置（`batch_size=32, num_workers=2, --bf16`）并发短跑 `dense` + `lodctrl_1024` 各 **5–10 步**，并断言：① 两个进程 `rc == 0` 且 loss 有限；② 保存出的 checkpoint 中 `encoder.backbone.bn1.num_batches_tracked == 600000`（证实 CLIP BN 严格冻结）。
  - 若 Cell 5 发现并发 `dense + lodctrl_1024` OOM，直接在 Cell 6 改为 `dense` 与 `lodctrl_1024` 顺序单跑（保持 `batch_size=32` 不变）；并在 `run_pair` 中当任一子进程异常退出时及时终止同伴进程，不空等。

### P1-4. Colab Cell 2 & Cell 4 最小防呆校验（防旧 Drive 脚本 / 残缺解压 / 浮动上游）
- **证据**：Cell 2 无 `GITHUB_TOKEN` 时直接从 `MyDrive/771_plan1/code/*.py` 拷贝，没有任何版本/哈希打印（改完 P0-1 若漏传 Drive 会静默训错版本）；上游 `3d_diffuser_actor` 未锁 commit；Cell 4 只要看到 `train/` 目录存在就跳过解压，不检查文件数量。
- **最小修复（~10 行，改 `colab_h100_finetune.ipynb` Cell 2 & Cell 4）**：
  - Cell 2 克隆 `3d_diffuser_actor` 后锁定 `4faf00bdf89a3b3d07e266a59a28f9fbd02c7844`，并打印同步后 `token_budget.py` 与 `finetune_e16.py` 的 `sha256sum`（与本地提交比对）。
  - Cell 4 解压后断言 `train/ep*.dat` 共 **100** 个、`val/ep*.dat` 共 **25** 个、`instructions_insert_onto_square_peg.pkl` 及 `18_peract_tasks_location_bounds.json` 均存在（本地已核验 `e16_insert_peg_256.tar` SHA-256 为 `184ce98b5c7cd868b83e7fdbb8cce9c8e78882bae37115c0a384365508a8c4a0`）。

### P1-5. 本地闭环评测增加 checkpoint 身份隔离（防复评覆盖）+ 补齐冻结权重配对基线
- **证据**：`run_e16.py:552` 的断点续跑去重键为 `(cond, bypass_fps, rep, ep)`，**不含 checkpoint 标识**，且每次运行直接覆写 `args.json`（当前 `g1_closed/args.json` 已丢失前两组条件）；另外，冻结权重 `lod_1024` 在 rep-0 已有 `14/25 = 56.0%`，若后续想区分“微调带来的增益”与“冻结权重本身的 LoD 增益”，需要同集配对对比。
- **最小修复（~5 行，改 `run_e16.py`）**：
  - 每条 `episodes.jsonl` 记录写入 `"checkpoint": os.path.basename(args.checkpoint)`；若目标 `--tag` 已有 `episodes.jsonl` 且 checkpoint 名称不一致，直接报错拒绝混写（评测微调权重时每个 checkpoint 使用独立 `--tag`，例如 `ft_n1024_step10k_<cond>`）。
  - 可在本地 WSL 顺手补齐冻结权重的 `lod_1024`（rep 1–2）与新 `lodctrl_1024`（rep 0–2），0 Colab 额度即可得到完整 75 集“冻结 vs 微调”配对对照。

---

## 三、明确确认“不需要改”的项目（双审验证通过，避免过度折腾）

以下项目均经 `gpt-6.2-astra` + `claude-opus-5-5` + 主控源码核对**验证正确或影响可忽略**，**不要浪费时间改动**：

1. **不要重建 1.4 GB 数据集（`e16_insert_peg_256.tar`）**：全量 100 train（499 关键帧，20 变体）+ 25 val（125 关键帧，10 变体）`.dat` 解码全通，`target_actions[:-1] == curr_grippers[1:]` 100% 严格对齐，train/val/test 随机种子与轨迹哈希 **0 重叠**，4 个分片日志 0 警告、0 回退，本地 `.tar` 131 个条目与目录逐字节一致。*（注：论文措辞写“seeded re-renders”即可，因极个别轨迹 OMPL 路径有轻微差异如 ep69 为 4 帧，但内部观测/动作/ROI 框完全自洽。）*
2. **不要改 RGB 归一化、四元数格式（`wxyz`）、`curr_gripper` 历史、`target_action`/`traj_mask` 或 `Resize(0.75, 1.25)`**：
   - 训练 `/255.0 → [0, 1]` 与评测 `[-1, 1] → /2+0.5 → [0, 1]` 完全等价；
   - RLBench 原始 `xyzw` 透传 + `quaternion_format="wxyz"` 与官方发布的 `diffuser_actor_peract.pth` 严格一致；
   - `Resize` 对 RGB/PCD 联合做最近邻缩放 + 镜像填充 + 同框裁剪，点云世界坐标与 ROI 框保持有效；
   - `diffuser_actor.py:328` 自动切片 `curr_gripper[..., :7]`，传 8 维无任何问题。
3. **不要改上游 `third_party/3d_diffuser_actor`（保持 0 改动）或重做 `token_budget.py` 挂钩位置 / `gpu_farthest_point_sampler`**：
   - `vl_attention` 设置了 `self_attention1=False`（纯 vision→language 交叉注意力，不混合视觉 token），因此在 VL attention 之前 `gather` 与之后 `gather` 数学等价；
   - `gpu_farthest_point_sampler` 始终显式转 `float64`（不受 `bf16` autocast 影响）且与 `dgl` 逐比特一致。
4. **不要加 EMA、换 LR 调度器、给 `in_boxes` 强写 FP32 或做 RNG 级精准续训**：
   - 上游 3DDA 本身无 EMA 且用恒定学习率 AdamW；四路共享 `lr=5e-5, wd=5e-4, grad_clip=1.0` 公平合理；
   - `bf16` 下 `in_boxes` 矩阵乘仅造成 185 / 2.04M（<0.01%、<0.2 mm 边界）token 翻转，四路一致且不影响结论；
   - `token_budget` 的采样种子按 `step` 绑定，断点续训掩码仍可复现。
5. **不要改 `run_e16.py` 异常处理逻辑或重跑 `dense`/`uniform_1024` 的 G1 75 集闭环**：
   - 异常捕获与上游 `_evaluate_task_on_one_variation` 一致，且 3,320 次真实闭环决策中异常次数为 **0**；
   - `G1_RESULTS.md` 的核心数字（`52/75 = 69.3%`、`14/75 = 18.7%`、McNemar $p = 1.62\times 10^{-9}$、25 集聚类置换检验 $p = 3.81\times 10^{-6}$）均已从原始 `episodes.jsonl` 逐位复现。
6. **不要在 Colab 额外折腾 DGL / FlashAttention / CoppeliaSim / PyRep 安装**：
   - `finetune_e16.py` 的传递导入干净且自带 DGL stub；`diffusers==0.31.0` 的 `DDPMScheduler` 与 3DDA 兼容。若 Cell 3/5 因 Colab 默认新版依赖触发 `pkg_resources`（CLIP）或 `huggingface_hub` 报错，按需补一句 `pip install "setuptools<81" "huggingface_hub<1.0"` 即可，不必预先复杂化。

---

## 四、推荐执行顺序（预计本地 ~25 分钟修完即上 H100）

1. 按 **P0-1** 修改 `token_budget.py`（~10 行）+ **P1-1 / P1-2** 修改 `finetune_e16.py`（~10 行）+ **P1-5** 修改 `run_e16.py`（~5 行）+ **P1-3 / P1-4** 更新 `colab_h100_finetune.ipynb`（~25 行）。
2. 本地 WSL 跑 2 分钟 `offline_cov` + 20 分钟新 `lodctrl_1024` rep-0 闭环，更新 `G1_RESULTS.md`。
3. `git commit` & `git push origin exp/plan1-rlbench-3dda`，并**把更新后的 `token_budget.py`、`finetune_e16.py`、`colab_h100_finetune.ipynb` 同步覆盖到 `MyDrive/771_plan1`**（核对 SHA-256）。
4. 打开 Colab H100 运行 Cell 1–5（验证 `dense + lodctrl_1024` 并发显存与 CLIP BN `600000` 冻结通过），随后启动 Cell 6 四路微调。
