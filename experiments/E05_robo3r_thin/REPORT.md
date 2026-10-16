# R3 · Robo3R 细结构分层评测（只做推理）

2026-10-15 · 执行会话 r3（LIT_REVIEW.md §3 复现 #3）· 代码：[experiments/E05_robo3r_thin/](../../experiments/E05_robo3r_thin/)

## 0. 结论（≤5 行）

1. **测试集里几乎没有"1.5 mm 细物体"：** 相机离物体约 1.1 m（fx≈382），1 px ≈ 2.9 mm。物理宽度 < 2 mm 的物体像素只占 0.04 %；去掉遮挡造成的"碎边"后只剩 0.009 %（16k 张图里一共 9.3k 个像素）。**C4 在论文自己的测试集上无法定量检验。**
2. **论文的全局指标能复现（6.3–6.4 mm vs 论文 0.006 m），但它被桌面主导：** 桌面占有效像素 82 %，物体只占 3.9 %。物体像素的 L1 是 16.4 mm（全局 6.6 mm），3D 误差中位数约 17 mm。
3. **按像素宽度分层：Robo3R 没有双目那种"悬崖"，而是平缓地变差。** 1–2 px 的物体像素 |dz|<5 mm 只有 13 %，>16 px 为 28 %；双目在 ≤4.5 px 时基本是 0。"背景回填"只占 6–9 %（双目是主要失效模式）。
4. **扣掉每个物体的整体深度偏移之后，细部形状误差明显更大：** 桌上物体、无遮挡的 1–2 px 像素中位残差 11.7 mm（5 mm 内 30 %），>16 px 只有 4.5 mm（53 %）；也有刀片被整体拉到背景深度的典型失败。
5. **判定：** 论文"能重建 1.5 mm"的说法**没有被定量支持**。测试集里几乎没有这样的结构；在能测的 1–4 px（约 3–12 mm）范围内，Robo3R 不丢点，但几何误差是厘米级，远大于 1.5 mm。

---

## 1. 做了什么

| 步骤 | 内容 |
|---|---|
| 数据 | HF `yangsizhe/Robo3R` 的两个测试集：`1kScenes_not-in-gripper_test`（notgrip）和 `1kScenes_in-gripper_test`（grip），各 1000 场景 × 10 时刻 × 4 相机。**没有下载任何训练数据。** |
| 权重 | `franka_wQpos.pth`（主模型）、`franka_woQpos.pth`（无关节角）、`pi3.pth`（Robo3R 的初始化，也作为 π3 零样本基线） |
| 输入流水线 | 直接调用 Robo3R 自己的 `ThreeDP4MWAI` 数据类（`util/data_util.py:2225-2331`）：640×480 → 630×476，深度按 `/2**16*10`（:2253），mask 50/100/150（:2264-2268）。干净评测用 `transform='imgnorm'`、`aug_crop=0`，并指定相机 |
| 推理 | 单目（B 张图 × N=1 视角），bf16 autocast，和 `eval.py:127` 一样 |
| 拼合 | 和 `eval.py:133-137` 一样，用 **GT mask** 选 robot / object / table 三个头的点。π3 用通用 `local_points` 头 |
| 尺度对齐 | 直接调用 `robo3r/models/loss_eval.py` 的 `PointLoss`：每张图一个最优尺度 S（:62-73，权重 1/z，4096 点最近邻重采样），全局指标是对齐后在所有有效像素上逐坐标 L1 的平均（:78），单位米 |
| 子集 | 干净分层评测：Robo3R wQpos 每个 split 150 场景（步长 6）× 时刻 {0,5} × 4 相机 = 2400 张；π3、woQpos 各 75 场景 = 1200 张。论文协议复现：wQpos 1600 张，π3 800 张。GT 统计：2000 场景 × {0,5} × 4 相机 = 16000 张 |

### 1.1 细结构定义（[thin_labels.py](../../experiments/E05_robo3r_thin/thin_labels.py)）

- **局部宽度（px）**：每个物体像素的值，是"能放进物体区域并覆盖这个像素的最大圆盘"的直径（local thickness）。在 2× 上采样的 mask 上算，这样奇数和偶数宽度一样精确（自测：1/2/3/5/8/12 px 的条带分别得到 1/2/3/5/8/12）。上限 16 px，超过记为 ">16"。
- **区域边界** = 非物体像素，以及物体内部的 GT 深度跳变（> max(5 mm, 2 % z)），因为所有物体共用标签 150，相互接触的物体要切开。**图像边界不算边界**，被画面截断的物体不会被误判为细。
- **物理宽度（mm）** = 宽度(px) × z / fx。
- **分层**：像素宽度 1–2 / 3–4 / 5–7 / 8–16 / >16 px；物理宽度 <2 / 2–5 / 5–10 / 10–20 / >20 mm。
- **"free silhouette"（无遮挡细边）**：在 (w+1) px 内没有比它近 ≥1 cm 的机器人或物体像素。剩下的细像素多半是**被遮挡物体露出来的碎边**，或者物体自身较近部分旁边的收尖处。桌面不算遮挡物，否则斜视角下物体前方的桌面会误报（例图：[figs/occl_flag_examples.png](figs/occl_flag_examples.png)）。
- **桌外物体**（post hoc，[posthoc_offtable.py](../../experiments/E05_robo3r_thin/posthoc_offtable.py)）：物体连通块外圈 5 px 内超过 50 % 是环境背景（mask 0，没有 GT 深度）。也就是掉到桌外、落在 HDR 环境贴图"地面"上的物体。

### 1.2 指标（每个分层）

| 指标 | 定义 |
|---|---|
| e3 / \|dz\| | 每个像素对齐后预测点与 GT 点的欧氏距离 / 深度差 |
| acc@τ | 同一像素 e3 < τ 的比例 |
| rec@τ（NN 召回） | GT 点在预测点云（所有有效像素、GT-mask 拼合）里，τ 内有最近邻的比例。τ = 2/5/10 mm |
| recPM@5 | 同上，但预测点云按**预测** mask 选头，相当于 inference.py 实际输出的点云 |
| Chamfer | (GT→预测 NN 距离均值 + 预测→GT NN 距离均值)/2，单个距离截断在 50 mm。KD 树只建在查询像素 ±20 px 的范围内（1.1 m 处 20 px ≈ 6 cm，大于截断距离） |
| objmask% | GT 物体像素中，预测 object mask > 0.5 的比例 |
| bgfill% | 背景回填：先用 21×21 窗口内 GT 深度的最大值作为"后方背景深度" z_bg，只看 z_bg − z_gt > 2 cm 的像素，统计 t = (z_pred − z_gt)/(z_bg − z_gt) > 0.5 的比例（t=0 正确，t=1 等于背景） |
| 扣除物体偏移 | 每个物体连通块减去它的 dz 中位数后再算 \|dz\|，用来区分"整体放错深度"和"局部形状错" |

---

## 2. 环境、版本和命令

- **平台：** Windows 原生（不走 WSL；数据在 NTFS 上，8 万个小文件 I/O 更快）。venv：`envs/robo3r`，Python 3.13.14，torch 2.7.1+cu126，torchvision 0.22.1，numpy 2.2.6，scipy 1.18.1，opencv 5.0.0，hydra-core 1.3.2。GPU：RTX 4060 Laptop 8 GB，驱动 591.86。
- **Robo3R 代码：** `third_party/Robo3R`，commit `10fbd8efe40c8a1f4539f2c2c68f649e4e2bff7e`（2026-06-21），**没有修改任何第三方文件**。cuRobo 和 torch-tensorrt 没装：只有 PnP 精化要 cuRobo，局部点指标用不到。
- **两处运行时补丁**（在 [common.py](../../experiments/E05_robo3r_thin/common.py) 里做，不改源码）：
  1. Windows 版 torch 没有 FlashAttention kernel，而 `robo3r/models/layers/attention.py:103/255/370` 在 bf16 下强制用 `SDPBackend.FLASH_ATTENTION`，会报 "No available kernel"。补丁让它也能用 EFFICIENT_ATTENTION。两者都是精确注意力，不是近似。
  2. 权重用 `torch.load(mmap=True)` 直接载入已经放到 GPU 的模型，语义和 `util/train_util.py:83-87` 一样（`load_state_dict(ck['model'], strict=False)`，先 pi3 后 Robo3R，同 `eval.py:92-93`）。改这一步是因为 RAM 和其他会话共享，原来的方式在 CPU 上峰值约 8 GB，导致 OOM。**验证：** 新旧加载方式在同 4 张图上的 point_err 和 S **逐位相同**（`raw/verify/`）。
- **RoPE**：没有 CUDA 版 cuRoPE2D，代码自动退回到 PyTorch 实现，只影响速度。
- **流水线核对：** [classwise_check.py](../../experiments/E05_robo3r_thin/classwise_check.py) 在 400 张图上用我自己的 numpy 重算全局指标，与 `Robo3RLoss` 返回值的最大差 7×10⁻⁸ m（wQpos 和 π3 都是）。

命令（PowerShell / Git Bash，在 `experiments/E05_robo3r_thin` 下）：
```bash
wsl.exe -e bash experiments/E05_robo3r_thin/download.sh        # hf download，只下权重和两个 test tar.gz
tar -xzf 1kScenes_not-in-gripper_test.tar.gz                    # 在各自目录里解压（Windows bsdtar）
./run_all.sh            # 全部 GPU 任务 + GT 统计；每个任务经 gpu_run.sh 拿 GPU 锁
python posthoc_offtable.py --tags robo3r_wq__notgrip,robo3r_wq__grip
python aggregate.py     # 表格 -> summary_auto.md / table_*.csv，图 -> figs/
python viz_cases.py --tag robo3r_wq__notgrip --mode worst --on_table
```
单个评测示例：`python run_eval.py --model robo3r_wq --splits grip --n_scenes 150 --scene_stride 6 --frames 0,5 --cams 0,1,2,3 --bs 4 --workers 1 --analysis_procs 2`。

---

## 3. 测试集里到底有多少细结构（GT 统计，16000 张图）

来源：[raw/gt_census.csv](raw/gt_census.csv)，图 [figs/census.png](figs/census.png)。

- 物体深度中位数 **1.11 m**（p10 0.78，p90 1.46）；fx 中位数 381.8 → **1 px ≈ 2.9 mm**。论文说的 1.5 mm 在这里只有约 0.5 px。

| 物体像素占比 | 1–2 px | 3–4 px | 5–7 px | 8–16 px | >16 px |
|---|---|---|---|---|---|
| 全部 | 1.33 % | 1.29 % | 3.68 % | 10.99 % | 82.7 % |
| 仅 free silhouette | 0.40 % | 0.35 % | 0.67 % | 1.34 % | 81.5 % |

| 物体像素占比 | <2 mm | 2–5 mm | 5–10 mm | 10–20 mm | >20 mm |
|---|---|---|---|---|---|
| 全部 | **0.039 %**（41k px） | 0.64 % | 1.30 % | 3.72 % | 94.3 % |
| 仅 free silhouette | **0.009 %**（9.3k px） | 0.20 % | 0.42 % | 0.77 % | 82.9 % |

- 76 % 的图里有 ≤4 px 的细区域（≥10 px 面积），但其中大部分是遮挡碎边或物体收尖。去掉遮挡后，47.7 % 的图仍有至少一个 ≤4 px 的 free 区域（共 19 230 个）。
- 目测（[figs/random_thin_*.png](figs/)、[figs/occl_flag_examples.png](figs/occl_flag_examples.png)）：物体基本是玩具、杯子、计算器、1–2 cm 粗的圆柱这类"块状"东西。细像素来自它们的边缘、收尖、把手、刀片、四肢，**没有看到电线、细针、细孔这类专门的细结构**。
- 有 26 %（notgrip）到 37 %（grip）的图里有**掉在桌外的物体**，它们落在环境贴图"地面"上，周围没有 GT 深度。

**这本身就是一个发现：** Robo3R 的测试集不能用来检验"1.5 mm"这个说法，物理上 ≤2 mm 的可见结构几乎不存在。下面能测的"细"其实是 1–4 px，也就是物理宽度约 3–12 mm。

---

## 4. 全局指标复现

| 设置 | 图数 | Point Err（mm，逐坐标 L1） | Scale Err | 论文 Table I（单目） |
|---|---|---|---|---|
| Robo3R wQpos，**论文协议**（colorjitter + aug_crop=16 + 随机相机，同 `eval.py:78`） | 1600 | **6.43**（notgrip 6.37 / grip 6.49） | 0.0070 | 0.006 / 0.007 |
| Robo3R wQpos，干净输入 | 2400 | 6.26 | 0.0072 | — |
| Robo3R woQpos，干净输入 | 1200 | ≈6.5（notgrip 6.6 / grip 6.4） | 0.0077 | （Table VIII 双目 w/o state 0.006） |
| π3，论文协议 | 800 | **61.8** | 1.41 | 0.061 / 0.497 |
| π3，干净输入 | 1200 | 59.9 | 1.47 | — |

→ **两个数都复现了**，流水线与论文一致。π3 的 Scale Err 和论文差很多（1.41 vs 0.497），可能是因为 π3 没有训练过 scale 头（权重是随机的），论文可能用了别的尺度定义。这不影响 Point Err。

**全局指标按类别分解**（[raw/classwise_robo3r_wq.csv](raw/classwise_robo3r_wq.csv)，400 张）：

| 类别 | 有效像素占比 | L1（mm） | 3D 误差均值（mm） | 3D 误差中位数（逐图中位数的中位数） |
|---|---|---|---|---|
| 桌面 | **82.1 %** | 6.0 | 12.5 | 10.4 |
| 机器人 | 14.1 % | 7.0 | 14.2 | 10.6 |
| 物体 | **3.9 %** | **16.4** | **33.9** | **16.8** |
| 全部（论文指标） | 100 % | 6.6 | — | — |

π3 对应为桌面 57.7 / 机器人 72.3 / 物体 68.5 mm L1。

---

## 5. 分层结果（Robo3R wQpos，2400 张，两个 split 合并）

完整表格（含 mm 分层和 free 分层）：[summary_auto.md](summary_auto.md)，CSV：`table_robo3r_wq_{px,mm,pxfree,medians}.csv`。

### 5.1 按像素宽度（全部物体像素）

| 宽度 | 图数 | 像素 | e3 均值 / 中位数（mm） | \|dz\| 均值（mm） | acc@5 | rec@2 | rec@5 | rec@10 | recPM@5 | Chamfer（mm） | objmask% | bgfill% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1–2 px | 2125 | 209 853 | 56.9 / 27.9 | 48.8 | 1.9 % | 3.0 % | 15.7 % | 36.6 % | 14.4 % | 18.2 | 63.3 % | 6.9 % |
| 3–4 px | 1955 | 191 203 | 56.2 / 25.5 | 47.6 | 1.8 % | 3.4 % | 17.3 % | 39.2 % | 16.4 % | 17.3 | 79.4 % | 5.6 % |
| 5–7 px | 2125 | 546 567 | 46.9 / 22.7 | 38.8 | 1.9 % | 4.5 % | 20.4 % | 43.6 % | 19.6 % | 16.1 | 85.5 % | 5.6 % |
| 8–16 px | 2091 | 1 628 194 | 39.9 / 20.8 | 32.3 | 2.4 % | 5.5 % | 23.2 % | 46.8 % | 22.8 % | 15.1 | 92.8 % | 5.0 % |
| >16 px | 1909 | 12 890 746 | 27.1 / 16.9 | 20.5 | 3.7 % | 8.1 % | 29.1 % | 54.4 % | 29.0 % | 13.0 | 98.6 % | 5.5 % |

### 5.2 按物理宽度

| 宽度 | 像素 | e3 均值（mm） | rec@5 | rec@10 | Chamfer（mm） | objmask% | bgfill% |
|---|---|---|---|---|---|---|---|
| <2 mm | 5 521（325 张图） | 51.4 | 20.5 % | 52.3 % | 14.7 | 64.5 % | **14.1 %** |
| 2–5 mm | 98 498 | 51.1 | 16.6 % | 37.9 % | 17.6 | 59.0 % | 7.5 % |
| 5–10 mm | 193 250 | 47.9 | 17.9 % | 40.0 % | 16.8 | 73.0 % | 6.3 % |
| 10–20 mm | 528 311 | 41.5 | 21.4 % | 44.8 % | 15.7 | 84.7 % | 5.6 % |
| >20 mm | 14 640 983 | 29.1 | 27.2 % | 52.0 % | 13.7 | 97.9 % | 5.5 % |

<2 mm 的像素物理上很细，但都出现在相机很近的情况下，像素宽度是 1 px。它们的 bgfill 是 14 %，是所有分层里最高的；平均 dz 偏差 +17.8 mm，偏向后方。样本太少（325 张图），只能算一个提示。

### 5.3 桌上 / 桌外拆分，扣除物体整体偏移（[table_offtable_split.csv](table_offtable_split.csv)）

| 组 | 宽度 | 像素 | e3 中位数 | \|dz\|<5 mm | \|dz\|/z<1 % | rec@5 | rec@10 | **扣偏移后 \|dz\|<5 mm** | **扣偏移后 \|dz\| 中位数** |
|---|---|---|---|---|---|---|---|---|---|
| 桌上 | 1–2 px | 173 885 | 25.5 | 16.3 % | 33.8 % | 17.5 % | 40.4 % | 20.3 % | 16.8 mm |
| 桌上 | 1–2 px free | 52 932 | 20.6 | 24.1 % | 44.1 % | 22.7 % | 45.4 % | **29.5 %** | **11.7 mm** |
| 桌上 | 3–4 px free | 44 534 | 21.6 | 20.6 % | 38.1 % | 19.8 % | 41.1 % | 25.3 % | 12.9 mm |
| 桌上 | 5–7 px free | 87 494 | 19.0 | 26.4 % | 46.5 % | 24.8 % | 46.7 % | 32.1 % | 10.3 mm |
| 桌上 | 8–16 px free | 179 942 | 17.6 | 28.7 % | 50.9 % | 26.4 % | 49.3 % | 44.8 % | 6.0 mm |
| 桌上 | >16 px | 4 232 168* | 16.3 | 29.3 % | 53.2 % | 30.2 % | 56.4 % | **53.3 %** | **4.5 mm** |
| 桌外 | 1–2 px | 35 968 | 46.0 | 7.5 % | 18.4 % | 7.1 % | 18.1 % | 17.3 % | 19.0 mm |
| 桌外 | >16 px | 485 594* | 24.9 | 16.8 % | 35.9 % | 18.6 % | 37.3 % | 43.1 % | 6.3 mm |

\* >16 px 是每张图抽 3000 个像素的样本。"扣偏移"用的物体中位数是在查询像素上估的，细像素在里面占比偏高，所以这个估计偏保守。

**对照：** woQpos 几乎一样（桌上 1–2 px free：扣偏移后 29.8 %，>16 px 52.7 %）；π3 零样本整体差很多（1–2 px free 17.3 %，>16 px 34.2 %；e3 中位数约 90 mm）。见 `table_offtable_split_{robo3r_woq,pi3}.csv`。

### 5.4 曲线和背景回填（[figs/recall_vs_width.png](figs/recall_vs_width.png)）

![recall vs width](figs/recall_vs_width.png)

- **左：** 逐像素 |dz|<5 mm 随宽度变化，叠加 SAPIEN 双目探针（0.3–0.6 m，同一判据）的点。
  - Robo3R：1 px 13 %，4 px 16 %，8 px 20 %，>16 px 28 %。用相对误差 |dz|/z<1 % 是 28 % → 52 %。
  - 双目：≤4.5 px 0–10 %，≥7.6 px 76–94 %。
  - **形状不同：** 双目是 S 形悬崖；Robo3R 是平缓斜线，但整体基线低，因为它在约 1.1 m 处的深度误差是厘米级。两者的工作距离不同（0.3–0.6 m vs 1.1 m），所以只能比较曲线形状，不能直接比较高度。
- **中：** NN 召回 @5 mm 从 15 % 升到 29 %，@10 mm 从 35 % 升到 55 %。free silhouette 像素比全部细像素高 3–5 个点。
- **右：** ≤4 px 像素的 t 分布在 0 附近有一个峰（|t|<0.25 的占 61 %）。t>0.5（偏向背景）只有 6.2 %，free 像素是 9.2 %；t<−0.5（比 GT 近很多）占 13.8 %，主要来自遮挡碎边，free 像素只有 6.3 %。也就是说，**碎边像素被填成了遮挡物（前景）的深度。** π3 对应的 t>0.5 是 31 %，它的误差整体就大。
- **和双目的对比：** 双目丢掉的细像素会**被填成背景深度**；Robo3R 只有 6–9 % 是这样，而且这个比例和宽物体的 5.5 % 相差不大。Robo3R 的细结构误差主要是"形状不准"和"整个物体放错深度"，而不是"消失"。

### 5.5 典型失败（[figs/worst_ontable_thin_robo3r_wq__notgrip.png](figs/worst_ontable_thin_robo3r_wq__notgrip.png)、[…__grip.png](figs/worst_ontable_thin_robo3r_wq__grip.png)；随机样例 [random_thin_*.png](figs/)；含桌外物体的最差样例 [worst_thin_robo3r_wq__notgrip.png](figs/worst_thin_robo3r_wq__notgrip.png)）

![worst on-table](figs/worst_ontable_thin_robo3r_wq__notgrip.png)

- **s498（两个相机视角都出现）：** 刀片式细片，宽 2–4 px。刀片被预测到接近背景的深度，误差 ≥30 mm，而相连的把手误差 <10 mm。这是最接近"细结构被背景回填"的例子。
- **s174 小人偶、s534：** 整个物体被放错深度，误差 >30 mm，细四肢只是跟着一起错。
- **s126 细支架：** 薄边误差 20–30 mm。
- **桌外物体**（未过滤的最差样例图）：整块预测成一个平面或整体偏移 3–10 cm。这和细不细无关，是另一种失败。

---

## 6. 时间、算力和磁盘

| 项 | 值 |
|---|---|
| 单张推理（bf16，B=4，630×476） | 0.26–0.28 s/张（Robo3R 和 π3 一样）；论文 4090 是 43.5 Hz |
| 显存峰值 | 5.76 GiB allocated / 6.03 GiB reserved，**8 GB 卡放得下** |
| GPU 总时长 | 模型前向 0.53 h；含数据和分析的 GPU 任务墙钟 0.73 h（9 个评测任务，共 8000 张图）+ 2 个分类检查约 6 min，**合计 < 1 GPU·h** |
| CPU 分析 | GT 统计 16000 张约 40 min（3 进程）；post-hoc 每个模型约 10 min |
| 整体墙钟 | 约 2.5 h。另外约 1 h 耽误在与 r4 争 GPU（双方都爆显存后降速）、RAM OOM 重跑和 GT 统计重跑上。之后与 r4 用锁文件 `tmp/GPU_LOCK_r3` / `tmp/GPU_LOCK_r4` 协调 |

磁盘占用：见 §6.1（最后统计）。

### 6.1 磁盘占用和 R8 检查

| 目录 | 大小 |
|---|---|
| `envs/robo3r`（venv，含 torch cu126） | 5.3 GB |
| `third_party/Robo3R` | 2.5 MB |
| `data/robo3r/weights`（wQpos / woQpos / pi3） | 11 GB |
| `data/robo3r/test/*/*.tar.gz`（原始压缩包，可删） | 2 × 3.3 GB |
| `data/robo3r/test/*/*`（解压后 2 × 1000 场景） | 约 7.4 GB（实测 `data/robo3r/test` 共 14 GB，减去两个 tar.gz） |
| `data/robo3r/preds` | 166 MB |
| `experiments/E05_robo3r_thin` | 205 MB（大部分是 `raw/*_thinpix.npz`） |
| `experiments/E05_robo3r_thin` | 0.1 MB |
| **合计** | **约 31 GB**（删除 tar.gz 后约 24 GB） |

pip 缓存和临时文件都放在项目里的 `.cache/pip` 和 `tmp/`。HF 下载在 WSL 里用 `envs/wsl_env.sh`（HF_HOME 指向项目内）。

**R8：** 开工前（10:48）和收尾时（14:11）都记录了项目外各目录的大小（KB）：[r8_before_kb.txt](r8_before_kb.txt)、[r8_after_kb.txt](r8_after_kb.txt)。

| 位置 | 前 | 后 |
|---|---|---|
| `%LOCALAPPDATA%\pip` | 9 144 KB | 9 144 KB |
| `%USERPROFILE%\.cache`（总计；torch 254 396、huggingface 67、codex-runtimes 1 884 724 等，各子目录也逐项相同） | 2 139 532 KB | 2 139 532 KB |
| WSL `/home/cooper/.cache` | 1 716 248 KB | 1 716 248 KB |
| WSL `/home/cooper/.local` | 757 392 KB | 757 392 KB |

→ **全部逐字节一致，没有往项目外写东西。**

---

## 7. 局限

- 这仍然是 Robo3R 的**主场**（同一生成器、同一台机器人），没有测泛化，也没有测透明物体（数据里没有材质标签）。
- "细"由我们自己的规则定义：局部厚度、深度跳变切分、遮挡判据。阈值（2 cm 背景间隙、1 cm 遮挡间隙、21 px 背景窗口）是人为选的。free 判据偏保守，会把物体自己较近部分旁边的收尖也排除掉。
- 指标沿用论文的单一全局尺度对齐。"扣物体偏移"只扣了深度方向的平移。
- 只评了单目。双目（论文 0.005）没跑。
- 子集：wQpos 每个 split 150/1000 场景、2/10 个时刻；π3 和 woQpos 各 75 场景。全局误差在两个 split 上几乎相同（notgrip 6.34 / grip 6.19 mm），分层表是两个 split 合并的结果；各 split 的逐层数字可以从 `raw/robo3r_wq__{notgrip,grip}_strata.csv` 重算。
- 数据下载后的 tar.gz（2 × 3.5 GB）还留在 `data/robo3r/test/*/`，可以删，以后要再解压时重新下载即可。

## 8. 文件

- 代码：`experiments/E05_robo3r_thin/{common,thin_labels,run_eval,gt_census,classwise_check,posthoc_offtable,aggregate,viz_cases}.py`，`run_all.sh`，`gpu_run.sh`，`download.sh`
- 原始结果：`raw/*_images.csv`（逐图）、`raw/*_strata.csv`（逐图逐层的累加量）、`raw/*_thinpix.npz`（每个查询像素的记录）、`raw/*_timing.txt`、`raw/gt_census.csv`、`raw/classwise_*.csv`
- 预测深度（只存了有细像素的图，float16）：`data/robo3r/preds/robo3r_wq__{notgrip,grip}/`
- 日志：`runs/E05_robo3r_thin/logs/r3_*.log`
