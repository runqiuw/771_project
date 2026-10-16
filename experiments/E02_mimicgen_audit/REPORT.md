# P2 点云审计（MimicGen Threading / Square，不训练）

2026-10-15 · 执行会话 S2 · 代码：`experiments/E02_mimicgen_audit/` · 数据：`data/p2_clouds/`（96 个 npz，33 MB）· 原始表格：`experiments/E02_mimicgen_audit/counts_*.csv`、`experiments/E02_mimicgen_audit/tables.md`

## 0. 结论先行

1. **Adapt3R 默认管线里，Threading 的关键几何在插入阶段几乎是 0 个点。** 默认配置下实际进入编码器的点云，是 128×128 渲染图被最近邻缩到 32×32 的网格（每台相机 1024 点，两台共 2048 点）。在这个网格上，对准（align）和插入（insert）阶段平均：针 3–3.6 点，针尖 0 点，环沿 1.4–1.8 点。再经过默认的手坐标系裁剪，剩下针 0.2–0.4 点、针尖 0 点、环沿 0–0.4 点（5 条示范的均值，见 §3.3）。
2. **主要元凶是默认开启的"手坐标系裁剪"**（`do_hand_crop: true`），它只保留手坐标系 z>0 的半空间，也就是夹爪"前方/下方"。夹住针柄以后，针和环正好和末端原点同高，甚至高出 1–2 cm（手坐标系 z 的中位数为 −0.015 到 −0.019 m），于是大部分被裁掉。在 128 全分辨率下，对准阶段 agentview 上针的点数从 52 降到 5.2，插入阶段从 58.8 降到 3.8；环沿从 25.2 降到 2.2。
3. **腕部相机在 Threading 里从头到尾看不到针杆**：所有阶段、所有分辨率都是 0 点，画面被针柄占满（对准和插入阶段 128 分辨率下有 1060 个像素在针柄上）。所以"腕部相机看到场景相机看不到的表面"这一点在 Threading 上不成立；在 Square 上成立（对准阶段腕部相机看到螺母沿 1063 点，agentview 只看到 258 点；128 分辨率）。
4. **这直接解释了"Adapt3R 对 p=128..1024 不敏感"**：默认的 2048 点网格裁剪后剩约 1500 点，其中约 1500 点是桌面和背景，关键几何只有 0–1 个点。不管 FPS 采 128 还是 1024 个点，关键几何都分不到点。瓶颈在采样之前（网格分辨率 + 手坐标系裁剪 + 腕部遮挡），不在采样预算本身。这对 P4 的设计是硬约束（见 §5）。
5. 其他精度损失：深度以 uint16 毫米存储（量化 1 mm），反投影在 fp16 下完成，误差中位数 0.35 mm、最大约 1 mm（§3.4）。

## 1. 做了什么

- 环境：WSL2 Ubuntu 24.04 + uv，Adapt3R `9563f06`（2025-07-18），LIBERO 和 MimicGen 作为兄弟目录放在 `third_party/`。渲染器：`MUJOCO_GL=glx`（WSLg + Mesa llvmpipe 软件渲染），详见 P3 报告 §1。
- 从原始 MimicGen hdf5（`data/mimicgen/core/{threading,square}_d1.hdf5`）读出 sim state，逐帧恢复后渲染。不依赖处理后的数据。
- 示范：Threading demo 0–4，Square demo 0–2。每条示范按几何量自动挑 3 个时刻（`audit.py:pick_phases`）：
  - **reach**：物体刚被抬起（高度比初始高 2 cm）那一刻的一半；
  - **align**：抬起之后、到达最近点之前，物体到目标距离最后一次大于 6 cm 的时刻；
  - **insert**：针尖到环中心（Square：螺母中心到 peg1）距离最小的时刻（Threading 的最小距离为 0.2–5.6 mm）。
- 每台相机（agentview、robot0_eye_in_hand）× 分辨率 84/128/256（128 就是 Adapt3R 默认值）渲染 RGB、深度和 geom 分割，按 Adapt3R/robomimic 的相同 K 和外参约定反投影到世界坐标系。
- 另外严格复现 Adapt3R 编码器的实际输入（`stage=adapt3r_grid32`）：uint16 毫米深度 → 在 128 图上取步长 4 的最近邻网格（等价于 `F.interpolate(..., (32,32), mode="nearest")`）→ fp16 反投影 → 世界盒裁剪 + 手坐标系裁剪。再加一个参考：裁剪后的点云上做均匀 xyz-FPS 512。
- 核查：反投影出来的针点质心和 MuJoCo 中针 geom 的位置相差 1–3 mm（只看得到可见表面，所以有偏差），分割图见 `debug_threading_d0.png`、`debug_square_d0.png`。

### 关键几何的定义（P1 和 P2 共用）

| 任务 | 部件（part_names） | 来源 | critical |
|---|---|---|---|
| Threading | needle | `needle_obj_needle*` geom，box 半尺寸 0.005×0.06×0.005，即 1 cm × 12 cm × 1 cm（`mimicgen/models/robosuite/objects/composite/needle.py`） | 是 |
| | needle_tip | needle 中离针柄较远那一端的 2 cm（几何计算，`audit.py:needle_tip_mask`） | 是 |
| | needle_handle | `needle_obj_handle*`，2 cm 立方体针柄 | 否 |
| | ring_rim | `tripod_obj_ring_0..19`：20 个 4 mm 方块围成的方环，孔 16 mm × 16 mm，厚 1 cm（`ring_tripod.py:76-115`） | 是 |
| | tripod | 其余三脚架 geom | 否 |
| Square | nut_rim | `SquareNut_g0..g3`（围成方孔的四条边） | 是 |
| | nut_handle | `SquareNut_g4` | 否 |
| | peg_square / peg_round | body `peg1` / `peg2` 的 geom（这些 geom 没有名字，按 body 归类） | peg_square 是 |

part_id：0 = 背景/桌面/地面/墙，1 = 机器人（`robot0_*`、`gripper0_*`、`mount0_*`），2 及以上见上表。

## 2. 代码阅读记录（R9，行号以 `third_party/Adapt3R` 的 `9563f06` 为准）

**融合点云在哪里生成**
- 每台相机单独反投影：`adapt3r/algos/encoders/point_cloud_base.py:187-211`（`_build_point_cloud`）→ `adapt3r/utils/point_cloud_utils.py:65-83`（`lift_point_cloud_batch`）→ `:28-62`（`depth2fgpcd_batch`）。**注意 `:35` 用 `torch.float16` 分配点云，`:90` 把外参也转成 fp16**，所以世界坐标是在 fp16 精度下算出来的。
- 深度在数据里是 uint16 毫米：处理脚本 `scripts/process_mimicgen.py:108-111`；评估时 `adapt3r/envs/mimicgen/wrappers.py:311`；训练时在 `adapt3r/algos/base.py:121-123` 除以 1000。
- **分辨率被降到特征图大小**：`adapt3r/algos/encoders/adapt3r.py:197-200` 把 xyz 图用 `F.interpolate(..., mode="nearest")` 缩到 CLIP 特征图大小。CLIP RN50 只跑到 layer1（`adapt3r/algos/encoders/clip.py:26-34`，stem 步长 2 + avgpool 步长 2），所以 128 输入对应 32×32。两台相机在 `adapt3r.py:203-211` 拼成 `(ncam·h·w)=2048` 个点。

**裁剪和末端坐标系过滤在哪里**
- `point_cloud_base.py:133-173`（`_crop_point_cloud`）。MimicGen 的世界盒是 `((-1,-1,0),(1,1,2))`（`:51-53`）。手坐标系盒是 `((-1,-1,0),(1,1,1))`（`:60`），即只保留手坐标系 z∈(0,1)；在 `:158-169` 用最后一帧的 `hand_mat_inv` 变换后再裁剪。判定函数是 `point_cloud_utils.py:152-161`。
- 被裁掉的点**不会被删除**：`adapt3r.py:213-218` 把它们的 xyz、rgb 和特征乘 0，然后把 mask 传给注意力提取器（`adapt3r.py:241-244`）。之后在 `adapt3r.py:220-221` 把所有点变换到手坐标系（`hand_frame: true`）。
- `hand_mat` 来自 body `gripper0_eef` 的位姿（`process_mimicgen.py:121-128`、`wrappers.py:319-327`）。实测这个 body 的 z 轴朝下（世界坐标系 z 分量 ≈ −0.997），所以"z>0"表示夹爪原点**下方**的半空间。

**下采样在哪里，配置项叫什么**
- `point_cloud_base.py:68-131`（`_downsample_point_cloud`），在裁剪之后调用（`adapt3r.py:223`）。
- 点数 p：`algo.encoder.num_points`（`config/algo/encoder/adapt3r.yaml:20`，默认 512）。
- 位置 FPS 还是特征 FPS：`algo.encoder.downsample_mode`（`adapt3r.yaml:29`，默认 `feat`）。取值有 `pos`，即在 xyz 上做 dgl FPS（`:87-90`）；`feat`，即在 `rgb_features[..., :30]`（FPN 特征的前 30 维）上做 FPS（`:92-98`）；`none`，不下采样（`:69-71`）。起始点都是下标 0。
- 由于裁掉的点被置零后还留在候选集里，它们在 xyz 和特征空间里都塌缩成同一个点，FPS 最多选中其中 1 个。所以实际上 FPS 是在"保留点 + 1 个哑点"上做的。
- 推论：默认管线最多只有 2048 个候选点。`num_points=2048` 等于不下采样，再大就超过候选数。

**`encoder=dp3` 的裁剪和采样**
- `adapt3r/algos/encoders/dp3.py:34-81` + `config/algo/encoder/dp3.yaml`：**不做**手坐标系裁剪（`dp3.yaml:23`），做世界盒裁剪（基类默认 `do_crop=True`），也**不**转到手坐标系。它用的是**全分辨率** 128×128×2 = 32768 个点，不降到特征图（`dp3.py:47`）。`downsample_mode` 没有设，用基类默认的 `pos`（`point_cloud_base.py:23`），即 xyz-FPS 到 `num_points=512`（`dp3.yaml:19`）。只用 xyz（`do_rgb: false`），提取器是 `MaxExtractor`（PointNet 加 max-pool）。

**相机、分辨率、标定**
- 相机：`agentview` 和 `robot0_eye_in_hand`（`config/task/mimicgen.yaml:25-42`，`scripts/process_mimicgen.py:287-291` 的默认值）。
- 分辨率：128×128（`mimicgen.yaml:11-12`，`process_mimicgen.py:293-304`）。
- 标定：来自仿真真值，不是估计出来的。内参用 MuJoCo 的 `cam_fovy` 计算，主点在图像中心（robomimic `envs/env_robosuite.py:301-305`）；外参由 `cam_xpos/cam_xmat` 乘以轴向修正得到（`env_robosuite.py:320-330`）。两者每个时刻都写进数据集（`process_mimicgen.py:113-118`）。
- 实测：agentview fovy 45°，128 下 fx = 154.5，位置 (0.5, 0, 1.35) 固定，深度范围 0.41–2.71 m；腕部相机 fovy 75°，fx = 83.4，跟着手移动，深度范围 0.04–1.28 m。

## 3. 数字（均值，Threading 5 条示范 / Square 3 条示范；完整表格见 `tables.md`）

### 3.1 原始点数（全分辨率像素），agentview / 腕部相机

| Threading | 分辨率 | 针 | 针尖 | 环沿 | 针柄 |
|---|---|---|---|---|---|
| reach | 84 / 128 / 256 | 20.8 / 47.4 / 197 · 腕 0 | 1.0 / 2.2 / 5.2 · 腕 0 | 15 / 36 / 139 · 腕 0 | 37 / 86 / 341 · 腕 144 / 336 / 1335 |
| align | 84 / 128 / 256 | 22.6 / 52.0 / 216 · 腕 0 | 1.4 / 3.2 / 10.8 · 腕 0 | 14 / 34 / 129 · 腕 0 | 29 / 68 / 268 · 腕 457 / 1064 / 4292 |
| insert | 84 / 128 / 256 | 25.6 / 58.8 / 255 · 腕 0 | 0.2 / 1.0 / 3.2 · 腕 0 | 11 / 25 / 99 · 腕 0 | 19 / 46 / 181 · 腕 453 / 1059 / 4299 |

每台相机的总点数：84 → 7056，128 → 16384，256 → 65536。针在 agentview 里约占 0.3% 的像素，点数大致随分辨率平方增长（128→256 是 ×4.2），符合"面状结构 ∝ w²"。针尖插入时被环和针柄遮挡，只剩 0.2–3 个点。

| Square（128） | 螺母沿 agentview / 腕 | 方 peg agentview / 腕 |
|---|---|---|
| reach | 105 / 607 | 283 / 0 |
| align | 258 / 1063 | 140 / 477 |
| insert | 233 / 258 | 164 / 481 |

### 3.2 Adapt3R 默认裁剪（世界盒 + 手坐标系）后剩下多少（全分辨率，agentview）

| Threading，128 | 针 | 针尖 | 环沿 |
|---|---|---|---|
| reach | 47.4 → 47.4 | 2.2 → 2.2 | 36 → **2.6** |
| align | 52.0 → **5.2** | 3.2 → **0.6** | 33.6 → 11.6 |
| insert | 58.8 → **3.8** | 1.0 → **0.6** | 25.2 → **2.2** |

在 256 下比例相同：插入阶段针 255 → 16.4，环沿 99 → 2.8。reach 阶段夹爪还在针上方，环比夹爪高，所以环被裁掉。Square 受影响小得多：插入阶段 agentview 上螺母沿 233 → 192，peg 164 → 80。

### 3.3 Adapt3R 实际输入：每台相机 32×32 网格（n = 裁剪前 → 裁剪后）

| Threading | 针 agentview | 针尖 | 环沿 | 针柄 腕部 | 机器人（两台合计，裁剪后） |
|---|---|---|---|---|---|
| reach | 3.2 → 3.2 | 0.6 → 0.6 | 2.0 → 0 | 20.4 → 20.4 | 62 |
| align | 3.0 → 0.2 | 0 → 0 | 1.8 → 0.4 | 62 → 3.2 | 29 |
| insert | 3.6 → 0.4 | 0 → 0 | 1.4 → 0 | 61.6 → 3.2 | 38 |

两台相机合计，裁剪后约 1500 个有效点，其中背景（桌面、地面）约 1500、三脚架约 30。再做均匀 xyz-FPS 512：背景约 460，关键几何 0–2.4 个（reach 阶段针 2.4、针尖 0.4；align 和 insert 阶段 0–0.4）。Square 的同一网格：螺母沿裁剪后 agentview 6.7–12.7、腕部 15–56；方 peg 每台相机约 5；FPS 512 之后螺母沿 4–6.3，peg 3.3–4。

### 3.4 精度
- uint16 毫米深度，量化步长 1 mm。
- fp16 反投影误差（相对 fp32）：Threading 每帧中位数的中位数为 0.348 mm，最大 0.993 mm；Square 为 0.381 / 0.963 mm。所以 Adapt3R 的点云自带约 0.3–1 mm 的坐标噪声，和针的 10 mm 粗细、环孔 16 mm 相比不算大，但对亚毫米精度的说法要注意。

## 4. 导出（`data/p2_clouds/`，§6 schema）

- `{task}_d{demo}_t{t}_{phase}_r{84|128|256}.npz`：两台相机全部有效像素，不裁剪（`meta.cropped=false`），世界坐标系，float 深度，带 rgb。
- `{task}_d{demo}_t{t}_{phase}_adapt3r.npz`：Adapt3R 实际输入（32×32 网格 + uint16 深度 + fp16 + 两种裁剪，`meta.cropped=true`），约 1500 点，不带 rgb（rgb 在 schema 里是可选项）。
- 键名、类型都按 §6：`points` float32 (M,3)，`cam_id` int8，`cam_names`，`ee_pos`（`gripper0_eef` 的世界坐标），`part_id` int16，`part_names`，`critical` bool，`meta` json（任务、示范、时刻、阶段、分辨率、是否裁剪、深度类型、critical 定义）。
- 给 S1 的交接说明已放在共享笔记目录：`S2_p2_clouds_handover.md`。

## 5. 对后续的含义（给主会话和 RW）

- **P4 如果在 Adapt3R 默认管线里扫 N=128/512/2048，很可能什么也测不出来**：每个 N 下关键几何的点数都是约 0，而且 2048 就是全部候选点。要让"点预算"成为可测的变量，至少要满足其中一条：(a) 关掉手坐标系裁剪（`algo.encoder.do_hand_crop=false`）；(b) 用 `encoder=dp3` 这类全分辨率点云（32768 个候选点）；(c) 提高渲染分辨率，或把特征图和 xyz 解耦。这些都只改配置或做小改动，但会偏离"Adapt3R 默认"，需要主会话决定。
- 腕部相机在 Threading 上被针柄挡住，所以"按相机分配名额"在 Threading 上意义不大，在 Square 上有意义。
- 我没有做的：没有用 CLIP+FPN 特征去复现 `feat` 模式的 FPS（FPN 是要训练的，未训练时的特征没有参考价值），只给了 xyz-FPS 512 作为参考；只测了 Threading 和 Square 的 d1，没有做 Coffee。

## 6. 耗时和磁盘

- 每条 Threading 示范的审计约 3 分钟（3 个时刻 × 3 种分辨率 × 2 台相机，llvmpipe 渲染），Square 约 2 分钟；8 条示范合计约 25 分钟。
- 磁盘：`data/p2_clouds/` 33 MB，`experiments/E02_mimicgen_audit/` 约 1 MB。整体磁盘占用和 R8 检查见 `experiments/E03_train_cost/REPORT.md` §6（两份报告共用同一个环境）。

## 7. 复现

```bash
source "/mnt/d/scripts/771 project/envs/wsl_env.sh"
MUJOCO_GL=glx bash "$PROJ/experiments/E02_mimicgen_audit/run.sh" "$PROJ/experiments/E02_mimicgen_audit/audit.py" --task threading --demos 0 1 2 3 4
MUJOCO_GL=glx bash "$PROJ/experiments/E02_mimicgen_audit/run.sh" "$PROJ/experiments/E02_mimicgen_audit/audit.py" --task square --demos 0 1 2
"$PROJ/third_party/Adapt3R/.venv/bin/python" "$PROJ/experiments/E02_mimicgen_audit/summarize.py" "$PROJ/experiments/E02_mimicgen_audit"
```
核查脚本：`experiments/E02_mimicgen_audit/check_frames.py <task> <demo> <t...>`（输出手坐标系 z 分布、质心和调试图）。
