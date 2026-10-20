# P1 合成场景采样研究：报告（S1）

2026-10-15 · 执行会话 S1 · 按 [PRELIM_PLAN.md](../../docs/experiments/PRELIM_PLAN.md) §5 S1
所有数字的完整表格见 [tables.md](tables.md)（由 `experiments/E01_synthetic_sampling/analyze.py` 自动生成）。

## 1. 做了什么

| 产出 | 位置 |
|---|---|
| 采样器包（纯 numpy 核心；kNN 线性度和距离度量用 scipy `cKDTree`，没装 scipy 时距离会退回 numpy） | `src/lodsampling/`（`fps.py` `samplers.py` `weights.py` `metrics.py` `io.py` `eval_npz.py`） |
| 单元测试，**39 个全部通过**（3.8 s） | `tests/`（平面 + 盒子 + 细曲线 + 夹爪自身点的合成场景） |
| 光线投射合成场景、扫描、w²/w 验证、汇总作图 | `experiments/E01_synthetic_sampling/`（`scene.py` `sweep.py` `weight_scaling.py` `analyze.py`），点云按 §6 schema 存在 `clouds/`（32 个 npz） |
| 结果 | `experiments/E01_synthetic_sampling/`：`sweep.csv`（1600 行）、`eps_sweep.csv`、`sensor_raw.csv`、`weight_scaling*.csv`、`cli_synthetic.csv`、`tables.md`、4 张 png |
| Windows venv | `envs/win-p1/venv`（numpy 2.5.4、scipy 1.18.1、matplotlib 3.11.2、pytest 9.1.1）；环境脚本 `envs/win-p1/env.sh` / `env.ps1` 把 pip、matplotlib、TEMP/TMP、pycache、pytest 临时目录都指向 `envs/win-p1/cache/` |

复现（Git Bash，项目根目录）：
```bash
source envs/win-p1/env.sh
"$PY" -m pytest tests -q -p no:cacheprovider --basetemp="$P1ENV/cache/pytest"
"$PY" experiments/E01_synthetic_sampling/sweep.py --seeds 8 --workers 8     # 约 100 s
"$PY" experiments/E01_synthetic_sampling/weight_scaling.py                   # 约 16 s
"$PY" experiments/E01_synthetic_sampling/analyze.py
```

### 1.1 采样器接口（HANDOFF §9.3）
`sampler(points[M,3+C], cam_id[M], ee_pos[3], seg_mask[M] 或 None, N, **kw) -> idx[N]`（int64）。所有采样器都接受 `seed`（确定性）、`valid`（可选点的 mask）和 `crop`（工作空间盒）三个参数。可选点少于 N 时，用已选点重复补足 N。也可以按名字调用：`lodsampling.sample(name, ...)`，注册表在 `SAMPLERS`。

| 名字 | 做法 |
|---|---|
| `fps_features` | 通用 FPS：距离按 `features`（M,D）算，或者按 `points[:, cols]` 算，可以给每列加缩放。以后接 Adapt3R 的特征 FPS 时直接传特征 |
| `fps_xyz` | 均匀 xyz FPS，可选 crop |
| `random` | 均匀随机 |
| `voxel_random` | iDP3 式：先体素下采样（每个体素随机留一个点），再均匀随机取 N 个 |
| `camera_quota` | 每台相机按名额做 FPS（默认平分），名额用不完时，剩下的用全局 FPS 补 |
| `global_plus_gripper` | 末端半径 `radius` 球内（用 `self_mask` 排除夹爪自身点）分 `frac_local`·N 个点，其余用全局 FPS 补（以已选点为种子） |
| `mask_fps` | `seg_mask` 内 FPS 取 (1−`frac_global`)·N 个点，再加少量全局点 |
| `weighted_fps_max` | proposal 原版：w = max(w_ee, w_thin, w_task)，下限 ε；扭曲距离 ½(w_i+w_j)‖·‖。可以用 `weights` 直接覆盖 |
| `weighted_fps_hier` | 分层预算：物体层 40%（mask 内按 w = 1 + β·线性度做加权 FPS，β=3）→ 夹爪层 20%（球内 FPS，排除自身点）→ 全局层其余。某层不够用的预算归全局层 |
| `oracle_critical` | 特权 oracle：关键 mask 上 FPS 取 `frac_critical`·N 个点（默认 0.5），其余全局 FPS |

FPS 的实现：每次迭代 O(M) 向量化，已选集合可以作为初始种子（`init_idx`）。M≈47k、N=1024 时，xyz FPS 约 0.36 s，加权 FPS 约 0.44 s（单线程，见 tables.md 的 composition 表）。

### 1.2 合成场景（`experiments/E01_synthetic_sampling/scene.py`）
- 桌面 0.8×0.6 m，一个盒子（10×8×10 cm），两根同直径的细圆柱（直径 1/2/5/10 mm，长 10–20 cm）：一根平躺在桌面上，一根悬空倾斜 20–60°（类似被拿着的针）。另有两根夹爪手指（r = 8 mm 的圆柱，part_id = 1）。
- 两台针孔相机，**每个像素中心投一条光线，取第一个交点，不做抗锯齿**（相当于光栅化的深度缓冲）。所以点密度来自投影几何，细结构可能落在两条光线之间（传感损失）。
  - 场景相机：距工作区中心 0.6–1.0 m，仰角 30–60°，FOV 45°，默认 224×224；
  - 腕部相机：距悬空圆柱上端 0.10–0.30 m，FOV 75°，默认 128×128。末端位置放在腕部相机前方 6 cm，手指在它两侧，会出现在腕部视野里，成为夹爪自身点。
- 关键几何 = 两根圆柱（part 3、4）；`seg_mask` = part ≥ 2（盒子 + 圆柱）。每种直径 8 个随机场景（相机位姿、圆柱位姿都随机），M ≈ 35k–50k（平均 46.7k）。
- 指标（r = 5 mm）：
  - `on_target_count/frac`：到圆柱表面**解析距离** ≤ r 的采样点，包括桌面上贴着圆柱的点；
  - `on_critical_unique`：本身就是圆柱点的采样数；
  - `cov_vis`：可见的原始关键点里，r 内有采样点的比例。**只反映采样损失**；
  - `cov_gt`：圆柱侧面的稠密 GT 采样（0.5 mm 间距）里被覆盖的比例，**传感损失和采样损失都算在内**；`cov_gt_ceiling` 是保留全部原始点时的上限。

## 2. 结果

### 2.1 传感侧：原始点云里关键结构有多少点（默认分辨率，8 个场景平均）
| 直径 | 原始关键点（场景 / 腕部） | 占 M 的比例 | cov_gt 上限 |
|---|---|---|---|
| 1 mm | 54（38 / 15） | 0.12% | 0.96 |
| 2 mm | 104（75 / 28） | 0.22% | 1.00 |
| 5 mm | 262（190 / 72） | 0.56% | 1.00 |
| 10 mm | 536（385 / 151） | 1.15% | 0.79（粗圆柱下侧看不到） |

原始点数和直径大致成正比，和分辨率大致成平方关系。以 1 mm 为例：场景相机 84/128/224/320 px 时分别是 5/11/38/76 个点，腕部相机 84/128/224 px 时是 6/15/44 个（`sensor_raw.csv`）。按 Adapt3R/robomimic 常用的 84–128 px，1 mm 结构在原始点云里只有 10–25 个点。

### 2.2 均匀 FPS（`fps_xyz`，不裁剪）给细结构多少点
r = 5 mm 内的采样数 / `cov_vis`，8 个场景平均：

| 直径 | N=128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| 1 mm | 2.8 / 0.09 | 3.8 / 0.12 | 5.8 / 0.18 | 8.9 / 0.27 | 16.4 / 0.44 |
| 2 mm | 2.8 / 0.08 | 4.0 / 0.12 | 6.1 / 0.17 | 10.0 / 0.26 | 19.2 / 0.46 |
| 5 mm | 2.9 / 0.08 | 4.1 / 0.11 | 7.0 / 0.18 | 11.8 / 0.26 | 22.5 / 0.48 |
| 10 mm | 3.0 / 0.05 | 4.1 / 0.07 | 8.5 / 0.14 | 14.5 / 0.21 | 30.5 / 0.35 |

- 命中的比例始终只有 **1–2%**，基本等于关键结构在可见几何中的面积和长度占比。
- **FPS 下的点数几乎不随直径变化**：N=128 时，1 mm 和 10 mm 都是约 3 个点。FPS 按几何范围（这里是长度）分配点，和原始点密度无关，所以细结构在 FPS 下吃亏的原因是"短而细的东西在整体几何里占比小"，而不是"原始点少"。随机采样和体素采样不一样，它们跟着原始点数走：1 mm、N=1024 时只有 0.9 / 2.8 个点真正落在圆柱上（`on_critical_unique`），比 FPS 的 6.6 还少。
- 把工作空间裁剪到 50×40 cm（`fps_xyz_crop`）大约给 1.7–2 倍的点（1 mm、N=1024 时 16.2 个，cov_vis 0.46）。

### 2.3 其他采样器的改变（1 mm，N=1024；其他直径的趋势相同，见 tables.md）
| 采样器 | r 内点数 | cov_vis | cov_gt | 备注 |
|---|---|---|---|---|
| fps_xyz | 8.9 | 0.27 | 0.24 | 基线 |
| random / voxel_random | 6.6 / 6.5 | 0.12 / 0.15 | 0.13 / 0.16 | 比 FPS 差 |
| camera_quota（50/50） | 13.8 | 0.38 | 0.33 | 腕部占比从 25% 提到 50%，只有约 1.5 倍提升 |
| global_plus_gripper | 9.5 | 0.28 | 0.25 | 末端离圆柱 4–24 cm，8 cm 球常常罩不到；收益依赖阶段 |
| weighted_fps_max（ε=0.05） | 23.6 | 0.79 | 0.71 | 约 2.7 倍；但 74% 的点仍在桌面上（见 2.4） |
| weighted_fps_hier | 33.2 | 0.94 | 0.83 | 约 3.7 倍；N=512 时 cov_vis 已经是 0.82 |
| mask_fps（10% 全局） | 37.9 | 1.00 | 0.88 | 需要 GT 分割（特权） |
| oracle_critical（50%） | 53.5（= 全部原始关键点） | 1.00 | 0.90 | N=128 就饱和 |

oracle 在 N≥128 时就把全部原始关键点取完了。所以对 1–2 mm 的结构，**上限由传感决定**（cov_gt 0.90–0.99），采样器只能决定离这个上限有多远。基线 FPS 要到 N≈2048 才能覆盖约 45%；mask、加权分层、oracle 在 N=256–512 就到 0.6–1.0。

### 2.4 加权 FPS 的已知问题，实测确认
1. **`max` 吞层次**：w_task 是二值的，盒子和圆柱的权重都是 1。没有 thin 项、ε=0.01 时，88% 的点给了盒子，圆柱只拿到 11%（`eps_sweep.csv`，thin=none）。
2. **ε 下限的作用被 kNN 线性度掩盖**：在投影生成的桌面上，网格是各向异性的（掠射角下行距大于列距），kNN-PCA 线性度的中位数约 0.3（10–90 分位 0.12–0.48），盒子约 0.33。所以桌面权重实际约 0.3，不是 ε。按 proposal 原样（thin=knn）跑，ε 从 0.01 到 0.2 结果**完全不变**（背景都是 76%）。真正的细圆柱线性度中位数只有 0.4–1.0，因为平躺圆柱的邻域里混进了桌面点。w_thin 区分细结构的能力很弱。
3. **去掉 thin 项以后，ε 就主导分配**：ε = 0.01/0.05/0.1/0.2/0.5 时，背景占比分别是 0.6–0.8% / 7% / 19–22% / 44–49% / 77–81%。按 w² 的预测（用均匀 FPS 的计数当面积）是 0.2% / 4% / 14% / 38% / 79%。趋势吻合，实测略高，主要是 w_ee 把末端附近的桌面点抬高了。**ε 必须作为超参数报告**（与 ANALYSIS §4.4 一致）。
4. **夹爪自身点**：`random` 有 3.4% 的点落在手指上（手指离腕部相机近，原始点密）；FPS 系列只有约 1%。用 `self_mask` 排除后，夹爪球和加权方法都不会把预算花在手指上（有单元测试）。

### 2.5 w² / w 关系（`weight_scaling.csv`、`weight_scaling_ramp.csv`、`weight_scaling.png`）
- 阶跃权重（一半 w=1，一半 w=k，k = 1.5–6）：面上拟合指数 **1.78–2.11**（多数 1.85–1.93），线上 **0.87–0.99**。
- 线性渐变权重：面上 **1.84–2.09**（k≥3 时 1.89–1.98），线上 **0.82–1.03**（k≥2 时 0.95–1.03）。
- 结论：**关系成立**（面上约 w²，线上约 w），整体略偏低 5–10%。原因是边界处用的是平均权重，加上离散网格。附带一点：加权 FPS 的起点取最大权重点，在一维线上结果和 seed 无关，所以渐变线的方差是 0。

### 2.6 CLI（给 S2 的真实点云用）
```bash
"$PY" -m lodsampling.eval_npz --in data/p2_clouds --out experiments/E02_mimicgen_audit/samplers.csv [--N 128,256,512,1024,2048] [--r 0.005] [--crop xmin,ymin,zmin,xmax,ymax,zmax] [--rgb] [--seeds 0,1,2]
```
- 读 §6 schema：`seg_mask` = part_id ≥ 2，`self_mask` = part_id == 1，`critical` 给 oracle 用。每个（文件 × 采样器 × N × seed）输出一行，包括 on_target_count/frac、n_unique_critical、coverage 和耗时。
- 关键几何用的是点云自己的 critical 点，所以**只测采样损失**。
- 在 32 个合成 npz 上跑过（`cli_synthetic.csv`，单线程 3 分 16 秒）。和扫描结果对比，coverage 与关键点数逐项一致。on-target 因为是对点集而不是解析表面算距离，会略低（例如 fps_xyz 在 N=2048 时 13 对 18）。
- 没用 WSL 测过；包只依赖 numpy 和 scipy，应该可以直接在 WSL 的 Python 里运行。

## 3. 问题和局限
- 场景是简化版：没有深度噪声和缺失（这些留给 S3/D），光线只穿过像素中心，圆柱一根悬空、一根平躺，夹爪是两根圆柱。末端和悬空圆柱的距离是随机的，所以 `global_plus_gripper` 的表现依赖阶段，本实验不能代表"插入阶段"。
- proposal 里 w_thin 的深度不连续项需要图像网格，接口里只有无序点云，所以**没有实现**。kNN 线性度的问题见 2.4。
- 圆柱的端盖算作关键几何，没有专门区分"针尖"。
- R9：本任务没有读或调用第三方代码（Adapt3R/DP3 的具体裁剪和采样位置由 S2 记录）。`fps_xyz_crop` 的裁剪盒是自己设的（±25×±20 cm），不是 Adapt3R 的值。

## 4. 耗时和磁盘
- 墙钟约 35 分钟（建环境 2 分钟、扫描 100 s、w² 验证 16 s、CLI 3 分钟，其余是编写代码）。
- 磁盘：`envs/win-p1` 357 MB（venv 加 pip 缓存），`experiments/E01_synthetic_sampling` 12 MB（主要是 clouds），`experiments/E01_synthetic_sampling` 1.1 MB，`lodsampling`+`tests` 约 50 KB。

## 5. R8 收尾检查（前：02:59，后：约 03:20）
| 位置 | 前 | 后 |
|---|---|---|
| `%LOCALAPPDATA%\pip` | 118 个文件，8,738,765 B | 相同 |
| `%USERPROFILE%\.cache` | 22,487 个文件，2,140,121,597 B | 相同 |
| `%USERPROFILE%\.matplotlib` | 2 个文件，309,640 B | 相同 |
| `%LOCALAPPDATA%\matplotlib` | 不存在 | 不存在 |
| WSL `/home/cooper/.cache` | 1,735,761,387 B | 相同 |
| WSL `/home/cooper/.local` | 762,689,332 B | 相同 |

S1 的所有 Python 进程都设了 TEMP/TMP/MPLCONFIGDIR/PIP_CACHE_DIR/PYTHONPYCACHEPREFIX，指向 `envs/win-p1/cache/`；pytest 用了 `-p no:cacheprovider --basetemp=envs/win-p1/cache/pytest`。系统 `%TEMP%` 里这段时间多了一个空目录 `.tmpTcdosT`（03:02），命名方式是 Rust tempfile 的风格（很可能是 S2 安装 uv 时留下的），另外还有两个 GUID 命名的 `.tmp` 文件，看起来是工具宿主写的。S1 没有在项目外写任何东西，也没有写自己目录以外的项目目录。

## 6. 结论（≤5 行）
1. 均匀 FPS 下，1/2/5/10 mm 结构在 N = 128→2048 时分别只得到约 3→16 / 3→19 / 3→23 / 3→31 个点（占 1–2%），coverage 约 0.08→0.45（10 mm 0.05→0.35）。点数几乎不随直径变化，随 N 大致线性增长。原始点云里 1 mm 结构只有约 54 个点（84–128 px 时 10–25 个），这是传感上限。
2. 同样的预算下，camera_quota 只提升约 1.5 倍，夹爪邻域约 1.1 倍（依赖阶段）；weighted_max 约 2.7 倍（N=1024 时 cov 0.79）；分层加权约 3.7 倍（cov 0.94）；mask_fps cov 1.0；oracle 在 N=128 就取完全部原始关键点。对 ≤2 mm 的结构，N≥256 以后**瓶颈变成传感**而不是采样。
3. w² / w 关系成立：拟合指数面上 1.8–2.1、线上 0.85–1.0。去掉 thin 项后，ε 主导背景占比（1%→80%），而且符合 w² 预测；但按 proposal 原样加上 kNN 线性度，桌面权重约 0.3，ε 失效，max 版本有 74% 的点仍在桌面。分层预算是更好的启发式基线。
