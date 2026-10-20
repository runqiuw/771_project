# 本机 preliminary study 计划（P1–P5）

> **类型：冻结**（2026-10-15 的计划原文）。实验现状与候选见 [README.md](README.md)。


> **2026-10-15 目录已重组**：本文是重组前写的历史计划，正文里的 `results/…`、`experiments/p?_…`、`lodsampling/`、`logs/` 是旧路径。新位置见 [../README.md](../../README.md) 和 [experiments.md](README.md)（旧→新映射：p1→E01，p2→E02，p3→E03，depth_probe→E04，r3→E05，r4→E06；大文件和日志在 `runs/`）。

2026-10-15 · 作者：主会话（给 RW 和执行会话看）· 背景：[ANALYSIS.md](../idea_exploration/history/ANALYSIS.md)、[LITERATURE.md](../idea_exploration/history/LITERATURE.md)、`C:\Users\user\Downloads\HANDOFF.md`（只读）

## 1. 目标

在这台笔记本上尽快回答三个问题，决定后面值不值得投入：
1. 均匀采样时，细结构到底分到多少点？（P1 用合成场景，P2 用 MimicGen 真实渲染）
2. 关键几何在原始点云里存在吗？腕部相机有没有看到场景相机看不到的表面？（P2）
3. 点数预算对策略成功率到底有没有影响？（P3 估成本 → P4 余量实验 → P5 推理时探针）

另外顺带做一个探针（D）：真实感深度模拟能不能在本机跑，以及细结构在里面会丢掉多少。这关系到"只做仿真"时怎么回应审稿人。

## 2. 本机条件（2026-10-15 实测）

| 项 | 值 |
|---|---|
| GPU | RTX 4060 Laptop，8 GB，驱动 591.86；WSL2 内可见 |
| CPU / 内存 | Ryzen 7 8845H 8 核 16 线程；23.3 GB，**WSL2 默认只分到 11 GB** |
| 磁盘 | D: 剩余 141.6 GB |
| WSL2 | Ubuntu 24.04，Python 3.12.3，git、gcc 都有；没有 uv |
| Windows | Python 3.13（已装 PyMuPDF 等）；没有 uv |
| 数据 | MimicGen core：threading_d1 1.89 GB，square_d1 1.66 GB，coffee_d1 1.99 GB（HF `amandlek/mimicgen_datasets`）；Adapt3R 没有公开权重，数据要自己处理（README 说要几小时） |

## 3. 硬性规则（所有执行会话都必须遵守）

**R1：所有写入都放在项目目录 `D:\scripts\771 project`（WSL 路径 `/mnt/d/scripts/771 project`）里面。** 模型权重、数据集、虚拟环境、各种缓存、日志、checkpoint、临时文件都算，不许落在项目目录外。

**R2：在 WSL 里，每个 shell 先 `source "$PROJ/envs/wsl_env.sh"`**（第一个用到 WSL 的会话负责创建这个文件，内容如下）。把 HOME 也指进项目，`~/.cache`、`~/.local` 以及 CLIP、uv、HF、torch、MuJoCo 的默认路径就都会落在项目里：
```bash
export PROJ="/mnt/d/scripts/771 project"
export HOME="$PROJ/.wslhome"            # 兜住所有写 ~ 的工具
export TMPDIR="$PROJ/tmp"
export XDG_CACHE_HOME="$PROJ/.cache" XDG_CONFIG_HOME="$PROJ/.wslhome/.config" XDG_DATA_HOME="$PROJ/.wslhome/.local/share"
export UV_CACHE_DIR="$PROJ/.cache/uv" UV_PYTHON_INSTALL_DIR="$PROJ/.cache/uv-python" UV_TOOL_DIR="$PROJ/.cache/uv-tools"
export PIP_CACHE_DIR="$PROJ/.cache/pip" HF_HOME="$PROJ/.cache/huggingface" TORCH_HOME="$PROJ/.cache/torch"
export MPLCONFIGDIR="$PROJ/.cache/matplotlib" CUDA_CACHE_PATH="$PROJ/.cache/nv"
export WANDB_MODE=offline WANDB_DIR="$PROJ/runs/_wandb"
export PATH="$PROJ/tools/bin:$PATH"
mkdir -p "$HOME" "$TMPDIR" "$PROJ/.cache" "$PROJ/tools/bin" "$PROJ/runs"
```
uv 用官方安装脚本装到 `$PROJ/tools/bin`（`UV_INSTALL_DIR="$PROJ/tools/bin" INSTALLER_NO_MODIFY_PATH=1`）。

**R3：在 Windows 里**，venv 建在 `$PROJ\envs\<名字>`，并设置 `PIP_CACHE_DIR`、`MPLCONFIGDIR`、`HF_HOME`、`TORCH_HOME`、`TEMP`/`TMP` 都指到项目里。

**R4：凡是会写到项目外的操作，先在会话里问 RW，得到同意再做。** 包括 `apt install` 这类系统包（例如 osmesa、EGL 库）、修改 `C:\Users\user\.wslconfig`（比如给 WSL 加内存）、创建项目外的软链或 junction。

**R5：路径里有空格（`771 project`）。** 所有路径都要加引号。如果某个第三方脚本确实因为空格出错，先报告给 RW，不要自己把东西搬到项目外。

**R6：算力。** 预计超过约 24 GPU 小时的任务要先问 RW（HANDOFF 的约定）。在本机上，任何单次预计超过约 8 小时的运行也要先报告。P4 在 RW 批准之前不准启动。

**R7：每个会话只写自己负责的目录**（见 §5），结果写到 `results/<任务>/REPORT.md`，内容包括：做了什么、数字、图的路径、遇到的问题、耗时、占用的磁盘。`RESULTS.md` 和 `DECISIONS.md` 只由主会话汇总，执行会话不要改。

**R8：收尾检查。** 结束前确认没有往项目外写东西，并把检查结果写进 REPORT：
- WSL 的真实 home（`/home/<user>`）下的 `.cache`、`.local` 大小前后对比；
- Windows 的 `%LOCALAPPDATA%\pip`、`%USERPROFILE%\.cache` 前后对比。

**R9：核实纪律。** 第三方代码的行为（比如它在哪里裁剪、在哪里下采样）要以读过的代码为准，在 REPORT 里注明文件和行号。

## 4. 目录约定

```
771 project/
  PRELIM_PLAN.md  ANALYSIS.md  LITERATURE.md  DECISIONS.md  RESULTS.md(主会话)
  lodsampling/          # S1：采样器包（纯 numpy，Windows 和 WSL 通用）
  tests/                # S1：pytest 单元测试
  experiments/E01_synthetic_sampling/ experiments/E02_mimicgen_audit/ experiments/E03_train_cost/ experiments/E04_stereo_depth_probe/
  experiments/E01_synthetic_sampling/ experiments/E02_mimicgen_audit/ experiments/E03_train_cost/ experiments/E04_stereo_depth_probe/
  third_party/          # S2：Adapt3R 及它要求的 LIBERO、MimicGen 兄弟目录
  data/mimicgen/        # S2：原始和处理后的 hdf5
  data/p2_clouds/       # S2：导出给采样器用的点云（schema 见 §6）
  envs/                 # 各会话的 venv、wsl_env.sh
  .wslhome/ .cache/ tmp/ tools/ logs/   # 缓存、临时文件、日志
```

## 5. 任务和会话分工

| 会话 | 任务 | 环境 | 负责写的目录 | 依赖 |
|---|---|---|---|---|
| **S1** | P1 合成场景采样研究 + `lodsampling` 包 + 单元测试 | Windows venv（纯 CPU） | `lodsampling/` `tests/` `experiments/E01_synthetic_sampling/` `experiments/E01_synthetic_sampling/` `envs/win-p1/` | 无 |
| **S2** | 搭环境（WSL2 + Adapt3R + MimicGen）→ P2 点云审计 → P3 训练成本标定，**之后停下来报告** | WSL2 + GPU | `third_party/` `data/` `experiments/E02_mimicgen_audit/` `experiments/E03_train_cost/` `experiments/E02_mimicgen_audit/` `experiments/E03_train_cost/` `envs/wsl_env.sh` `envs/adapt3r/`（如需要） `logs/` | 无 |
| **S3** | D：真实感深度探针（SAPIEN `StereoDepthSensor`） | WSL2 或 Windows，自选 | `envs/sapien/` `experiments/E04_stereo_depth_probe/` `experiments/E04_stereo_depth_probe/` | 无；`wsl_env.sh` 如果 S2 还没建好，就按 §3 R2 的内容自己 source 一份同样的环境变量 |
| 第二阶段 | P4 余量实验 → P5 推理时探针 | WSL2 + GPU | 待定 | 需要 S2 的 P3 结果和 RW 批准 |

### S1：P1 合成场景（大约半天到一天）
- **`lodsampling` 接口**（按 HANDOFF §9.3）：`sample(points[M,3+C], cam_id[M], ee_pos[3], seg_mask[M] 或 None, N, **kw) -> idx[N]`。
- **要实现的采样器：**
  - 通用 FPS：可以在 xyz 或任意特征上算距离，后面接 Adapt3R 的特征空间 FPS 时复用；
  - 均匀 xyz FPS，可选 crop box；
  - 随机采样；
  - voxel + 均匀（iDP3 式）；
  - 按相机分配名额；
  - 全局 + 夹爪邻域；
  - mask 内 FPS + 少量全局点；
  - 加权 FPS（proposal 的 `max` 版本，加一个分层预算版本）；
  - oracle 关键区域（输入关键区域 mask）。
- **合成场景：** 桌面 + 盒子 + 细圆柱（直径 1/2/5/10 mm，长 10–20 cm）。用针孔相机光线投射生成深度点云，分两台相机：远处场景相机约 0.6–1.0 m，近处腕部相机约 0.1–0.3 m。这样点密度来自真实的投影几何，而不是在表面上均匀撒点。分辨率做成参数。
- **指标：**
  - points-on-target：落在关键结构 r = 5 mm 以内的采样点比例和个数；
  - 覆盖率：关键结构表面点里，距最近采样点 < r 的比例。
- **扫描：** 各采样器 × N ∈ {128, 256, 512, 1024, 2048} × 直径。顺带用实验验证"平面上点密度约正比于 w²、细线上约正比于 w"这个关系。
- **产出：** pytest 全部通过；`experiments/E01_synthetic_sampling/` 下的 csv、图和 REPORT.md。

### S2：环境 + P2 + P3（1–3 天，可能被环境问题卡住）
1. **环境：** 按 R2 建好 `envs/wsl_env.sh`；把 pairlab/Adapt3R 克隆到 `third_party/`，按它的 README 准备兄弟目录 LIBERO 和 MimicGen；安装 uv 后 `uv sync`。
2. **渲染：** 设置 `MUJOCO_GL`，依次试 egl → glfw（WSLg）→ osmesa。osmesa 需要 apt，按 R4 先问。
3. **数据：** 用 `hf download ... --local-dir "$PROJ/data/mimicgen"` 下载 threading_d1；Square 视时间再下。跑 Adapt3R 的 `scripts/process_mimicgen.py`。全量太慢的话，先只处理一部分示范（例如 50–100 条），看脚本支不支持。
4. **读代码并记录（带文件和行号）：**
   - 融合点云在哪里生成；
   - 裁剪和末端坐标系过滤在哪里；
   - 下采样在哪里，`p` 和"位置 FPS 还是特征 FPS"的配置项叫什么；
   - `encoder=dp3` 用的是什么裁剪和采样；
   - 相机名称、渲染分辨率、标定从哪里来。
5. **P2 审计（不训练）：**
   - 在 Threading 里取几条示范 × 若干时刻，覆盖接近、对准、插入几个阶段；
   - 每台相机在分辨率 84/128/256（以及 Adapt3R 的默认值）下渲染深度和分割，反投影成点；
   - 关键几何：针（含针尖）、环孔；Square 的螺母孔沿和销；
   - 统计每台相机、每个关键部件的原始点数，以及 Adapt3R 默认裁剪之后剩下多少；
   - 按 §6 的 schema 导出 npz，留给 S1 的采样器离线使用。
6. **P3 成本标定：**
   - 用 Adapt3R 默认配置（adapt3r encoder + diffusion_policy head）在处理好的 Threading 上训练 1–2 个 epoch；
   - 记录：每个 epoch 的时间、显存峰值、数据加载是否是瓶颈、每次 rollout 的时间（跑 5 次）、checkpoint 大小；
   - 估算 P4 的成本：3 个 run（N = 128/512/2048），按完整 epoch 数算，以及缩减版（更少 epoch 或示范）。
7. **停下来**，写好 `experiments/E02_mimicgen_audit/REPORT.md` 和 `experiments/E03_train_cost/REPORT.md`，等主会话和 RW 决定 P4。

### S3：D 真实感深度探针（时间上限约 3 小时）
- 安装能用 `StereoDepthSensor` 的 SAPIEN 版本到 `envs/sapien/`。2.2 版文档写的 GPU 要求是 compute capability 6.0–8.6，而 RTX 4060 是 8.9，**先确认能不能跑**。同时查一下 ManiSkill3（SAPIEN 3）能不能用这个传感器。
- 能跑的话：搭一个场景，在 0.3 m 和 0.6 m 处放直径 1/2/5 mm 的细圆柱，对比理想深度和双目模拟深度下圆柱分到的像素或点数（缺失率），再加一个 D415 风格的参数。
- 不能跑的话：记录确切的报错，评估 CPU 版 `ActiveLightSensor` 的速度，并提出退路（在 MuJoCo 深度上加缺失和噪声模型）。
- 产出：`experiments/E04_stereo_depth_probe/REPORT.md`。

### 第二阶段（RW 批准后再做）
- **P4 余量实验：** Adapt3R 管线，均匀 xyz FPS，N ∈ {128, 512, 2048}，Threading，1 个 seed。如果 P3 显示太慢，就缩减 epoch 或示范数，或者转到 CHTC。
- **P5 推理时探针：** 不再训练，用 P4 的模型在测试时删除或扰动关键区域的点，或换成同样数量的非关键点，看动作分布和成功率的变化。

## 6. 接口：P2 导出给采样器的点云（`data/p2_clouds/*.npz`）

| 键 | 形状和类型 | 含义 |
|---|---|---|
| `points` | (M, 3) float32 | 世界坐标系 xyz，单位米 |
| `rgb` | (M, 3) uint8 | 颜色（可选） |
| `cam_id` | (M,) int8 | 相机编号；`cam_names` 给出名字 |
| `cam_names` | (K,) str | 例如 agentview、robot0_eye_in_hand |
| `ee_pos` | (3,) float32 | 末端位置（世界坐标系） |
| `part_id` | (M,) int16 | 0 = 背景或桌面，1 = 机器人，2 及以上是物体部件；`part_names` 给出名字 |
| `part_names` | (P,) str | 例如 needle、needle_tip、ring_hole |
| `critical` | (M,) bool | 关键几何（P1 和 P2 共用同一个定义） |
| `meta` | json 字符串 | 任务名、示范编号、时刻、阶段、渲染分辨率、是否裁剪 |

## 7. 本机明确不做的

- 完整的 E2 矩阵（8 个采样器 × 2 个任务 × 2 个预算 × 3 个 seed，每个配置 50 次 rollout）：本机算不完，需要 CHTC 或实验室 GPU。
- 需要重新生成示范的容差旋钮（E3）：工作量和算力都超出 preliminary 的范围，放到第二阶段以后。
- 真机：路线 A 只做仿真（DECISIONS.md）。
- 任何 VLA 或大模型微调。
