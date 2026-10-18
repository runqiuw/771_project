# P3 训练成本标定（Adapt3R 默认：adapt3r encoder + diffusion_policy head，Threading）

2026-10-15 · 执行会话 S2 · 代码：`experiments/E03_train_cost/` · 日志：`runs/E03_train_cost/logs/p3_*` · 按要求到此停止，**没有启动 P4**。

## 0. 结论先行

| 项 | 实测（100 条示范 = 22,046 个样本，batch 64，345 batch/epoch） |
|---|---|
| 每个 epoch 的时间 | 第 1 个 epoch 1.41 min（含预热），稳定后 **1.13 min**（0.197 s/batch，4.07–5 it/s） |
| 显存峰值 | **约 2.3 GB**（nvidia-smi 总占用 4575 MiB，其中桌面等基线 2239 MiB）；N=2048 时约 3.1 GB |
| 数据加载是不是瓶颈 | **不是**（在 100 条示范的规模下）：DataLoader 单独跑是 0.103 s/batch（4 个 worker），训练一步 0.197 s，GPU 忙时利用率约 79%。0 个 worker 时是 0.213 s/batch，那时就成瓶颈了。1000 条示范（约 34 GB，超过 WSL 的 11 GB 内存）的磁盘读取**没有实测**，见 §4 风险 |
| 每次 rollout 的时间 | **约 62 s**（5 次全部失败，都跑满 horizon=300 步，4.4–5.0 步/s）。成功的 rollout 会更短。evaluate.py 启动和加载模型另需约 2 min |
| checkpoint 大小 | **1.12 GB/个**（含冻结的 CLIP、优化器状态、EMA 等）。默认 `save_all_checkpoints: true` 加上 `save_interval: 10`，101 个 epoch 会存 11 个加 1 个 latest，约 13.4 GB/run |
| 启动开销 | 约 3.5 min/run（在 /mnt/d 上 import、建数据集、加载 CLIP） |
| 2 个 epoch 的效果 | 损失 0.502 → 0.143；5 次 rollout 成功率 0/5（预期之内） |

**P4 估算（3 个 run：均匀 xyz-FPS，N=128/512/2048，Threading，1 个 seed）**：
- **按完整设置**（1000 条示范，默认 101 个 epoch，即实际跑 102 个，加上训练中的评估）：约 **16 + 19 + 32 ≈ 67 GPU 小时**，外加最终评估。**超过 R6 的 24 GPU 小时门槛，N=2048 单个 run 也超过 8 小时**，所以本机不适合，应该去 CHTC。
- **缩减设置**：例如 100 条示范 × 101 个 epoch，训练中不做 rollout，最后做 50 次 rollout：约 **1.5 + 1.8 + 3.0 h 训练 + 3 × 0.8 h 评估 ≈ 8.7 h**（三个 run 依次跑，每个都不超过 8 h）。其他选项见 §3。
- **但 P2 的结果说明，在 Adapt3R 默认管线里扫 N 很可能测不到效果**（关键几何在每个 N 下都约为 0 点，N=2048 就是全部候选点）。建议先读 `experiments/E02_mimicgen_audit/REPORT.md` §5 再决定 P4 的配置。

## 1. 环境（做了什么、遇到的问题）

- `envs/wsl_env.sh` 按 R2 的内容原样创建；所有 WSL 命令都先 source 它。uv 0.13.1 用官方脚本装在 `tools/bin`。
- `third_party/Adapt3R`（commit `9563f06`），按 README 克隆了 `third_party/LIBERO` 和 `third_party/mimicgen` 并复制了 pyproject.toml，`uv sync` 用时 9 min。另外装了 `dgl` 2.4.0+cu124（README 第 4 步）和 LIBERO、mimicgen 的 editable 安装。torch 2.4.0+cu121，CUDA 可用。Python 3.10 由 uv 下载到 `.cache/uv-python`。
- **问题 1：mujoco 版本。** 仓库没有 uv.lock，`uv sync` 解析出 mujoco 3.16.0，robosuite 1.4.1 建环境时报 `AssertionError`（`binding_utils.py:521` 的 joint type 检查）。**处理：在 venv 里固定 `mujoco==2.3.7`**，之后一切正常。主会话如果要复现，需要把这一项写进安装步骤。
- **问题 2：渲染后端**（按 egl → glfw → osmesa 的顺序试）：
  - `MUJOCO_GL=egl`：直接用 NVIDIA 的 EGL 失败（`EGLError`）。
  - glfw（WSLg）：可以。但 robosuite 在 `MUJOCO_GL` 不是 `osmesa`/`glx` 时会强制改成 egl（`robosuite/utils/binding_utils.py:37-43`），所以要用 **`MUJOCO_GL=glx`**，它会走 GLFW 上下文。实际渲染器是 **Mesa llvmpipe（CPU 软件渲染）**。
  - 另一个可用方案：`MUJOCO_GL=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` 可以走 RTX 4060（D3D12），并且是无窗口的。但 Threading 场景下每次渲染 85 ms，比 llvmpipe 的 30 ms 还慢（瓶颈在 `mjr_readPixels`），所以没用。
  - osmesa：需要 apt 安装，按 R4 没有装，也不需要。
  - **没有做任何 apt、.wslconfig 改动或项目外的链接。**
- **问题 3：TMPDIR 在 /mnt/d 上导致 DataLoader 崩溃。** PyTorch 的 worker 把张量交给主进程时，要通过 multiprocessing 在 `$TMPDIR` 里建 AF_UNIX socket，而 drvfs 不支持，报 `OSError: [Errno 95] Operation not supported`。改用 `file_system` 共享策略也不行（`torch_shm_manager` 同样要建 socket）。**处理**：用 `experiments/E03_train_cost/launch.py` 启动 Adapt3R 的脚本，脚本本身不改。launch.py 把 multiprocessing 的 listener 地址换成 Linux 抽象 socket（以 `\0` 开头，不落文件系统），这样不往任何地方写文件，R1 和 R2 都不用改。
- 路径里的空格没有让任何第三方脚本出错。

## 2. 数据

- `hf download amandlek/mimicgen_datasets core/threading_d1.hdf5 --repo-type dataset --local-dir "$PROJ/data/mimicgen"`：1.89 GB，用时 50 s。时间够，所以把 square_d1（1.66 GB，37 s）也下载了，P2 用到了它。
- **处理（`scripts/process_mimicgen.py --depth`，原脚本不改）**：脚本只有 `--n`（前 n 条），不支持分片，单进程每步约 0.3 s，全量 223,115 步约 18 h。所以我写了 `experiments/E03_train_cost/make_shards.py`：用 h5py ExternalLink 把原始文件切成互不重叠的分片（不复制数据），然后 12 个进程并行跑原脚本（`process_parallel.sh`），最后用 `merge_shards.py` 合并。
  - 吞吐：llvmpipe 下 12 个进程合计约 19–24 步/s。慢在渲染：每步要渲染 4 次（`reset_to` 和 `step` 各取一次观测，每次两台相机）。
  - **只处理了前 100 条示范**（22,046 个样本），用时 19 min，得到 `data/mimicgen/core_depth_n100/threading_d1.hdf5`（3.4 GB，每条示范约 34 MB，不压缩）。这是 P3 的训练数据。
  - 全量 1000 条的估计：约 **3.2 h**（12 个进程，会占满 CPU），约 **34 GB**。没有跑，因为 P3 不需要，而且会和其他会话抢 CPU。需要时一条命令：
    `bash "$PROJ/experiments/E03_train_cost/process_parallel.sh" threading_d1 1000 12 1 thr1000`，然后合并到 `data/mimicgen/core_depth/`。
- 训练时的数据路径通过 `data_prefix="$PROJ/data" task.data_subfolder=core_depth_n100 task.demos_per_env=100` 指定，没有建软链。

## 3. 测量细节和 P4 估算

### 3.1 默认配置的 2 epoch 训练
命令（`experiments/E03_train_cost/train_p3.sh`，内部用 `launch.py scripts/train.py`）：
```
--config-name=train.yaml task=mimicgen task.task_name=threading_d1 algo=diffusion_policy algo/encoder=adapt3r
data_prefix=$PROJ/data output_prefix=$PROJ/experiments/E03_train_cost/runs training.n_epochs=1 logging.mode=disabled
rollout.enabled=false task.demos_per_env=100 task.data_subfolder=core_depth_n100
```
其余都是默认值：chunk_size 16，batch 64，num_workers 4，`num_points=512`，`downsample_mode=feat`，参数量 8911 万，其中可训练 5079 万。
- epoch 0：1.41 min，loss 0.502；epoch 1：1.13 min，loss 0.143；整个 run 354 s。
- GPU：busy 时平均利用率 79%，峰值 4575 MiB，空闲基线 2239 MiB。
- DataLoader 单独测（`dl_bench.py`，同样的配置）：4 个 worker 0.103 s/batch，0 个 worker 0.213 s/batch，第一个 batch 5.6 s。

### 3.2 P4 配置的速度（`sweep_N.sh`：`downsample_mode=pos`，每个 epoch 只跑 150 个 batch）

| N | 稳定 s/batch | it/s | 显存峰值（扣除基线） |
|---|---|---|---|
| 128 | 0.152 | 6.6 | 约 2.3 GB |
| 512 | 0.179 | 5.6 | 约 2.3 GB |
| 2048 | 0.310 | 3.2 | 约 3.1 GB |
| （默认 feat，512） | 0.197 | 5.1 | 约 2.3 GB |

顺带观察（还不是结论）：三个 N 在同样的 seed 下，前两个短 epoch 的训练 loss 在 5 位有效数字上都相同（0.36683/0.36686/0.36686 → 0.11269）。这说明在训练早期，点云 token 对损失几乎没有影响，和 P2 的发现一致。P4/P5 设计时值得先查一下。

### 3.3 rollout
`experiments/E03_train_cost/eval_p3.sh`（`scripts/evaluate.py`，`rollout.rollouts_per_env=5`）：5 次都失败，每次 59–67 s（300 步），总计 557 s，其中启动和加载模型约 2 min（模型实例化需要读取 CLIP 等）。显存峰值约 2.3 GB。

### 3.4 P4 估算

假设：1000 条示范 = 223,115 个样本 = 3486 batch/epoch。吞吐按 §3.2 线性外推。评估每次 rollout 按 50 s 算（成功的会更短，失败的是 62 s）。

| 设置 | N=128 | N=512 | N=2048 | 3 个 run 合计 |
|---|---|---|---|---|
| **完整**：1000 条示范，102 个 epoch，训练中每 10 个 epoch 做 10 次 rollout（默认） | 15.0 h + 1.4 h | 17.7 h + 1.4 h | 30.6 h + 1.4 h | **约 67 h**（另加最终评估） |
| 缩减 A：100 条示范 × 102 个 epoch，训练中不 rollout，最后 50 次 | 1.5 h + 0.8 h | 1.8 h + 0.8 h | 3.0 h + 0.8 h | **约 8.7 h** |
| 缩减 B：1000 条示范 × 20 个 epoch（约 7 万步），最后 50 次 | 2.9 h + 0.8 h | 3.5 h + 0.8 h | 6.0 h + 0.8 h | **约 15 h**（要先花 3.2 h 处理全量数据） |
| 缩减 C：200 条示范 × 50 个 epoch（约 3.4 万步），最后 50 次 | 1.5 h + 0.8 h | 1.7 h + 0.8 h | 3.0 h + 0.8 h | **约 8.6 h**（要先多处理 100 条，约 20 min） |

- 完整设置每个 run 都超过 8 h，合计超过 24 GPU 小时。按 R6 要先问 RW，建议放到 CHTC。
- 缩减设置的风险：示范或步数太少时 Threading 的成功率可能接近 0（地板效应，和 DP3 在这些任务上约 0% 的报告一致），这样 N 之间就比不出差别。建议先用缩减 A 的 N=512 单独跑一次，看成功率是否离开 0，再决定。
- 磁盘：建议 P4 加上 `training.save_all_checkpoints=false`，每个 run 约 2.2 GB；不加的话约 13.4 GB/run。
- 8 GB 显存同时跑两个 run 在显存上可行（2.3–3.1 GB/run），但 GPU 利用率已经有 60–80%，并行收益有限，而且会和其他会话的 GPU 使用冲突。

## 4. 风险和没有验证的地方

- **全量数据的 I/O**：34 GB 的 hdf5 放在 /mnt/d（9P/drvfs），WSL 只有 11 GB 内存，页缓存装不下。100 条示范时文件（3.4 GB）可能大部分在缓存里，所以"数据加载不是瓶颈"这个结论**不能直接推广到 1000 条**。每个 batch 约 10 MB（2 台相机 × RGB+深度 × 64），在 0.2 s/batch 的速度下需要约 50 MB/s 的随机读。没实测。
- 训练用的是前 100 条示范，所以每个 epoch 的时间按样本数线性外推。
- 评估时间只测了失败的 rollout（300 步）。
- GPU 是和桌面以及其他会话共用的；测量期间基线占用稳定在 2239 MiB。

## 5. 产物

- 训练 run：`runs/E03_train_cost/ckpt_runs/mimicgen/threading_d1/p3_cost/adapt3r_dp_n100/`（`multitask_model_latest.pth` 1.12 GB，`config.yaml`，`training.log`）。sweep 和 epoch_0000 的重复 checkpoint 已删除（都是我自己生成的）。
- 评估输出：`runs/E03_train_cost/ckpt_runs/evaluate/mimicgen/threading_d1/p3_cost/eval_n100ep2/`。
- 监控：`runs/E03_train_cost/logs/p3_adapt3r_dp_n100/{train.log,gpu.csv,vmstat.txt}`，`runs/E03_train_cost/logs/p3_speed_pos_N*/`，`runs/E03_train_cost/logs/p3_eval_n100ep2/`。
- 脚本：`experiments/E03_train_cost/{train_p3.sh, eval_p3.sh, sweep_N.sh, dl_bench.py, launch.py, make_shards.py, merge_shards.py, process_parallel.sh}`，`experiments/E02_mimicgen_audit/run.sh`。

## 6. 磁盘占用和 R8 检查

| 目录 | 大小 |
|---|---|
| `third_party/`（主要是 Adapt3R/.venv 8.5 GB，LIBERO 0.74 GB） | 约 9.5 GB |
| `data/`（core 原始 3.4 GB + core_depth_n100 3.4 GB + p2_clouds 33 MB） | 约 6.8 GB |
| `runs/E03_train_cost/ckpt_runs/` | 1.1 GB |
| `.cache/`（uv 305 MB、uv-python 84 MB 等） | 约 0.5 GB |
| `.wslhome/`（主要是 CLIP RN50 244 MB） | 245 MB |
| `tools/`（uv）、`envs/hfcli`（hf 命令行）、`logs/` | 37 MB、4 MB、<1 MB |
| **合计** | **约 18 GB** |

**R8（会话开始 02:59 和结束 05:07 对比，`experiments/E03_train_cost/s2_r8_baseline.txt`、`experiments/E03_train_cost/s2_r8_after.txt`）**：
- WSL 真实 home `/home/cooper/.cache`：1,735,761,387 B → 1,735,761,387 B（不变）；`/home/cooper/.local`：762,689,332 B → 762,689,332 B（不变）。`find -newermt` 在这两个目录下找不到本会话之后的新文件。
- Windows `%LOCALAPPDATA%\pip`：8,738,765 B → 8,738,765 B（不变）；`%USERPROFILE%\.cache`：2,140,121,597 B → 2,140,121,597 B（不变），也没有新文件。
- `/tmp` 下只有系统自己的条目（X11、systemd），`/dev/shm` 为空。DataLoader 的 socket 用的是抽象地址，不落盘。
- 没有 apt 安装，没有改 `.wslconfig`，没有在项目外建链接。
- 补记：会话结束后收到主会话转达，RW 已预先批准 R4 的三项（apt 小包、改 `.wslconfig` 加内存、项目外的小软链）。S2 的工作没有用到其中任何一项，所以项目外**没有任何改动**。如果以后要在本机用全量 1000 条数据训练，可以考虑给 WSL 加内存，让 34 GB 的 hdf5 尽量多进页缓存。这一步需要 `wsl --shutdown`，执行前要先征得主会话同意。

## 7. 需要主会话 / RW 决定的事

1. P4 用什么配置：是按 P2 的发现先改裁剪/编码器（`do_hand_crop=false` 或 `encoder=dp3`），还是照原计划在默认管线里扫 N。
2. 跑完整设置（约 67 GPU 小时，去 CHTC）还是缩减设置（本机约 9–15 h）。
3. 要不要现在处理全量 1000 条 Threading（3.2 h 占满 CPU，34 GB）。
