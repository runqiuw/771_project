# A1 · Robo3R 批判性文献核查（论文 + 数据集 + 代码）

日期：2026-10-15 · 分支：Robo3R (arXiv 2602.10101, RSS 2026) · 检索人：Claude Code（为 RW）

**状态标记**
- **VERIFIED (full text)**：读过 arXiv HTML 全文（v2，2026-05-02）对应部分。
- **VERIFIED (page)**：读过 abstract 页、GitHub README/源码、HuggingFace API 文件列表或项目页。
- **VERIFIED (code)**：直接读了仓库源码（raw.githubusercontent）。
- **INFERRED**：由已核实的事实推出，原文没有明说。
- **UNVERIFIED**：仅来自搜索摘要或我的背景知识，引用前要再核。

注意：论文是用文本抽取工具读的 HTML（Fig. 1 的 caption 在 HTML 里是断的）。数字进课程报告前要对一遍 PDF（RSS 版：doi 10.15607/RSS.2026.XXII.056）。

---

## 0. 结论先行

1. **RW 的假设大体成立，但要改一处。** 论文 Table I **确实有一个"同数据微调"的基线**：MapAnything 在 Robo3R-4M 上微调（MA-FT）。它把单目 point error 从 0.078 降到 0.010；Robo3R 是 0.006。所以**大部分提升（约 90 %）来自"在同分布合成数据上训练"，而不是 Robo3R 的架构**；架构只在此基础上再降约 40 %（0.010 → 0.006）。不过 MA-FT **只出现在 Table I**：位姿表（Table II）没有它，所有下游实验里也没有它。下游的"Other FFs"全是零样本模型，而且在表里只记为"-"（不可行），没有数字。
2. **重建评测是同分布的。** 测试集来自同一个 Isaac Sim 生成器、同一台 Franka FR3、同一组随机化分布，只是换了物体、纹理和环境贴图。这一点由论文和 HF 发布的 test split 共同确认。论文**没有任何带真值的真实世界定量重建评测**。
3. **"1.5 mm 细物体"只有定性图**（Fig. 6、Fig. 8），没有任何细结构指标。主指标是全图平均的点误差（代码里是尺度对齐后的逐坐标 L1，单位是米），量级约 5–6 mm，**结构上就会把 1–2 px 的细结构淹没**。
4. **下游实验统计上很弱，深度相机基线也选得不利。** 每格 16 次（运动规划每格 5 次），单 seed，没有置信区间。"细物体运动规划 2/5 vs 5/5"的 Fisher 双侧 p = 0.17，**不显著**。插螺丝 7/16 vs 15/16（p ≈ 0.006）、Sweep Bean 4/16 vs 14/16（p ≈ 0.001）是显著的。深度基线只有一台 RealSense **D455**，这是一台长基线、偏中远距离的相机。没有比较 D405 / D435 这类近距相机，也没有 FoundationStereo 或深度补全的定量对比（LingBot-Depth 只出现在定性图里）。点云裁剪、降采样、"策略是否按输入分别重训"都没写。
5. **数据集和代码都已发布（2026-05/06）。** 数据集共 **427.5 GB**，Apache-2.0，只有 Franka FR3，纯仿真真值。其中两个测试集各 3.5 GB，可以在 RW 的笔记本上用；训练集（约 420 GB）放不下。**数据集里没有物体 ID、材质或尺寸元数据**，所以"细 / 透明"子集只能从 mask 和深度里自己挖。透明物体无法直接标注。
6. **对 ANALYSIS.md 第 32 行的影响：** 那里把 Robo3R 当作"真实细结构失败主要是测量问题"的证据（2/5 → 5/5，7/16 → 15/16）。这条证据**应降级**。2/5 vs 5/5 不显著；插螺丝的提升可能来自 Robo3R 自带的分割 mask（干净的前景裁剪），而不一定来自更精细的几何，论文没有做能区分这两者的消融。

---

## 1. 论文事实抽取

### 1.1 基本信息

| 项 | 内容 | 状态 |
|---|---|---|
| 作者 / 单位 | Sizhe Yang, Linning Xu, Hao Li, Juncheng Mu, Jia Zeng, Dahua Lin, Jiangmiao Pang；上海 AI Lab、CUHK、USTC、清华 | VERIFIED (page) |
| 版本 | v1 2026-02-10；v2 2026-05-02；arXiv comment："Published at Robotics: Science and Systems (RSS) 2026" | VERIFIED (page) |
| 正式出版 | RSS XXII（Sydney, 2026-07），paper 056，DOI 10.15607/RSS.2026.XXII.056 | VERIFIED (page, roboticsproceedings.org) |
| 方法 | 输入：1–2 张 RGB 加关节角。DINOv2 ViT-L（训练时冻结）+ 18 层 VGGT 式交替注意力，**从 π3 权重初始化**。三个 masked point head（robot / object / background），每个输出 depth + ray + mask。另有相对位姿头、相似变换头（含尺度），以及关键点热图头；关键点 + PnP 精化外参 | VERIFIED (full text) |
| 规模 / 速度 | 969.5 M 参数；RTX 4090 上单目 43.5 Hz、双目 18.7 Hz；输入 630×476 | VERIFIED (full text) |
| 训练成本 | 32× RTX 4090 约 6 天（约 4,600 GPU·h），batch 384 张图，AdamW，lr 2e-5 | VERIFIED (full text) |

### 1.2 主要声明（引文均少于 15 词，其余为转述）

| # | 声明 | 出处 |
|---|---|---|
| C1 | 从 RGB + 机器人状态实时预测度量尺度、机器人坐标系下的几何 | Abstract |
| C2 | "consistently outperforms state-of-the-art reconstruction methods and depth sensors." | Abstract |
| C3 | 可替代深度相机：更便宜、"eliminates the need for depth sensors and calibration"（README / 项目页） | Conclusion、README |
| C4 | 能重建窄到 **1.5 mm**（1–2 像素）的物体，其他方法和深度相机都做不到 | §IV-A Fig. 6、项目页 |
| C5 | 能处理会让深度相机"失明"的镜面和透明物体 | §IV-A Fig. 6 |
| C6 | 提升模仿学习、sim-to-real、抓取合成和无碰撞运动规划的成功率 | §IV-B |
| C7 | 设计有效：masked point head 让点云更锐利，KP + PnP 外参优于直接回归，状态融合（逐元素相加）有用 | §IV-C |
| C8 | 能泛化到训练中没有的轮式双臂机器人，以及无机器人的室内场景 | App. E（仅定性） |

### 1.3 训练数据与评测数据

| 项 | 内容 | 状态 |
|---|---|---|
| 训练数据 | Robo3R-4M：Isaac Sim 路径追踪渲染。16,911 个物体（DTC + Objaverse），4,710 种纹理，6,512 张环境贴图。随机化覆盖相机内外参、光照、PBR 材质和**玻璃**（随机 IOR 与磨砂度）。论文称 100k 场景、400 万帧 | VERIFIED (full text) |
| "4M 帧"的含义 | 代码中每个场景有 **10 个时刻 × 4 个相机 = 40 张图**；100k × 40 = 4 M。所以"4M 帧"指 400 万张图，对应 10 万个场景、100 万个机器人状态 | VERIFIED (code: `data_util.py` 的 `ThreeDP4MWAI`，`permutation(4)`，`sampled_idx // 10`) |
| 实际发布的训练集 | `100kScenes_not-in-gripper`（物体放在桌面）加 `20kScenes_in-gripper`（夹爪中夹一个物体）。合计 12 万场景、约 480 万张图，比论文写的多出 in-gripper 那 2 万场景 | VERIFIED (page: README / HF)；论文正文是否包含 in-gripper：UNVERIFIED |
| 机器人 | 发布的数据**只有 Franka FR3**。App. E 说模型在 Franka 或双臂 UR5e 场景上训练，但 UR5e 数据和权重都**没有发布** | VERIFIED (page + full text) |
| 真值来源 | 全部来自仿真：渲染深度、分割 mask、FK 关键点、已知相机参数。**没有真实数据** | VERIFIED (full text + README) |
| 评测集（Table I/II） | 2,000 场景 / 80,000 帧，"渲染的照片级"测试集。物体、纹理和环境贴图与训练集不同。HF 上的 `1kScenes_not-in-gripper_test` + `1kScenes_in-gripper_test` 正好是 2 × 1,000 × 40 = 80k 张图 | VERIFIED (full text + page + code `config.yaml`) |
| 同分布？ | **是。** 机器人（FR3）、渲染器、相机分布、光照随机化、桌面布局都相同，只换了资产实例。对零样本基线来说这是域外数据；对 Robo3R 来说是域内 | INFERRED（由上面两行得出） |
| 真实世界定量评测 | **没有。** Fig. 6 的真实对比只有定性图，而且 π3 的尺度是"手动对齐"的 | VERIFIED (full text) |

### 1.4 基线及其是否在同一数据上训练

| 基线 | 用在哪里 | 零样本 / 微调 | 状态 |
|---|---|---|---|
| VGGT | Table I, II | 零样本（论文未说明微调） | VERIFIED (full text：仅 MA-FT 标注为微调) |
| π3 | Table I, II；Fig. 6（尺度手动对齐） | 零样本。**注意 Robo3R 本身就从 π3 初始化**，所以论文缺"π3 + 同数据微调"这个最直接的对照 | VERIFIED (full text) |
| Depth Anything 3 (DA3) | Table I, II | 零样本 | VERIFIED (full text) |
| MapAnything (MA) | Table I, II | 零样本 | VERIFIED (full text) |
| **MA-FT** | **只在 Table I** | 在 Robo3R-4M 上微调，步数和配置**未给出** | VERIFIED (full text) |
| LingBot-Depth（深度补全，arXiv 2601.17895） | 只在 Fig. 6 定性图 | 现成模型 | VERIFIED (full text) |
| RealSense D455 原始深度 | Fig. 6、全部下游实验 | 传感器 | VERIFIED (full text) |
| π0（VLA） | Table III | 论文未写怎么微调（推测是在同样 demos 上微调） | UNVERIFIED 细节 |
| "Other FFs"（π3、VGGT 等） | Table III, V, VI | 零样本，结果记为"-"，原因写的是尺度和几何误差，以及无法裁掉杂乱背景 | VERIFIED (full text) |
| 未比较 | 微调后的 π3 / VGGT；DREAM 式关键点外参标定；FoundationStereo（只在引言中引用）；D405 / D435 / L515 / Zivid；任何透明物体深度补全方法（ClearGrasp / DREDS / ASGrasp） | — | VERIFIED (full text，逐项问过) |

### 1.5 指标

- Table I：**Point Err.**（尺度不变）和 **Scale Err.**。代码 `loss_eval.py` 里，预测的相机系局部点先用每样本最优尺度（`align_points_scale`）对齐到 GT，再在有效像素上算逐坐标 L1 平均；`norm_factor = 1`，所以单位应是米。有效像素只包括 mask ≠ 0 的桌面、机器人、物体，环境背景不计入。论文正文没有给出单位和定义。（VERIFIED (code)；"Table I 正是这个 key"：INFERRED）
- Table II：相对位姿 RTE / RRE、RTA@0.03 / RRA@0.03。Table VII：相机在基座系的 ATE / ARE、ATA@0.01 / ARA@0.01。
- 下游：成功次数 / 试验次数。**没有置信区间，没有统计检验，单 seed。**

### 1.6 主要数字（VERIFIED (full text)）

**Table I（点图，单目 / 双目）**

| 方法 | 单目 Point | 单目 Scale | 双目 Point | 双目 Scale |
|---|---|---|---|---|
| VGGT | 0.126 | 0.663 | 0.220 | 0.619 |
| π3 | 0.061 | 0.497 | 0.032 | 0.483 |
| DA3 | 0.075 | 0.506 | 0.042 | 0.719 |
| MA | 0.078 | 0.467 | 0.076 | 0.540 |
| **MA-FT** | **0.010** | **0.010** | **0.009** | **0.007** |
| Robo3R | 0.006 | 0.007 | 0.005 | 0.004 |

**Table II（双目相对位姿，无 MA-FT）：** Robo3R RTE 0.014 / RRE 0.013 / RTA@0.03 0.951 / RRA@0.03 0.899；π3 分别为 0.116 / 0.073 / 0.110 / 0.245。

### 1.7 下游实验逐项

公共设置：真实 Franka Research 3 + 平行夹爪；双臂 UR5e + XHand；RealSense D455；RTX 4090；10 Hz。**相机距离、D455 分辨率、点云裁剪和点数、Robo3R 用单目还是双目、策略是否按输入分别重训：论文都没写。** 推测是每种输入各训一个 ManiFlow，否则无法运行，但这是 UNVERIFIED。

| 实验 | 任务 / demos | 策略 | 基线的感知输入 | 结果（成功 / 试验） | Fisher 双侧 p（深度 vs Ours） |
|---|---|---|---|---|---|
| 模仿学习 Table III | Sweep Bean (20 demos) | ManiFlow (MF)，2D 或 3D | π0（RGB）；MF + RGB；MF + D455 点云；MF + Other FFs | π0 11，RGB 10，Depth 4，**Ours 14** /16 | 0.001 |
| | Insert Screw (80 demos；孔在 15×15 cm 区域内，半径间隙 2 mm) | 同上 | 同上 | π0 4，RGB 2，Depth 7，**Ours 15** /16 | 0.006 |
| | Breakfast (50 demos，长时序) | 同上 | 同上 | π0 4，RGB 5，Depth 11，Ours 12 /16 | 1.0 |
| | BiDex Pour (50 demos，单相机) | 同上 | 同上 | π0 12，RGB 9，Depth 16，Ours 16 /16 | 1.0 |
| Sim-to-real Table IV | Push / Pick Cube，每任务 200 个 Isaac Sim demos | 未说明（推测 MF） | RGB→RGB；仿真完美深度 → 真实 D455；Robo3R 在仿真和真实中都从 RGB 重建 | Push：RGB 3，Depth 7，Ours 16；Pick：2 / 5 / 12 /16 | 0.0008 / 0.03 |
| 抓取 Table V | normal / 透明或反光 / small | AnyGrasp | D455 点云 vs Robo3R | 12 vs 14；7 vs 10；6 vs 11 /16 | 0.65 / 0.48 / 0.16 |
| 运动规划 Table VI | normal / 透明或反光 / thin | cuRobo | 同上 | 5 vs 5；2 vs 4；**2 vs 5** /5 | 1.0 / 0.52 / **0.17** |

（p 值是我用超几何精确检验算的，未做多重比较校正；95 % Wilson 区间示例：Ours 15/16 为 [0.72, 0.99]，Depth 7/16 为 [0.23, 0.67]。）

额外的混淆因素：
- **Sim-to-real 对深度基线不公平。** 深度基线在仿真里用的是完美渲染深度，部署时却换成真实 D455，传感器噪声没有被建模。Robo3R 则两侧都从 RGB 重建，天然在桥接域差。一个公平的对照应当在仿真中模拟立体深度噪声（例如 RW 已在用的 SAPIEN `StereoDepthSensor`，RESULTS.md D 节）。
- **Robo3R 自带 robot / object / background 分割 mask**，可以给出干净的前景点云。D455 点云怎么裁剪没有写。插螺丝的提升到底来自几何精度还是背景裁剪，**无法区分**。论文自己就把"Other FFs"的失败部分归因于"无法裁剪杂乱背景"，说明裁剪本身就是关键变量。
- 抓取和运动规划的物体清单、成功判据、"thin"的定义都没给。

### 1.8 消融

| 消融 | 结果 | 能说明什么 |
|---|---|---|
| Table VII：外参 Direct vs KP + PnP | ATE 0.018 → 0.016；ATA@0.01 0.334 → 0.442 | PnP 有中等提升。但没有和 DREAM（ICRA 2020，同样是关键点 + PnP 的相机–机器人标定）比较，所以新意有限 |
| Table VIII：状态融合（双目） | w/o State 0.006；Self-Attn 0.006；Ours 0.005（Point Err.）；ATA 都约 0.90 | **机器人状态几乎没贡献**（1 mm 量级，单次运行，没有方差） |
| Fig. 8：masked point head | **只有定性图**（1.5 mm 结构有 / 无） | 没有数字 |
| 缺失 | 数据规模消融；"π3 + 同数据微调、无新头"的对照；任何下游任务上的组件消融；裁剪 / 分割 vs 几何的分离 | — |

由 Table I 和 VIII 可以推出：w/o State 的 Robo3R（0.006）仍然优于 MA-FT（0.009），差距来自 π3 初始化、masked head 或训练配置之一，论文没有拆开。（INFERRED）

### 1.9 逐条判定

| # | 声明 | 判定 | 理由 |
|---|---|---|---|
| C1 | 实时度量几何 | **PARTLY** | 速度在 4090 上已验证（43.5 / 18.7 Hz）。度量精度只在同分布合成测试集上量过，真实场景没有定量数据。PnP 精化还需要已知内参（`inference.py` 读 `cam_intr`） |
| C2 | 全面优于 SOTA 重建方法 | **PARTLY** | 对零样本基线的大幅领先是预期之内的：它在同分布测试上，而 Robo3R 用同一生成器的 4M 张图训练。唯一的同数据基线 MA-FT 只差 0.004 m（单目），并且没有进入位姿表和下游实验。缺少 π3-FT 和 VGGT-FT。**RW 的怀疑在下游表格上完全成立，在 Table I 上部分成立**（论文给了 MA-FT，但只给了这一个） |
| C2' | 优于深度传感器 | **PARTLY / 弱** | 没有任何"重建精度 vs 传感器"的定量对比，只有下游成功率。唯一的传感器是 D455，没有近距相机，没有立体基础模型，没有深度补全的定量对比 |
| C3 | 可取代深度相机和标定 | **NOT SUPPORTED（作为一般性结论）** | 只有 Franka（加未发布的 UR5e）的 in-domain 证据；仍需内参；只支持针孔相机（作者自己写在局限里）；换机器人要重新合成数据并训练 |
| C4 | 1.5 mm 细物体 | **NOT SUPPORTED（定量上）** | 只有 Fig. 6 / Fig. 8 的定性图，没有细结构指标。平均点误差约 5–6 mm，比 1.5 mm 大好几倍，不可能用来支撑这个声明。"1–2 px"能被恢复，与 RW 的立体 S 曲线（≤4.5 px 几乎全丢）形成对照，**值得在 GT 上实测** |
| C5 | 透明 / 反光 | **PARTLY** | 定性图加上抓取 7 → 10/16（p = 0.48）和规划 2 → 4/5（p = 0.52），均不显著。没有和 ClearGrasp / DREDS / ASGrasp / LingBot-Depth 做定量对比 |
| C6 | 下游提升 | **PARTLY** | Sweep Bean、Insert Screw、sim-to-real 的差距在 n = 16 下仍然显著。但是：(a) 基线只有零样本 FF 和 D455；(b) 点云处理和裁剪未说明，几何与分割的贡献分不开；(c) sim-to-real 的深度基线没有噪声模拟；(d) 抓取和规划不显著；(e) 单 seed，没有方差 |
| C7 | 设计有效 | **PARTLY** | PnP 有数字但收益中等；状态融合约等于 0；masked head 只有定性证据 |
| C8 | 跨具身 / 无机器人泛化 | **NOT SUPPORTED** | 只有 App. E 的定性图 |

---

## 2. 代码、权重与数据集（Robo3R-4M）

### 2.1 发布内容

| 项 | 内容 | 状态 |
|---|---|---|
| 代码 | github.com/InternRobotics/Robo3R，**Apache-2.0**，79 stars。`train.py`、`eval.py`、`inference.py`、模型、损失、数据加载器俱全。init 2026-02-10，数据集 2026-05-06，代码 2026-06-20/21 | VERIFIED (page + GitHub API) |
| 基线评测代码 | **没有**：`eval.py` 只评 Robo3R 自身，没有 π3 / VGGT / MA / MA-FT 的评测脚本 | VERIFIED (code) |
| 下游代码 | **没有** ManiFlow、AnyGrasp、cuRobo 下游实验的代码或 demos 数据 | VERIFIED (仓库文件树) |
| 权重 | HF `yangsizhe/Robo3R`：`franka_wQpos.pth` 3.88 GB、**`franka_woQpos.pth` 3.88 GB**（不用关节角的版本，可以复现状态消融）、`pi3.pth` 3.84 GB。没有 UR5e 权重，也没有 MA-FT 权重 | VERIFIED (HF API) |
| 数据集 | HF `datasets/yangsizhe/Robo3R`，Apache-2.0，不需要申请访问，创建于 2026-05-01，**共 427.5 GB / 30 个文件** | VERIFIED (HF API) |
| 项目页 | yangsizhe.github.io/robo3r，页面本身的许可是 CC BY-SA 4.0，没有数据集统计 | VERIFIED (page) |

### 2.2 数据集文件和格式

| 子集 | 大小 | 场景数 | 图像数（10 时刻 × 4 相机） |
|---|---|---|---|
| `100kScenes_dtc-objaverse_not-in-gripper` | 21 个分卷，约 350.8 GB | 100,000 | 约 4.0 M |
| `20kScenes_dtc-objaverse_in-gripper` | 5 个分卷，约 69.8 GB | 20,000 | 约 0.8 M |
| `1kScenes_not-in-gripper_test` | 3.51 GB | 1,000 | 40,000 |
| `1kScenes_in-gripper_test` | 3.51 GB | 1,000 | 40,000 |

- 每个场景目录：`rgb/*.jpg`（每张约 25–30 KB），`depth/*.png`（uint16，米 = 值 / 2¹⁶ × 10，量化约 0.15 mm，背景为 0），`mask/*.png`（桌 50 / 机器人 100 / 物体 150），`qpos/`（9 维），`ee_pose/`，`keypoint_3d/`，`keypoint_2d/`，`cam_param.npy`（内参和外参，形状 2×4×4×4）。我只流式读取了测试集 tar 的前 40 MB 来看文件列表，没有落盘；每个场景约 3.5 MB。（VERIFIED (page + 流式 tar 列表)）
- 原始分辨率：推理代码按 640×480 的原始采集来缩放内参。这对真实 D455 成立；合成数据的分辨率没有直接确认（UNVERIFIED，JPG 大小与 640×480 相符）。
- **没有物体级元数据**：没有资产 ID、材质（玻璃与否）、物体尺寸或实例 mask，所有物体都是同一类 150。（VERIFIED (README + tar 列表)）
- **细 / 小 / 透明 / 反光的占比：论文和数据集都没有给出，无法核实。** 只知道材质随机化里包含玻璃（随机 IOR 和磨砂度），资产来自 DTC + Objaverse。（UNVERIFIED，需要下载后统计）
- 真值：完美渲染深度（路径追踪），**没有模拟传感器深度和 IR 立体对**，4 个相机随机放置，也不是校正过的立体对。所以**不能**在这份数据上直接跑 FoundationStereo，也不能模拟 D4xx 传感器去做"传感器 vs Robo3R"的同场景对比。（INFERRED）

### 2.3 在 RW 笔记本上的可行性（RTX 4060 8 GB，D: 剩 141 GB）

| 用途 | 可行性 | 说明 |
|---|---|---|
| 下载两个测试集（7 GB）+ 权重（约 8–12 GB） | **可行** | 合计 < 20 GB |
| 下载全部训练集（420 GB，解压还要再翻倍） | **不可行** | 磁盘不够 |
| 只取训练集一部分 | 勉强 | 分卷是同一个 gzip 流按字节切开的，只能取**前缀**：例如 `partaa` 17 GB，约 4,900 个场景（按每场景 3.5 MB 估算），用 `tar` 流式解出被截断前的部分。后面的分卷不能单独解（INFERRED） |
| Robo3R 推理 | **大概可行** | `inference.py` 用 bf16 autocast；969 M 参数在 bf16 下约 1.9 GB，单目 630×476 约 1.5 k token，估计能放进 8 GB（UNVERIFIED，需要实测）。cuRobo（只有 PnP 精化需要）和 `torch-tensorrt` 在 Windows 上可能装不上，建议放到 WSL，或者关掉 PnP |
| 零样本基线推理（π3、VGGT-1B、MapAnything、DA3） | 大概可行 | 都是约 1 B 级模型，bf16 单 / 双视图（UNVERIFIED） |
| 训练或公平微调（π3-FT / VGGT-FT） | **不可行** | 原训练约 4,600 GPU·h。全参 AdamW 微调 1 B 参数就要约 16 GB 优化器状态。只剩 head-only 或 LoRA 在小子集上做，结论会很弱 |

### 2.4 可以从中构建的"精细重建"基准（草案）

1. **数据**：两个 test split，2,000 场景 / 80k 图，可以下采样到每场景 1 个时刻 × 2 个相机，即 4k 张图。
2. **细结构标注（自动）**：在 object mask（必要时也包括机器人手指）上做距离变换，得到每个像素的局部半宽（px）；再用 GT 深度和 f 换算成**物理宽度** w_mm = w_px · z / f。分层：
   - 按像素宽度：1–2 / 3–4 / 5–7 / ≥8 px，**对齐 RW 的立体 S 曲线**（RESULTS.md D 节：≤4.5 px 存活 0–10 %，≥7.6 px 存活 76–94 %）；
   - 按物理宽度：≤2 / 2–5 / 5–10 / >10 mm。
3. **指标**（分层报告，不要全图平均）：
   - 细结构召回：GT 细结构像素中，预测 3D 点到 GT 的距离小于 τ（2 / 5 mm）的比例；
   - 细结构 Chamfer 距离，以及完整度和准确度分开报；
   - 深度边缘处的飞点率；
   - 背景回填率：预测深度落在后方背景上的比例，对应 RW 发现的"丢失像素被填成背景深度"。
4. **方法**：Robo3R wQpos / woQpos；π3、VGGT、MA、DA3，零样本，并做逐帧尺度对齐（如果可能也做尺度 + 平移对齐）；Depth Anything V2 加尺度对齐。数据里没有 IR 对，所以传感器基线**只能另做**（见 §4 第 3 项）。
5. **局限**：这仍是 Robo3R 的主场（同生成器、同机器人）。它只能回答"Robo3R 在自己的分布上，细结构到底恢复了多少"，**回答不了泛化问题**。透明物体没有标签，无法分层。

---

## 3. 定位：直接前驱和竞品时间线

（日期为 arXiv 首版；均为 VERIFIED (page, arXiv API)，除非另注）

| 日期 | 工作 | 与 Robo3R 的关系 |
|---|---|---|
| 2019-10 | ClearGrasp (1910.02550) | 透明物体深度补全，合成数据训练。Robo3R 没有比较 |
| 2019-11 | DREAM (1911.09231, ICRA 2020) | **单张 RGB → 机器人关键点 → PnP 求相机外参**，域随机化合成数据训练。Robo3R 的外参模块本质上就是这个思路，但没有引用对比（论文的基线列表里没有它，INFERRED） |
| 2021-04 | RoboPose (2104.09359, CVPR 2021) | 单视图同时估计关节角和相机–机器人位姿 |
| 2022-08 | DREDS (2208.03792, ECCV 2022) | 域随机化的**深度传感器仿真**加透明 / 镜面深度修复。和 Robo3R 一样是"合成数据 + 随机化"的路线，但它显式模拟了传感器 |
| 2023-12 | DUSt3R (2312.14132) | 前馈点图回归的开端 |
| 2024-01 / 06 | Depth Anything / V2 | 单目深度基础模型 |
| 2024-05 | ASGrasp (2405.05648, ICRA 2024) | 用 RGB-D 主动立体做透明物体重建和抓取 |
| 2024-06 | MASt3R (2406.09756) | DUSt3R 加匹配头 |
| 2025-01 | FoundationStereo (2501.09898, CVPR 2025) | 零样本立体匹配。Robo3R 只在引言中引用，**没有比较** |
| 2025-03 | VGGT (2503.11651, CVPR 2025) | 多视图前馈几何。Robo3R 的骨干结构沿用它 |
| 2025-07 | π3 (2507.13347) | 置换等变的前馈几何。**Robo3R 的初始化权重** |
| 2025-09 | MapAnything (2509.13414, 3DV 2026) | 度量尺度前馈重建。Robo3R 唯一给出同数据微调版本的基线 |
| 2025-11 | Depth Anything 3 (2511.10647) | 任意视图几何 |
| 2026-01 | LingBot-Depth (2601.17895) | "Masked depth modeling"：把 RGB-D 的空洞当作 mask 来补全，3 M 对训练数据（2 M 真实）。Robo3R 只在 Fig. 6 定性比较 |
| **2026-02** | **Robo3R v1**（v2 2026-05；RSS 2026-07） | — |

**新意判断（INFERRED）**：Robo3R 是 **π3 骨干 + DREAM 式关键点 PnP + 机器人状态注入 + 分割式 point head**，再在**大规模机器人桌面合成数据**上训练。主要贡献是数据工程和"机器人坐标系下的度量输出"这一系统集成。几何本身的方法新意有限：Table VIII 显示状态注入几乎无效，masked head 也只有定性证据。

---

## 4. 值得复现或更公平重测的结果

| # | 目标结果 | 做法 | 需要什么 | 笔记本可行性 |
|---|---|---|---|---|
| 1 | **"1.5 mm / 1–2 px 细结构"（C4）+ Table I** | 在 §2.4 的分层基准上跑 Robo3R（wQpos / woQpos）和零样本 π3 / VGGT / MA / DA3（都做尺度对齐），报告各像素宽度层的召回和 Chamfer 距离 | 测试集 7 GB + 各模型权重约 15 GB；4k 张图 × 5 个模型 | **高。** 推理估计 0.2–0.5 s/图，4k 图每个模型约 0.5 h（UNVERIFIED）。Robo3R 的显存需要先实测 |
| 2 | **"优于深度传感器"（C2'、Table VI thin 2/5 → 5/5）** | 在 RW 的 SAPIEN 场景里放 FR3（仓库有 URDF，网格要从 cuRobo 资产取）和 1–10 mm 细圆柱，同一视角同时得到：GT 深度、D415 / D405 风格的模拟立体深度（RESULTS.md D 节）、FoundationStereo（输入模拟 IR 对）、Robo3R（输入 RGB + qpos）。按 RW 的像素宽度 S 曲线对比 | SAPIEN（已有）、FoundationStereo 权重、FR3 网格 | **中。** 主要风险是 SAPIEN 光栅化 RGB 与 Isaac 路径追踪之间的域差，会让 Robo3R 吃亏，结论要标注这一点。可以用 SAPIEN 的光线追踪渲染缓解（更慢） |
| 3 | **插螺丝 7/16 → 15/16（C6）** | 不上真机，改用仿真等价物：MimicGen Square / Threading，策略**按每种感知输入分别重训**。输入分别为 GT 深度点云、模拟立体深度点云、Robo3R 点云、Robo3R 点云但**换成 GT 前景 mask**（把几何和裁剪分开）。每个配置 ≥50 rollouts × 多 seed | P3 的流水线；对所有 demo 帧跑 Robo3R 推理；robosuite Panda 与 FR3 外观不同，qpos 也要映射 | **低到中。** 按 P3 估计每个配置约 8.7 h，4 个配置约 35 h，还没算 Robo3R 推理。而且 Robo3R 在 robosuite 渲染上属于域外，可能整体失效。建议排在 1、2 之后 |

最需要但笔记本做不了的对照：**π3-FT / VGGT-FT（同数据、原架构）**，以及**在下游实验里用 MA-FT 当基线**。这两个要么请作者补，要么用集群。

---

## 5. 来源

- 论文 HTML（v2）：https://arxiv.org/html/2602.10101 · Abstract：https://arxiv.org/abs/2602.10101 · RSS：https://roboticsproceedings.org/rss22/p056.html
- 代码：https://github.com/InternRobotics/Robo3R（读了 README、`config/config.yaml`、`eval.py`、`inference.py`、`robo3r/models/loss_eval.py`、`util/data_util.py`）
- 权重：https://huggingface.co/yangsizhe/Robo3R · 数据集：https://huggingface.co/datasets/yangsizhe/Robo3R（HF API 文件列表；测试集 tar 只流式读了前 40 MB 的目录项）
- 项目页：https://yangsizhe.github.io/robo3r/
- 前驱：arXiv API 核实了 1910.02550、1911.09231、2104.09359、2208.03792、2312.14132、2401.10891、2405.05648、2406.09414、2406.09756、2501.09898、2503.11651、2507.13347、2509.13414、2511.10647、2601.17895（abstract 页）
- UNVERIFIED 背景知识（引用前要核对 Intel 规格书）：D455 理想工作距离约 0.6–6 m，D405 约 7–50 cm。
