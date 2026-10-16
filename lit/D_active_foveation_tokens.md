# D 分支：2D 主动视觉 / foveation / gaze / zoom / 视觉 token 预算分配（2024 → 2026-10）

日期：2026-10-15 · 检索与审读：Claude Code（为 RW） · 范围：LITERATURE.md §2、§6b 的 2D 分支补全与批判性复核

**状态标记**
- **VERIFIED (full text)**：方法与实验部分在 arXiv HTML 上读过。
- **VERIFIED (abstract)**：只读了摘要或 arXiv 登记页。
- **VERIFIED (code)**：直接读了 GitHub 源码、配置或 README。
- **UNVERIFIED**：只在搜索摘要里见过，或者是我自己的推算。不要引用。

**注意：** 网页是用一个文本抽取工具读的，它会让小模型先做摘要。所以写进课程报告之前，每个数字都要再对一遍 PDF。几篇论文正文和表格数字对不上，我在下文逐一标出来了。

---

## 0. 结论速览

1. **固定预算下的"重新分配"确实有证据，但都在粗精度任务或已饱和的 benchmark 上。** 做了同预算对照的有这几篇：
   - Look-Focus-Act：Coarse 20 vs Fov 20 tokens；
   - Eye, Robot：4×224 crop vs 一张 448 图；
   - FoveaVLA：4 路 stream 对 4 路 stream；
   - GridS：16 token 对 Random-16 / Top-K-16；
   - VLA-Pruner：同 retention 下和其他剪枝方法比；
   - DepthCache：同 retention 下 depth 分区 vs 统一比例。

   但是没有一篇在 **mm 级任务**上，用 **同数据、同编码器、同 token 数**做过"fovea 放在哪里"的对照（随机 / 固定中心 / oracle / 学习）。Look-Focus-Act 是唯一在精细 sim 任务上 foveation 打赢 dense 的，可它的真机结果是反过来的（Toothbrush 24 → 18 %）。
2. **mm 级精度几乎没被测过。** 我直接读了 gym_av_aloha 的 XML：AV-ALOHA / Look-Focus-Act 的 **ThreadNeedle 是 20 mm 方截面"针"穿 30 mm 方孔**，单边间隙 5 mm；PegInsertion 是 20 mm 方销插 36 mm 方孔。唯一给出 mm 尺寸的是 AVR 的 screwdriver（5 mm 头插 7.5 mm 孔），但真机成功率只画在图里，文字里读不出来。其余论文（EyeRobot 2.0、FoveaVLA、GridS、AtVLA 等）的"精细"都是定性描述，或者是 LIBERO / RoboTwin 级别的任务。
3. **把分配和 3D 几何接起来的工作很少，而且都很粗。** 主要有四类：
   - EyeRobot 2.0 用 stereo vergence 定一个 3D 注视点，动作放在 fixation 坐标系里。它自己的 sim ablation 显示，**坐标系的贡献（0.74 vs 0.53）比 foveation 大（0.74 vs 0.72）**。
   - DepthCache 按深度近 / 远设定 token 合并比例。
   - FoveaVLA 只把深度当成一路彩色图像输入。
   - ActiveVLA / RVT-2 从点云重渲染做"3D zoom"，属于 keyframe 式策略。

   **没有一篇把"物体的物理宽度 (mm) × 距离 → 像素 / token 数 → 成功率"建模或测量过。** 这正好是 RW 的 P1 / D 结果（像素宽度 S 曲线）可以占的位置。
4. **"foveation 可以替代 wrist camera"（EyeRobot 2.0、FoveaVLA）的证据比标题弱。** 主要问题：
   - 样本少：每格 12–25 次试验。
   - 分辨率混淆：fovea 取自原生 1600×1200 或 1280×720 像素，baseline 只有 256 或 224 px。
   - 任务几乎都是粗精度。
   - EyeRobot 2.0 在 wrist 视野清晰时只是 69 vs 64（n=25，不显著）；它的 sim 里 Ego+Wrist 在 plate、tape、tray 上还更好。
5. **值得复现的首选：** Look-Focus-Act sim ThreadNeedle（代码 MIT、数据和 gaze 模型都已放到 HF）。补上论文缺的**同 20 token 的 fovea 位置对照**，再加一个**缩小孔径**的变体，就能直接回答 (i) 和 (ii)。Coarse / Fov 训练显存约 4 GB（论文 Table I，batch 64），可以在 4060 上跑。

---

## 1. 时间线表

| 时间 | 论文 | Venue | 类型 | 预算是否固定？ | 最精细的任务 / 尺寸 | 3D / 深度 | 判定 | 状态 |
|---|---|---|---|---|---|---|---|---|
| 2022-03 | Hsu et al., *Vision-Based Manipulators Need to Also See from Their Hands* | ICLR 2022 (oral) | wrist 视角研究 | 不涉及 | Meta-World 等 | 无 | (摘要级) | VERIFIED (abstract) |
| 2024-09 / 2025-03 v2 | **AV-ALOHA**：*Active Vision Might Be All You Need*（注意：这两个名字是**同一篇论文**） | ICRA 2025 (项目页) | 主动相机（VR 头控 7-DoF 臂） | 否，相机路数不同 | ThreadNeedle：20 mm 针 / 30 mm 孔 | 无 | PARTLY | VERIFIED (full text) + (code) |
| 2025-03 → 09 v4 | **AVR**：gimbal + 光学 zoom | 无 venue（arXiv） | 主动视角 + 焦距 | 否，多了一路主动相机 | screwdriver：5 mm 头 / 7.5 mm 孔 | 无 | PARTLY（数字在图里，读不到） | VERIFIED (full text) |
| 2025-06 → 09 v2 | **Eye, Robot** | CoRL 2025 | 机械眼球 + RL gaze + foveated pyramid | **是**（foveation ablation 等 token） | E-Stop 按钮；误差以 cm 计 | 单目 | PARTLY | VERIFIED (full text) |
| 2025-07 → 2026-07 v3 | **Look, Focus, Act / GIAVA** | 项目页写 ICRA 2026（论文本身未写） | 人眼 gaze 监督 + foveated ViT tokens | **是**（Coarse 20 vs Fov 20） | 同 AV-ALOHA ThreadNeedle | 无 | 效率 SUPPORTED；精度 PARTLY；真机 NOT | VERIFIED (full text) + (code) |
| 2025-11 | **Compressor-VLA** | arXiv | 指令引导的 token 压缩 512 → 160 | 否 | LIBERO；真机 24 次 | 无 | PARTLY | VERIFIED (full text) |
| 2025-11 → 2026-02 v3 | **VLA-Pruner** | arXiv（关键词写 ICML，未见录用） | training-free 剪枝 | **是**（同 retention 下对比） | LIBERO / SIMPLER | 无 | SUPPORTED（效率） | VERIFIED (full text, 前 70 %) |
| 2026-01 | ActiveVLA | arXiv 未写 venue；LITERATURE 记作 CVPR 2026 | 点云重渲染 3D zoom ×4 + 视角选择 | 否（推理时间翻倍） | RLBench Insert Peg | **是**（点云） | PARTLY | VERIFIED (full text, 90 %) |
| 2026-03 | **DepthCache** | 投 IEEE（preprint） | 按深度分区的 token merging | **是**（同 ρ vs 统一比例） | LIBERO；真机 Stack Blocks | **是**（near / far） | SUPPORTED（效率）；精度不涉及 | VERIFIED (full text) |
| 2026-03 | **FocusVLA** | arXiv | 512 中选 top-256 + channel gate | 半（无同 K 的随机对照） | LIBERO / RoboTwin | 可选 VGGT 特征 | PARTLY | VERIFIED (full text) |
| 2026-03 | Fisheye camera study（Xue et al.） | CVPR 2026 | 含 wrist fisheye 的相机选择研究 | 不涉及 | — | 无 | (摘要级) | VERIFIED (abstract) |
| 2026-05 | **See What Matters / GridS** | **ICML 2026**（GitHub README 写明） | 学习连续坐标 + 双线性重采样 | **是**（16 vs Random-16 / Top-K-16） | LIBERO；ALOHA Insertion；SO100 叠方块 | 无 | PARTLY | VERIFIED (full text) + (code) |
| 2026-06 | The Last Visible Pixel（FineSightBench） | arXiv | VLM 最小可感知尺寸 | 不涉及 | VLM，4–48 px | 无 | (摘要级) | VERIFIED (abstract) |
| 2026-07 | Action Map Policy (AMP) | arXiv | 像素分类动作；分辨率 ↔ mm 理论表 | 不涉及 | MimicGen threading-d2 30 % | **是**（多视角三角化） | 理论表 SUPPORTED（只是量化误差） | VERIFIED (full text) |
| 2026-08 | **AtVLA**（Look Where It Matters） | arXiv | 不确定时 crop，多加 256 token | **否**（1.4–1.6× 计算） | LIBERO；真机单视角 | 无 | PARTLY | VERIFIED (full text) |
| 2026-10-02 | **EyeRobot 2.0** | arXiv | 由固定 stereo 合成"虚拟眼" + 3D 注视 | 否（无 token 对等） | 吸管插入、笔帽（未量化） | **是**（vergence、fixation 坐标系） | PARTLY | VERIFIED (full text) + (code) |
| 2026-10-07 | **Why VLMs Miss Small Objects, and When Zooming In Is Safe** | arXiv cs.CV | tokens-per-object-side 理论 + 177k 次请求 | 理论上固定 | VLM 图纸检测 | 无 | SUPPORTED（仅 VLM 检测） | VERIFIED (full text, 前 36 %) |
| 2026-10-14 | **FoveaVLA** | arXiv | π0.5 预测下一交互框，加 crop stream | **大致是**（同 stream 数对比） | pick-place、fold、move（粗） | 深度只作为彩色图 | PARTLY | VERIFIED (full text) |

---

## 2. 逐篇评审

### A. 主动视觉与 gaze

#### A1. AV-ALOHA：*Active Vision Might Be All You Need: Exploring Active Vision in Bimanual Robotic Manipulation*（Chuang, Lee, Gao, Naddaf-Sh, Soltani）
- **日期 / venue：** arXiv 2409.17435，v2 2025-03-08。项目页写 ICRA 2025, pp. 7952–7959。VERIFIED (full text + 项目页)
- **注意：** 任务说明里列的 "AV-ALOHA (2024)" 和 "Active Vision Might Be All You Need (2024)" **是同一篇论文**。
- **声称：** 在视野受限的任务上，主动相机（AV）明显好于固定相机；AV 单独使用可能就够，可以减少固定相机的数量。
- **证据：**
  - 设置：ACT（ResNet18），每任务 50 条 demo；5 个 sim 任务 + 2 个真机任务；7 种相机组合。
  - sim：12 个 checkpoint 各 50 次 rollout，**报告最好的 checkpoint**。
  - 真机：最终 checkpoint，每组合 20 次。
  - ThreadNeedle 穿针阶段：AV 52、AV+Wrist 52、Static 30、Static+Wrist 22 %。
  - 真机 Occluded Insertion：AV+Wrist 30 vs Static+Wrist 15，即 6/20 vs 3/20。
  - Group 1 任务里 Static 反而更好，例如 Hook Package 是 44 vs 22。
- **公平性：**
  - 各组合的相机路数不同，没有像素或 token 对等。
  - Hidden Pick 换了更大 FOV 的相机。
  - 所有 demo 都在 AV 由人头驱动的条件下采集，这对 AV 组有利：它的视角分布和训练分布一致。
- **判定：PARTLY。**"对遮挡 / 视野受限任务有帮助"有支持；"All You Need"言过其实；真机 n=20，差异不显著。
- **局限（代码核实）：** 读了 `gym_av_aloha/assets/task_thread_needle.xml` 和 `task_peg_insertion.xml`，结论是 **mm 级不成立**。VERIFIED (code)
  - "needle"是半尺寸 0.05×0.01×0.01 m 的 box，截面 **20×20 mm**。
  - 墙洞由 wall-2 到 wall-5 围成，**30×30 mm**，单边约 5 mm 间隙。
  - 成功判定是 `pin-needle` 碰到 `pin-wall`，然后换手（reward 5）。
  - PegInsertion：20 mm 方销，孔内尺寸约 36 mm。

#### A2. Look, Focus, Act / GIAVA（Chuang, Zou, Lee, Gao, Soltani）
- **日期 / venue：** arXiv 2507.15833，v1 2025-07-21，v2 2025-09-22，**v3 2026-07-13**（标题未变，系统改名 GIAVA）。arXiv 没写 venue；项目页 lara-soltani.com/giava 写 "2026 ICRA"，但没写明录用。VERIFIED (full text)
- **声称：** foveated patch tokenization 让 ViT 的 token 和计算量减少约 94 %，抗背景干扰更强，在部分高精度任务上成功率更高。
- **方法（论文 + 代码）：**
  - 输入是 288×288 的左眼图（`foveated_vit_policy.yaml`：token_size 16，strides [1, 2, 6]，grid_sizes [2, 3, 3]）。
  - 中心 2×2 个全分辨率 patch（只覆盖约 **32×32 px**），中间一圈 8 个 stride-2 patch，外圈 8 个 stride-6 patch，共 **20 token**。
  - Fine 是 18×18 = 324 token。Coarse 是 20 个 64×64 patch。
  - Fov-UNet 用一个**额外的 ResNet18-UNet** 来预测 gaze，监督信号是**人眼注视**（VR 头显里的 eye tracking）。
  - 策略是 flow matching + Q-Former。
  - VERIFIED (full text + code)
- **证据：**
  - sim 6 任务；每 3000 步 eval 一次，共 10 个 checkpoint，每次 50 rollout，**取最好的 checkpoint**。种子数论文没写；代码默认 seed 42，看起来是单种子。
  - **ThreadNeedle**：无预训练时 Fine 57 / Coarse 48 / Fov-UNet 74；MAE 预训练时 84 / 66 / 92。
  - PegInsertion（MAE）：Fine 40 > Fov 32 = Coarse 32。
  - **真机**只比了 Fine vs Fov-UNet，各 50 次：Ball 64 vs 62；**Toothbrush 24 vs 18**；加干扰后 18 vs 14 和 48 vs 56。
  - 计算（Table I，batch 64）：训练显存 Fine 20.9 GB、Coarse 4.1 GB、Fov-UNet 4.0 GB；训练每步 833 / 110 / 124 ms。
- **对 (i) 的意义：** **Coarse(20) vs Fov(20) 是本分支里在"精细"sim 任务上最干净的同 token 对照。** ThreadNeedle 上 48 → 74 / 66 → 92。但有三点保留：
  1. Fov-UNet 多了一个 gaze 网络和**人眼注视监督**。这相当于额外的特权信息（"该看哪里"），不只是"分配方式"不同。
  2. 没有"固定中心 fovea / 随机 gaze / oracle gaze"对照，所以分不清增益来自"有 fovea 结构"还是"gaze 放对了位置"。
  3. 最好 checkpoint 取 10 选 1，n=50，可能是单种子。57 vs 74 的差约为 1.7 个标准误，再加上 max 选择的偏差，很弱。
- **其他问题：**
  - 论文说每任务 100 条 demo，但 HF 上 `av_aloha_sim_thread_needle` 有 **200 条**，task config 默认用全部 episode。哪一个才是论文实际用的，UNVERIFIED。
  - 真机只有 Fine 和 Fov 两组，Fov 在 Toothbrush 上更差。
  - 只有 2D，没有深度。
- **判定：** 效率声明 SUPPORTED（Table II：GFLOPs 1905 → 116）。"高精度任务更好"PARTLY：只在 sim，而且 sim 是 cm 级间隙。真机精度增益 NOT supported。
- **代码：** github.com/Soltanilara/giava（MIT，118 commits）。四种策略的训练代码、gaze 模型、MAE ViT 权重和 6 个 sim 数据集都已发布。VERIFIED (code)

#### A3. Eye, Robot: Learning to Look to Act with a BC-RL Perception-Action Loop（Kerr, Hari, …, Goldberg, Kanazawa）
- **日期 / venue：** arXiv 2506.10968，v1 2025-06-12，v2 2025-09-15；comments 写 CoRL 2025。VERIFIED (abstract 页 + full text)
- **声称：** 机械眼球加 RL gaze 策略，在大工作空间内用单相机就能完成手眼协调；foveal 结构用低计算拿到高分辨率，注视更稳。
- **证据：**
  - 平台：真机 UR5e；360° 视频重渲染（EyeGym）出任意 gaze 视角。
  - 5 个大范围任务。
  - **foveation ablation 是等 token 的**：4 个 224 crop 对一张 448×448。E-Stop 平均误差 4.4 vs 6.4 cm，稳定时间 5.0 vs 6.2 s。
  - Eraser 任务：Wrist 在 pick&place 上 100 %，EyeRobot 60 %；perturb 后 EyeRobot 100 %，Wrist 10 %。试验数没写全。
- **判定：PARTLY。** 这是本分支里少有的**明确等 token** 的 foveation 对照，但精度是厘米级（4–6 cm 误差），试验数少。
- **局限：** 360° 视频没有运动视差；单目，无深度；BC-RL 收敛慢；代码写着"将公开"（未核实是否已发布）。

#### A4. AVR: Active Vision-Driven Precise Robot Manipulation with Viewpoint and Focal Length Optimization（Liu et al.）
- **日期 / venue：** arXiv 2503.01439，v4 2025-09-26。没有 venue。VERIFIED (full text)
- **声称：** 2-DoF gimbal 加电动光学 zoom，策略在部署时输出 gimbal 角度和 zoom（19 维动作）。真机多数任务比静态视角好 25 % 以上；sim 提升 5–17 %。
- **证据：**
  - 4 路 DINOv2 视图，每路 16×22 token：2 个 wrist、1 个侧面、1 个主动。
  - 精细任务：三方块堆叠（5 cm 方块）和 **screwdriver 插孔（杆 1 cm，头 0.5 cm，孔 0.75 cm）**，这是本分支**唯一给出 mm 尺寸**的任务。
  - **每任务的真机成功率只在图里**，文字读不出来；评估试验次数没写。
  - ablation 分了"无主动视觉 / 只有视角 / 视角 + 焦距"。
  - **没有"同像素数的数字裁剪 vs 光学 zoom"对照。**
  - sim 里的"主动视觉"其实是对静态前视相机做 ROI 裁剪再用 Real-ESRGAN 超分，也就是数字 zoom。
- **公平性：** AVR 比静态 baseline 多一路主动相机。静态 baseline 是否保留 wrist 相机文中没明说，只能从 ablation 推断是保留的（UNVERIFIED）。
- **判定：PARTLY。** 方向可信，但关键数字只能看图，n 不明，没有预算对等，光学 zoom 和"多一路相机"的效果混在一起。

#### A5. EyeRobot 2.0: Active Gaze for Precise Manipulation without Wrist Cameras（Hari, Kerr, …, Malik, Liu, Goldberg, Kanazawa）
- **日期 / venue：** arXiv 2610.03710，2026-10-02，未写 venue。VERIFIED (full text)
- **关键事实（LITERATURE.md 没写）：** "眼睛"不是机械运动的。论文 §3.1 的做法是用一台**固定的 stereo 相机**（每眼 1600×1200、120° FOV）**做图像 warping 合成注视视角**，依据是"绕光心旋转相机只需要 warp 图像"。摘要里 "physically attends" 的说法和这一点不一致。所以它本质上是**高分辨率传感器上的 2D 虚拟 foveation**，加上 3D 注视点。
- **声称：** 主动 gaze 可以在没有 wrist camera 的情况下完成精细双臂操作；wrist 被遮挡时优势更大。
- **证据：**
  - 真机 7 个任务，每任务每策略 25 个场景配置；3 个种子里随机选 1 个来评估。
  - 真机 ablation（Table 2）：完整模型 66.5，去掉 foveation 46.5，mono 48.5。
  - wrist 视野清晰的任务：69 vs Ego+Wrist 64；wrist 被遮挡的任务（boba、pot）：48 vs 22。
  - sim 6 任务各 100 个配置：Ego+Wrist 在 plate 71 > 67、tape 79 > 75、tray 85 > 77 上**更好**。
  - **sim ablation**：完整 0.74；去掉 fixation 坐标系 0.53；去掉 stereo 0.74；**去掉 foveation 0.72**。
- **公平性：**
  - "−foveation"是"每眼一张周边视图"，**token 数更少**，论文没给 token 对等。
  - baseline 输入 256 px，而 fovea 取自原生 1600×1200，所以**分辨率和"有没有 wrist"是混在一起的**。
  - 推理频率 20 Hz vs baseline 40 Hz，算力也不对等。
  - Tape 一行写的是 60/64，和"25 次"协议对不上。
- **判定：PARTLY。**
  - "wrist 被遮挡时更好"有支持（n=25，差 26 个点）。
  - "precise"没有量化：没有 mm 容差，3D 注视误差约 3.5 cm，只做物体级注视。
  - foveation 本身的贡献在 sim 里几乎为零（0.72 vs 0.74），在真机上和 token 数混在一起。
- **3D：** 本分支和 3D 联系最紧的一篇。注视点用 (方位角, 仰角, 距离) 表示，FoundationStereo 提供 gaze reward 用的 3D 质心，动作和本体感知都在 cyclopean fixation 坐标系里。但它的 sim ablation 说明，**最重要的是坐标系，不是像素分配**。
- **代码：** github.com/kerrj/eyerobot2 只有一个 README，写着 "Code and data coming soon"。VERIFIED (code)，2026-10-15 检查。

#### A6. FoveaVLA: Foveation Actions Replace the Wrist Camera in VLAs（Chen, Zha, Liu, Tevet）
- **日期 / venue：** arXiv 2610.20064，2026-10-14，未写 venue。VERIFIED (full text)
- **方法：** π0.5 每个 action chunk 额外输出每个外部视图的一个 bbox（PaliGemma location token）。以 1.5 倍框边长从**原生 1280×720** 图上裁出方块，resize 到 224，作为新的 RGB 和深度 stream。深度来自 Fast-FoundationStereo，取 log 后用 Turbo 着色，**当作图像输入**。
- **声称：** foveation 动作可以替代 wrist camera。
- **证据：**
  - 真机 4 组任务，每组 12 次，共 48 次。
  - FoveaVLA-Single (RGB-D) 70.8 ± 6.6；Dual 77.1 ± 6.1；π0.5 (wrist) 52.1 ± 7.3；Dual-External-RGB-D 41.7。
  - MolmoSpaces 零样本：22.4 vs 17.8。作者自己说相机布局、分辨率、深度都和 leaderboard 不同，不是受控比较。
- **对 (i)：同 stream 数的对比确实存在。**
  - FoveaVLA-Single RGB-D 是 4 路（全图 RGB、fovea RGB、全图深度、fovea 深度），Dual-External-RGB-D 也是 4 路（两个视角，各 RGB + 深度）：**70.8 vs 41.7**。
  - FoveaVLA-Dual-RGB（4 路）是 66.7。
  - 每路 token 数论文没写；按 224/14 的 SigLIP 算是 256（UNVERIFIED，推算）。
  - 这是"同 token 数，把第二视角换成 fovea"的再分配证据。但 fovea 访问的是更多原生像素，所以不是"同像素"对等。
- **判定：PARTLY。**
  - 任务粗：pick-place、fold、move，成功条件是释放点在"一个物体宽度"以内，没有 mm 要求。
  - n=12 每组。
  - 没有"更高分辨率全图"、"随机 / 固定 crop"对照。
  - 对 wrist baseline 的优势（70.8 vs 52.1）约为 2 个标准误。
  - 训练需要 8×H100；代码未发布（文中只提到 openpi）。

### B. 视觉 token 预算 / 压缩

#### B1. See What Matters / GridS（Feng et al.）
- **日期 / venue：** arXiv 2605.11817，v2 2026-05-17。**ICML 2026**：GitHub README 写 2026-05-01 录用，论文页本身没写。VERIFIED (full text + code)
- **方法：** 视觉 encoder 后面接一个 MLP，预测 K 个连续坐标，在特征图上双线性采样，再加坐标编码。只用任务 loss 端到端训练。
- **证据：**
  - LIBERO（π0）：dense 256 → 94.4；GridS-16 → 96.0；GridS-4 → 95.5。
  - **App. F 同 16 token 对照：Random 87.8、Top-K 90.5、GridS 96.0。**
  - ALOHA sim（π0，3 种子）：Insertion(Human) 56.7 → 64.2。
  - 真机 SO100 / SmolVLA Stack Cubes 的 K 扫描：K=4 是 0，8 是 28.5，16 是 61.9，32 是 19.0，dense 64 是 9.5，呈倒 U。正文写 60.0 vs 7.6，表格写 61.9 vs 9.5，**两者不一致**。
  - **App. G：K=1 时 96.6，dense 是 96.7。**
- **批判：**
  - **单个 token 就能达到 dense 水平，说明 LIBERO 几乎不需要视觉细节。** 这个 benchmark 测不出"分配是否保住了细节"，增益更可能来自正则化或去冗余。
  - 缺最关键的对照：**同 K 的均匀 avg-pool 到 4×4**。
  - 真机 n 很小，正文和表格冲突，倒 U 的结论不稳。
  - 没有精度或小物体的量化。
  - 用 LoRA 时比 dense 低 8.3 个点（App. J）。
  - LIBERO-PLUS 上 GridS32 在多数 suite 略**低于** baseline。
- **判定：PARTLY。** 同预算下"学到的连续采样优于随机 / Top-K"有支持；"保住接触点、精细操作更好"没有被测量过。
- **代码：** github.com/Fediory/Grid-Sampler。openpi（JAX）和 LeRobot 版本都已发布；README 说 LeRobot fork 里接入了 SmolVLA / ACT / Diffusion 等（是否真能用，UNVERIFIED）。

#### B2. FocusVLA（Zhang, Yuan, Zhang, Zhang, Wan）
- **日期 / venue：** arXiv 2603.28740，2026-03-30。VERIFIED (full text)
- **方法：** 基于 VLA-Adapter（Qwen2.5-0.5B）。用 action query 对视觉 key 的注意力，从 512 个 token 里选 top-256，再加一个逐元素 sigmoid channel gate。
- **证据：**
  - LIBERO token 数 ablation：512 → 97.0、384 → 97.8、**256 → 98.0**、128 → 96.3。
  - RoboTwin 2.0 easy：58 vs VLA-Adapter 32。
  - 真机有 wrist 相机，100 次试验，但数字只在图里。
- **判定：PARTLY。** 没有同 K 的随机或均匀对照；RoboTwin 的增益和 gate、cascaded attention 混在一起；LIBERO 已饱和。代码"将公开"。

#### B3. AtVLA：*Look Where It Matters: Adaptive Visual Refinement for VLA Models*（Cui et al.）
- **日期 / venue：** arXiv 2608.02197，2026-08-03。VERIFIED (full text)
- **方法：** 在 SigLIP 里加 4 个 register；不确定性超过阈值时（约 30 % 的 replanning 步），由注意力 rollout 选窗口，裁出来 resize 到 224，**额外加 256 个 token**。
- **证据：**
  - LIBERO 94.2 → 98.4；真机（单个第三人称 D435i，**无 wrist**，每任务 20 次）46.5 → 69.0。
  - 计算量约为 π0 的 1.4–1.6 倍（估算值）。
  - ablation 只有 π0+Registers 和 π0+Cropping（用外部 VLM 裁剪）。
- **判定：PARTLY。** 这是**加预算**，不是再分配。没有"始终 crop / 随机 crop / 更高分辨率输入"这些同算力对照，增益可能来自 register、3 阶段训练或额外 token。

#### B4. VLA-Pruner（Liu et al., SJTU）
- **日期 / venue：** arXiv 2511.16449，v3 2026-02-10。关键词写 ICML，但没有录用声明；v5 改了标题。VERIFIED (full text，前约 70 %)
- **证据：**
  - OpenVLA / LIBERO，按相对 vanilla 的保留率比较。
  - 保留 12.5 % 时：VLA-Pruner 88.9 %，FastV 63.1 %，SparseVLM 63.2 %，VLA-Cache 54.8 %。
  - SIMPLER 剪 75 %：50.4 vs 原始 52.1。
  - 真机 4 任务 × 100 次，但只有图。
- **对 (i)：** 同 token 数下，"按动作注意力选"明显好于"按语义注意力选"，说明**选哪些 token 很重要**。论文还主张 prefill-only 的选择会损害细粒度控制，但没有精度测量。
- **判定：** 效率声明 SUPPORTED；精细操作方面的声明 NOT measured。代码：github.com/MINT-SJTU/VLA-Pruner。

#### B5. Compressor-VLA（Gao, Ye, Zhang, Qian）
- **日期 / venue：** arXiv 2511.18950，2025-11-24。VERIFIED (full text)
- **证据：**
  - OpenVLA-OFT 512 token → 160 token，LIBERO 97.1 → 97.3，FLOPs 3.95T → 1.62T。
  - 各 baseline 的 token 数不同（197–256），**没有同预算对照**。
  - 真机 24/24 vs 22/24，23/30 → 25/30，n 极小。
  - 没有 wrist 相机。
- **判定：PARTLY。** 压缩后不掉点有支持，"保住细节"没有测量。代码未见。

#### B6. DepthCache（Li, Ma, Ding, Zhu）
- **日期 / venue：** arXiv 2603.10469，2026-03-11，投 IEEE。VERIFIED (full text)
- **方法：** 对未受保护的 patch 按深度做 K-Means（K=3），合并比例随区域平均深度线性增加，也就是远处多合并、近处保留。用注意力和深度梯度边缘来保护 token。training-free。
- **证据：**
  - π0.5 / LIBERO：97.9 → 97.6（ρ = 68.2 %，1.28× 加速）。
  - **同 ρ 时：FastV 77.6；去掉 depth 分区（统一比例）79.4。**
  - 真机 PIPER + 2 个 D435：核心任务 55/60 → 52/60；Stack Blocks 18/20 → 17/20。
- **对 (i) / (iii)：** 这是本分支里**唯一由深度驱动、并且做了同预算对照**的工作（97.6 vs 79.4）。
- **判定：** 效率 SUPPORTED。但它只证明"少丢点"，**没有比 dense 更好**；深度只用作近 / 远先验，和物体尺寸或精度无关。代码未见。

### C. wrist camera 价值的研究

| 论文 | 结论 | 状态 |
|---|---|---|
| Hsu et al., ICLR 2022 (2203.12677) | 手部视角持续提高训练效率和 OOD 泛化，前提是手部视角里有足够的任务信息；否则需要第三人称视角，但它会损害泛化 | VERIFIED (abstract) |
| Fisheye study, CVPR 2026 (2603.02139) | 研究 wrist fisheye：宽 FOV 有助于定位，但收益取决于场景复杂度；跨相机迁移会失败 | VERIFIED (abstract) |
| AMP (2607.10706) MimicGen ablation | 去掉 in-hand 相机：stack 90 → 88，hammer 88 → 74，coffee 78 → 64 | VERIFIED (full text) |
| EyeRobot 2.0 / FoveaVLA | wrist 被遮挡时 Ego+Wrist 只有 22 %；π0.5 把 wrist 置零后为 0 %（**说明它依赖 wrist，不说明 wrist 不需要**） | VERIFIED (full text) |
| AV-ALOHA | Static+Wrist 在 ThreadNeedle 上（22）比 Static（30）还差，说明加相机不一定有益 | VERIFIED (full text) |
| RW 自己的 P2 | MimicGen Threading 里 wrist 相机根本看不到针杆 | 本项目 RESULTS.md |
| CoLA-Flow (2601.23087)、2503.02587 等 | 只见过搜索摘要 | UNVERIFIED |

**总结：** 没有一篇在**同 token 预算**下比较"wrist vs 第三视角 fovea"并测 mm 级任务。wrist 的价值取决于任务，最关键的是遮挡情况；这一点各篇说法一致。

### D. 小物体 / 分辨率理论

#### D1. *Why VLMs Miss Small Objects, and When Zooming In Is Safe*（Shi, Gan, Jiang）
- **日期 / venue：** arXiv 2610.09313，2026-10-07，cs.CV，未写 venue。VERIFIED (full text，前约 36 %)
- **主张：**
  - 定义 S = m·s / t，即物体一边跨多少个视觉 token（m 是物体原生像素尺度，s 是缩放，t 是 token 像素宽）。
  - 整图塞进 N 个 token 时，S 的上限 ∝ √N，所以**预算翻倍，S 只增加约 41 %**。
  - 要在 S* 下覆盖整张图，代价约为 WH·S*²/(κ²m²)，和模型无关。
  - 安全分块的条件：不缩小，相邻块至少重叠一个物体宽度。
- **证据：** 约 177k 次请求、797 张图、8 个 VLM；受控图像上 40 个预测排序无一违反；构建图纸上召回最高 +0.28。
- **判定：** 在 VLM 检测这个范围内 SUPPORTED。**只测检测召回**：命中判据是落在 m/2 半径内，**没有测定位精度**。完全没有涉及机器人。
- **对 RW 的价值：** 这里的 S 和 RW 的"点数 / 每物体宽度"、D 实验的"像素宽 S 曲线"是同一个量。√N 律相当于点云 FPS 下"表面 w²、线 w"密度律的 2D 版本。

#### D2. Action Map Policy (AMP)（Huang et al.）
- **日期：** arXiv 2607.10706，2026-07-12。VERIFIED (full text)
- **分辨率 ↔ 平移精度理论表（argmax 像素量化 + 三角化）：** 96 px 对应 2.33 mm，128 px 对应 1.75 mm，224 px 对应 1.00 mm，512 px 对应 0.44 mm。
- **注意：** 这只是**量化下界**，不是实测成功率；论文没有做分辨率与成功率的 ablation。
- MimicGen threading-d2：AMP 30 %，DP 26 %（100 demo，50 次测试）。
- **对 (ii)：** 这是本轮唯一把"像素"和"mm"直接联系起来的表。按 RW 当前 128 px 的输入，可以写成"约 1.75 mm/px 量级"，前提是假设和 AMP 的相机几何一致（UNVERIFIED）。

#### D3. The Last Visible Pixel / FineSightBench（Li et al., 2606.07861）
- VLM 感知准确率在约 12 px 时趋于饱和。VERIFIED (abstract)

---

## 3. 三个具体问题

### (i) 有没有在**固定预算**（再分配）而不是增加预算下取得增益？

| 工作 | 同预算对照 | 结果 | 任务精度 | 可信度 |
|---|---|---|---|---|
| Look-Focus-Act | Coarse 20 vs Fov-UNet 20 token | ThreadNeedle 48 → 74、66 → 92；PegInsertion 持平 | sim，cm 级间隙 | 中低：best-of-10，n=50，单种子，gaze 来自人眼监督 |
| Eye, Robot | 4×224 crop vs 1×448 | E-Stop 误差 6.4 → 4.4 cm | cm 级 | 中低 |
| FoveaVLA | 4 stream vs 4 stream | 41.7 → 70.8 | 粗 | 中：n=12/组 |
| GridS | 16 vs Random-16 / Top-K-16 | 87.8 / 90.5 → 96.0 | LIBERO（K=1 就够） | 中，但 benchmark 无法区分 |
| VLA-Pruner | 同保留率 vs 其他剪枝 | 12.5 % 时 55–63 → 89 % 相对 | LIBERO / SIMPLER | 中高（效率） |
| DepthCache | 同 ρ vs 统一比例 | 79.4 → 97.6 | LIBERO | 中高（效率） |

**结论：** 同预算下"分配方式重要"已经被多次证明，尤其是在激进压缩的区间，例如 12.5 % 保留或 16 个 token。**但所有证据都属于下面三种之一：**
- 对照是"均匀 / 随机 / 语义剪枝"，而不是"dense 全预算"；
- benchmark 已经饱和，或者任务是粗精度；
- gaze 带了额外监督。

只有 Look-Focus-Act 在 sim 里**用更少的 token 打赢了 dense**，而它的真机结果反过来了。**"在 mm 级任务上，同预算再分配优于均匀分配"仍然是开放问题。** 这和 HANDOFF 的 H1 以及 Phase 4 的"固定预算 token re-layout"相符。

### (ii) 实际测了哪些 mm 级精度任务？

| 任务 | 尺寸 | 来源 | 状态 |
|---|---|---|---|
| AV-ALOHA / LFA ThreadNeedle | 20×20 mm 截面穿 30×30 mm 孔，单边 5 mm | gym_av_aloha XML | VERIFIED (code) |
| AV-ALOHA / LFA PegInsertion | 20 mm 方销，孔内约 36 mm | 同上 | VERIFIED (code) |
| AVR screwdriver | 头 5 mm，孔 7.5 mm，直径间隙 2.5 mm | 论文正文 | VERIFIED (full text)；**成功率只在图里** |
| RVT-2（LITERATURE §6b） | 8 mm / 16 mm peg（间隙未给） | — | VERIFIED（他人已读） |
| EyeRobot 2.0 | 吸管完全插到底、笔帽摩擦配合、拉链离边 1 cm 以内 | 定性描述 | VERIFIED (full text) |
| GridS ALOHA Insertion | gym-aloha 的 peg / socket（尺寸未查） | — | UNVERIFIED |
| AMP | 只有理论 mm/px 表 | — | VERIFIED (full text) |

**结论：没有一篇报告"成功率随容差 (mm) 变化"或"成功率随每物体宽度的 token 数变化"的曲线。** 本分支里所谓的"高精度"多数是 cm 级。RW 要做的"thin wire、small hole"实验在这里没有现成先例。

### (iii) 有没有把分配和 3D 几何或深度联系起来？

- **EyeRobot 2.0：** 3D 注视点由 vergence 和距离决定，动作放在 fixation 坐标系里。最强的 3D 联系，但分配本身仍是 2D 金字塔，注视误差约 3.5 cm，而且是物体级。
- **DepthCache：** 深度 → 每区域的合并比例（近处保留）。这是唯一"按深度分配 token 预算"并做了同预算对照的工作，但目标是效率。
- **ActiveVLA / RVT-2：** 在点云上重渲染虚拟相机并 zoom ×4，相当于 3D 的 crop，属于 keyframe 策略，而且增加了预算（ActiveVLA 推理 0.26 → 0.53 s）。
- **FoveaVLA：** 深度只作为图像 stream，裁剪框完全是 2D。
- **AMP：** 多视角三角化，给出像素和 mm 的理论关系，但它不是分配方法。

**缺口：** 没有一篇用"物体的物理宽度 w(mm)、相机距离 z、焦距 f"去推每物体宽度的像素 / token 数，再据此分配预算（例如在近处或细物体上加 fovea）。也没有一篇把 2D token 分配和 3D 点分配放在同一个框架里比较。RW 已有的东西正好对得上：P1 的 w² / w 密度律，D 实验里"≤4.5 px 存活率 0–10 %、≥7.6 px 存活率 76–94 %"的 S 曲线。把它们和 2610.09313 的 S 统一成"每物体宽度的采样数"，是一个干净的贡献点。

---

## 4. 已确立 vs 未解决

**已确立（多篇独立证据，但都在粗精度任务上）：**
1. 激进压缩时（≤约 15 % token），"选哪些"比"选多少"更重要。证据：VLA-Pruner、GridS App. F、DepthCache 的同预算对照。
2. foveation 能把 ViT 计算降一个数量级，同时在粗任务上不掉点。证据：LFA Table II、Eye Robot、EyeRobot 2.0 项目页的说法（10 倍以上 token）。
3. wrist 相机的价值取决于任务，遮挡是主要失效模式。证据：Hsu 2022、EyeRobot 2.0、RW 的 P2。
4. 对 VLM 检测来说，"每物体一边的 token 数" S 决定召回；整图预算翻倍只让 S 增加 √2。证据：2610.09313。

**未解决：**
1. **mm 级任务上，同预算的 foveation / 再分配是否优于 dense 或均匀分配？** 唯一的正面证据（LFA sim）间隙为 5 mm，真机结果反转。
2. **增益来自"fovea 位置放对了"还是"有多分辨率结构"？** 所有论文都缺固定中心 / 随机 / oracle gaze 对照。
3. **foveation 替代 wrist 的结论在 token 和分辨率对等时是否成立？** 目前 baseline 都是 224–256 px，fovea 用的是原生高分辨率。
4. **成功率随每物体宽度 token（或点）数变化的曲线**，在操作策略上没有人测过。
5. **2D token 分配和 3D 点分配谁更省？** 两者没有在同一任务、同一预算下比较过。
6. 已有的"精度"benchmark 本身有问题：LIBERO 用 K=1 就够；AV-ALOHA 的任务是 cm 级。需要一个间隙可以调的任务。

---

## 5. 值得复现的 1–3 个结果（RTX 4060 8 GB）

### R1（首选）：Look-Focus-Act sim ThreadNeedle，补上同预算的 gaze 对照，并缩小孔径
- **复现内容：** Coarse(20) vs Fov-UNet(20)。论文值为 48 / 74（无预训练）、66 / 92（MAE）。
- **新增对照（论文没有）：**
  - Fov 固定在图像中心；
  - Fov 随机 gaze；
  - Fov 用 sim 物体位姿投影出的 oracle gaze（需要读 `thread_needle_env.py` 里的针 / 墙位姿）。
  - 可选：把 `task_thread_needle.xml` 的孔从 30 mm 缩到 24 或 22 mm，先测已有 demo 回放的成功率，再筛 demo。这样就得到一条"成功率随间隙变化"的曲线。
- **发布状态：**
  - 训练代码（四种策略）、gaze 模型、MAE ViT、HF 数据集（ThreadNeedle 200 条）都已发布，MIT 许可。VERIFIED (code)
  - 配置：`train=short` 为 30k 步、batch 64、每 3k 步评估、AMP。
  - eval 每次 50 个 episode，含 iid / 干扰物 / 随机光照三种条件。
- **可行性：**
  - Coarse / Fov 训练约 4 GB（论文 Table I，batch 64），可以放进 8 GB。Fine 要 21 GB，必须把 batch 降到约 16 并做梯度累积，或者直接引用论文值。
  - 时间 **UNVERIFIED 估计**：论文 GPU 上约 124 ms/步，换到 4060 每次训练约 2–4 h；再加 10 次 × 50 rollout 的评估。WSL 下 MuJoCo 可能只能走 CPU 的 llvmpipe（见 RESULTS P3），评估会更慢。
  - 4 个条件 × 2 个种子，大约 1.5–3 天单卡时间，低于 24 GPU-h 的单次门槛，但总量要先问 RW。
  - 数据集大小未完全核实：只看到部分文件约 0.4 GB，全部 6 路相机外推约 4 GB 以上。
  - 依赖：LeRobot pinned 483be9a、Python 3.10、FFmpeg 7.1.1；代码默认用 `MUJOCO_EGL`。
- **能回答的问题：** 直接回答 (i)（同 20 token，位置是否重要）和 (ii)（间隙缩小后 fovea 的优势是增大还是消失）。和 RW 的 3D 点分配问题完全同构。

### R2：在 LeRobot ACT / Diffusion 上做 GridS，比较同 K 的分配方式
- **内容：** 在同一个精细 sim 任务上（R1 的 ThreadNeedle，或 gym-aloha Insertion），用同样的 K（如 16），比较四种分配：GridS 学到的坐标、均匀 avg-pool 到 4×4（**论文缺的对照**）、Random-K、Top-K（按注意力）。
- **发布状态：** Grid-Sampler 仓库 README 说 LeRobot fork 已接入 ACT / Diffusion 等。实际能否运行 UNVERIFIED；X-VLA 版本还没发布。
- **可行性：** ACT（ResNet18）在 8 GB 上没有问题。π0 / π0.5 版本（JAX、3B）**不可行**。
- **能回答的问题：** 论文里最关键的"同 K 均匀池化"对照。

### R3（零训练，几小时 CPU）：把 RW 的任务换算成"每物体宽度的 token / 像素数"
- **内容：** 按 2610.09313 的 S = m·s/t，给 MimicGen Threading / Square（Adapt3R 的 128 px 输入、32×32 特征网格）和 AV-ALOHA ThreadNeedle（288 px 输入、16 px token、fovea 32 px）计算针、孔、环在各相机里的 S，叠加到 P1 的点数和 D 的 S 曲线上。
- **价值：** 一张图同时覆盖 2D token 和 3D 点两种预算，解释为什么 Adapt3R 对 p 不敏感（P2）。也给 R1 的缩孔变体选间隙提供依据。

**不建议在笔记本上复现：** FoveaVLA（8×H100，无代码）、EyeRobot 2.0（无代码）、AtVLA（π0 3B + LoRA，无代码）、DepthCache（π0.5 3.3B，无代码）、GridS 的 π0 版本。

---

## 6. 对 RW 项目的含义（建议，非决定）

1. **相关工作的定位：**
   - 2D 这一支已经证明"同预算下分配方式重要"，但只在粗任务或饱和 benchmark 上。
   - RW 的贡献可以写成三点：mm 级、可调间隙、3D 点预算，以及传感和采样两部分损失分开报告。
   - 引用 LFA 时要同时报告它真机 Toothbrush 24 → 18 的反转，以及 ThreadNeedle 只有 5 mm 单边间隙。
2. **H3（保留 wrist）：** EyeRobot 2.0 和 FoveaVLA 的反例都依赖分辨率不对等和遮挡场景。RW 可以把"同像素 / 同点预算下，wrist 和第三视角 fovea 哪个更好"作为 H3 的严格版本。在 Square 上测，因为 Threading 的 wrist 看不到针（P2）。
3. **H1：** 2D 的证据支持"在低预算区间分配才重要"。所以 RW 的 N 扫描要包含很低的预算（例如 N=128，在 Adapt3R 去掉 hand crop 之后）；否则会像 Adapt3R Table 17 那样曲线平坦。
4. **评测协议：** 不要报告 best-of-N checkpoint，至少用 3 个种子并报告置信区间。本分支几乎每篇都在这一点上偷懒。

---

## 7. 阅读日志与未核实项

**读过全文（arXiv HTML）：** 2409.17435、2507.15833 (v3)、2506.10968、2503.01439、2610.03710（含针对性复查 §3.1 和 Table 2）、2610.20064、2605.11817（含 App. E / F / G / J）、2608.02197、2603.28740、2511.18950、2511.16449（前约 70 %）、2603.10469、2607.10706、2601.08325（约 90 %）、2610.09313（前约 36 %）。

**只读摘要：** 2203.12677、2603.02139、2606.07861、2609.21621（和本分支无关，略）、2606.30113（是动作 tokenizer，无关）。

**读过的代码 / 页面：**
- github.com/Soltanilara/giava：README、`experiments.txt`、`configs/default.yaml`、`train/short.yaml`、`train/default.yaml`、`policy/foveated_vit_policy.yaml`、`task/av_aloha_sim_thread_needle.yaml`
- github.com/Soltanilara/gym_av_aloha：README、`task_thread_needle.xml`、`task_peg_insertion.xml`、`thread_needle_env.py`
- github.com/kerrj/eyerobot2
- github.com/Fediory/Grid-Sampler
- lara-soltani.com 上的 giava 和 av-aloha 项目页、eyerobot2.github.io
- HF `iantc104/av_aloha_sim_thread_needle` 文件列表（部分）

**未核实 / 待办：**
- [ ] LFA 实际用了 100 还是 200 条 ThreadNeedle demo；种子数；Table I 用的是什么 GPU。
- [ ] AVR 真机的每任务数字（Fig. 8 里）和评估次数：需要看 PDF 图。
- [ ] GridS 的 LeRobot ACT / Diffusion 接入是否真能用；gym-aloha Insertion 的间隙尺寸。
- [ ] Eye, Robot（v1）的代码是否已发布。
- [ ] FoveaVLA 每路 stream 的 token 数（推算为 256）；π0.5 wrist baseline 用了几路 stream。
- [ ] CoLA-Flow、2503.02587 等 wrist 消融：只见过搜索摘要，UNVERIFIED。
- [ ] "Policy-based Foveated Imaging and Perception"（2606.02565，追踪任务，不是操作）：只见过搜索摘要，未读。
