# Related work：已有工作具体覆盖了什么

**类型：现状** · 最后更新：2026-11-02（§11 为 2026-10-23 补充） · 关联：[研究思路](IDEAS.md) · [Gap 与机会](GAPS.md) · 深读笔记 [lit/](../lit/README.md) · 2026-10-15 的旧综述 [history/LITERATURE](history/LITERATURE.md)、[history/LIT_REVIEW](history/LIT_REVIEW.md)。

**当前结论**：任务/动作驱动的局部采样（FlowRAM）、主动或 foveated 注视（EyeRobot 2.0、FoveaVLA）、学习观察位置（Observe Then Act）、直接双目特征（StereoPolicy）都已有直接前作；"精细"在多数前作中仍是厘米级间隙或定性描述。我们能补的是可度量的精度条件与更公平的对照，而不是宽泛的"首次"。

范围：保留与讨论中的表示、信息分配、预测和 sensing 直接相关的工作，不追求通用机器人文献大全。不同任务的成功率不能横向当作排行榜。

## 1. 来源、核实程度与比较入口

- **原文片段核实**：本次讨论中读到原文方法、实验或局限对应部分；不意味着完整审稿或代码复现。
- **摘要/项目页核实**：支持方法概述，不据此写详细因果结论。
- **沿用 repo 文献笔记**：本次读取已有综述，保留出处；未逐条重新核原文。数值进入正式报告前应回原始论文核对版本与表格。
- 首发日期与会议年份分开记录；不把预印本统一当成已发表论文。
- 本 repo 的独立实验见 [IDEAS §4](IDEAS.md#4-已完成实验提供了什么线索)；它们与论文作者报告的结果分开。

| 问题 | 优先阅读 | 直接关系与边界 |
|---|---|---|
| 重建是否解决操作相关几何失真 | Robo3R；StereoPolicy | 前者是 motivation 来源；后者比较显式深度与直接双目特征 |
| 采样和编码顺序是否影响信息保留 | Ren et al.；Point Cloud Matters；Adapt3R；Attention-DP3；Fourier-IL / R3D（见 lit/B） | 是 LoD 的直接对照来源，不自动证明精细容差任务有效 |
| 按动作需求收窄 3D 感知范围 | FlowRAM | 与"按动作需求分配几何细节"最接近的先例 |
| 如何局部细化 | RVT-2；ActiveVLA | 已有几何上的聚焦，不等于新测量 |
| 从 sensor 直接到可用特征 | StereoVLA；StereoPolicy | “不先生成点云”已有先例 |
| 按语义还是动作需求选信息 | AFP；MWM；FocusVLA；GridS | 分别改变监督、预测目标、attention 传播、特征采样 |
| 时序、不确定性和空间选择 | AHEAD | 已直接组合多个想法；重点是动态物体和延迟 |
| 接触操作需要什么表示 | ContactWorld；OmniVTA | 提供 WM 中的受控表示比较和接触预测方法 |
| 缺信息时如何重新 sensing | AVR；EyeRobot 2.0；FoveaVLA；Observe Then Act；MS-MEM | 视角/变焦/虚拟注视或操作解遮挡；任务目标各有范围 |
| 精细操作是否必须精细视觉 | InsertAnything | 用目标位姿 + 指尖力完成小间隙插入；控制与反馈能替代部分视觉精度 |
| 感知动作本身的预测 | AW4RE | 方法相关，但实验不属于精细 manipulation |
| 表示如何接入 VLA/WAM | GeoVLA；Spatial Grafting；DreamZero | 说明接口和预测路线；暂不作为本项目主攻方向 |

## 2. 原始 motivation 与 LoD 的直接前作

### Robo3R — Enhancing Robotic Manipulation with Accurate Feed-Forward 3D Reconstruction

- **来源与日期**：[论文](https://arxiv.org/abs/2602.10101)；2026-02-10 首发，repo 笔记核到 v2（05-02）、RSS 2026。详细核查见 [A1](../lit/A1_robo3r.md)。
- **做什么**：用 RGB 与机器人状态预测度量尺度、机器人坐标系中的几何；分离机器人/物体/背景的输出，并估计相机与尺度相关量。
- **关键点**：将机器人状态与前馈重建结合，试图在困难感知条件下提供可用于操作的几何。论文确实提出细物体重建和下游操作提升的 claim。
- **证据**：原综述记录 Insert Screw 为深度输入 7/16、Robo3R 15/16；另有细物体定性图。Table I 有同数据微调的 MapAnything 基线。
- **边界**：同数据微调基线未覆盖全部下游；几何、前景分离和训练数据的贡献不能由总结果完全分开。1.5 mm claim 不等于已经有充分的细结构定量验证。
- **与我们关系**：motivation 与可替换感知模块。LoD 对它的后处理不自动提高它预测几何的准确性。E05 的测试集分析是我们自己的补充，不是论文作者结果。
- **核实状态**：身份摘要本次核对；方法/表格沿用 A1，局部指标参照 E05。

Robo3R 的背景可按两组理解：VGGT/π3/MapAnything 等提供前馈重建基础；深度与双目方法提供困难材质/几何的感知对照。不能将所有被引论文都称作“证明精细操作 gap 的前作”。完整被引关系、逐句 claim 和表格审计仍以 [A1](../lit/A1_robo3r.md) 为入口。

### Ren et al. — Learning Generalizable 3D Manipulation With 10 Demonstrations

- **来源**：[论文，2024-11](https://arxiv.org/abs/2411.10203)；[已有核查](../lit/B_pointcloud_sampling.md)。
- **做什么**：在 3D 操作学习中按类别分配点数，避免大面积背景占满预算。
- **关键点**：用语义类别改变点预算分配，是原始 LoD 必须面对的简单直接前作。
- **证据**：repo 笔记记录 MetaWorld 10 个任务、10 demos 下类别等量采样优于均匀采样（97.6 vs 61.4）。
- **边界**：不是精细容差 sweep；语义来源和特权信息须公平处理。不能将整体改进全部视为物体内部细节的作用。
- **关系/状态**：固定预算下的重要 baseline；沿用 repo 核查，正式引用数值前复核原表。

### Point Cloud Matters / OBSBench

- **来源**：[论文，2024](https://arxiv.org/abs/2402.02500)；[已有核查](../lit/B_pointcloud_sampling.md)。
- **做什么**：比较操作学习中的观测表示和处理方式，包括采样与特征编码的顺序。
- **关键点**：先编码再采样可能保留先采样会删掉的信息；应检查信息损失发生在哪个环节。
- **证据**：已有笔记报告 encode-then-sample 优于 sample-then-encode。
- **边界**：顺序与编码设计可能共同变化；不是对真实传感误差或精细接触的普遍结论。
- **关系/状态**：支持重新审视 sensor→representation 管线；沿用 repo 笔记。

### Adapt3R 与几何启发式采样

- **入口**：[点云采样综述](../lit/B_pointcloud_sampling.md)、[原分析](history/ANALYSIS.md)、[E02 审计](../../experiments/E02_mimicgen_audit/REPORT.md)。
- Adapt3R 用特征空间采样组织点云信息；已有点数消融趋于平坦，但我们观察到默认 Threading 管线在采样前就损失关键部件。因此“点数曲线平”不直接证明细节无用。
- Hybrid FPS 等曲率/密度启发式是先例；原分析指出其采样贡献的独立消融有限。它与我们部分几何权重重叠，不能据此否定整个资源分配问题，也不应忽略其已有实现。
- **状态**：沿用已有文献核查；不在此重复通用点云压缩论文列表。
- **本地代码事实**（`third_party/Adapt3R`，2026-10-19 核对）：默认 `hand_frame: true`、`xyz_proj_type: nerf`；先在完整 RGB 上提 CLIP layer1 + FPN 特征，再裁剪并把被裁点的特征置零（`adapt3r.py:171-218`）。因此保留下来的点的图像特征仍可能携带被裁部件的信息。

### Attention-DP3 — Spatially Object-aware 3D Diffusion Policy via Geometry-aligned Attentional Conditioning

- **来源**：[论文](https://arxiv.org/abs/2609.13318)，2026-09-10；arXiv comment 注明 ECCV 2026。
- **做什么**：Grounding DINO + SAM2 文本 mask 投到 3D 点，附加 targetness、目标内显著性、backgroundness 三个逐点通道，经编码后 FiLM 条件化 DP3。**点集与坐标不变。**
- **证据**：MetaWorld 0.669 → 0.726，实物 SO101 0.52 → 0.73（作者报告）。
- **关系/状态**：与我们的 `w_task` 用同一信号，但用于条件化而非分配，是"用 mask 做条件 vs 把点数花在 mask 上"的天然对照。全文核实（[history/LITERATURE §2](history/LITERATURE.md)）。

### FlowRAM（完整标题进入正式引用前再核）

- **来源**：[论文](https://arxiv.org/abs/2506.16201)，CVPR 2025。
- **做什么**：Dynamic Radius Schedule 在生成过程中把点云感知范围从全场景逐步收窄到预测末端/任务区域。
- **证据**：作者报告在高精度 RLBench 任务上约 +12%。
- **边界**：RLBench 的"高精度"未给出 mm 级容差；收窄范围与其他模块的贡献需看原文消融。
- **关系/状态**：最接近"按动作需求分配几何细节"的先例，G1/G2 不能再把这一宽泛想法当空白。仅摘要/正文由检索 agent 阅读，未逐表核对。

### RVT-2 与 ActiveVLA：局部聚焦已有实现

- **RVT-2**：[论文，2024-06 / RSS 2024](https://arxiv.org/abs/2406.08545)。从粗定位出发，在局部重新渲染已有 3D 信息，进行更精细动作预测。关键是多阶段局部视图；已有综述记录移除多阶段会降低平均成功率。平均消融不等于已隔离毫米级插入收益。
- **ActiveVLA**：[论文，2026-01](https://arxiv.org/abs/2601.08325)。结合视图选择与局部聚焦。与我们直接相关，但需区分视图选择、放大和其他模块的贡献。
- **共同边界**：在已有点云上重新渲染与获得新 sensor measurements 不同。不要把“虚拟 zoom”写成真实增加光学分辨率。
- **关系/状态**：局部细化的直接比较对象；沿用 [coarse-to-fine 核查](../lit/C_coarse_to_fine.md)。Act3D、VIHE、3D Diffuser Actor 等细节保留在该文件，不另抄成冗长列表。

## 3. 从 sensor 到 representation，以及几何如何进入策略

### StereoVLA — Enhancing Vision-Language-Action Models with Stereo Vision

- **来源**：[论文，2025-12-26 首发](https://arxiv.org/abs/2512.21970)。
- **做什么**：融合双目差异中的几何特征与单目语义特征，再用于 VLA；加入交互区域深度估计辅助任务。
- **关键点**：可以直接使用双目特征，并用任务局部的几何监督帮助学习。
- **证据**：作者报告双目任务与相机位姿变化下的操作收益。
- **边界**：不应把“使用深度辅助监督”描述为完全不需要几何信息；辅助 loss 关注局部也不等于推理时自适应分配测量预算。
- **关系/状态**：sensor→representation 的直接前作；摘要/作者页面核实，具体训练监督和数值需继续读对应版本。

### StereoPolicy — Improving Robotic Manipulation Policies via Stereo Perception

- **来源**：[论文，2026-05 首发](https://arxiv.org/abs/2605.09989)；[全文](https://arxiv.org/html/2605.09989)；[repo 记录](../lit/A2_geometry_depth.md)。
- **做什么**：让操作策略使用双目感知特征，减少显式深度估计再转成点云带来的中间瓶颈。
- **关键点**：双目观测中对操作有用的信息，未必需要先压成单一确定深度图。
- **证据**：仿真 ToolHang（100 demos，3 seeds）：StereoPolicy-DP 94 ± 1.9；RGBD-3DDA 用仿真完美深度 84 ± 1.6；FoundationStereo 深度 + 3DDA 28 ± 2.8（Table 2/3；FS 一行只在较新版本中）。真机 5 任务平均 StereoPolicy 59%（Table 1），是另一组实验。均为同篇比较，不是跨论文排行榜。
- **注意**：94 与 84 的策略头不同（DP vs 3DDA）；84→28 可能部分来自"完美深度上训练、FS 深度上测试"的不一致（[lit/A2 §C-1](../lit/A2_geometry_depth.md)）。延迟：FS 深度路线约 1008 ms，StereoPolicy 约 698 ms（Table 3）。
- **边界**：GT→预测深度差距说明该设置对深度误差敏感；不能单独区分全部感知/训练分布因素，也不能证明 latent 在所有任务优于几何。
- **关系/状态**：直接回应“管线步骤是否过多”；全文与已有核查可追溯，数值沿用对应 repo 版本记录。

### GeoVLA — Empowering 3D Representations in Vision-Language-Action Models

- **来源**：[论文，2025-08-12](https://arxiv.org/abs/2508.09071)。
- **做什么**：图像/语言经 VLM 编码，深度转点云后独立编码，再交给 3D-enhanced action expert。
- **关键点**：显式几何可作为单独通路补充语言视觉特征。
- **证据/边界**：作者报告仿真和实物的高度、尺度、视角泛化收益；这些不等同于毫米级局部采样的证明。
- **关系/状态**：显式几何路线的接口参考；摘要核实。本笔记不沿用未在此核实的更具体结构描述。

### Spatial Grafting — Grounding 3D Features for Flow-Matching Robot Policies

- **来源**：[论文，2026-09-28](https://arxiv.org/abs/2609.35249)。
- **做什么**：把冻结重建特征绑定到度量尺度、机器人相对的几何位置，再通过 cross-attention 接入 flow-matching action expert。
- **关键点**：重建特征如何变成动作可用的空间信息，本身是可研究的模块。
- **证据/边界**：作者在多种 VLA/WAM、仿真和实物平台上验证；仅凭模型覆盖面不能判定其解决了局部测量精度，仍需核输入几何与基线的对等性。
- **关系/状态**：对应暂缓主攻的“保留的细节是否被策略使用”；原始摘要核实。

## 4. 语义与动作驱动的信息选择

### AFP — Artificial Foveated Perception for Mitigating Shortcut Learning in Robotic Foundation Models

- **来源**：[论文](https://arxiv.org/abs/2607.10655)；2026-07-12 首发，v3 10-12；页面注明 CoRL 2026。
- **做什么**：用图像和语言预测任务相关物体、机器人与动作关键区域的 mask；微调时作为 grounding 监督，推理时不再调用 AFP。
- **关键点**：约束策略学习应使用什么视觉证据，减少背景捷径。
- **证据**：多种机器人基础模型的仿真及 π0.5 实物扰动泛化实验。
- **边界**：主要是训练监督，不是推理时增加局部 token、点数或新测量。
- **关系/状态**：语义/任务区域引导的直接先例；v3 摘要核实。

### MWM — Mask World Model: Predicting What Matters for Robust Robot Policy Learning

- **来源**：[论文](https://arxiv.org/abs/2604.19683)，2026-04-21 首发、v2 04-22；[ICML 2026 proceedings](https://proceedings.mlr.press/v306/lou26a.html) 标题为 Predicting What Matters: Robust Generalist Robot Policy Learning via Future Semantic Mask。
- **做什么**：用视频 diffusion 架构预测 semantic mask 演化，并结合 diffusion policy。
- **关键点**：选择预测目标，让模型更多学习结构与交互，减少纹理/背景干扰。
- **证据**：LIBERO、RLBench 与实物鲁棒性实验。
- **边界**：语义轮廓不是完整局部几何；它是否足以表达孔内部、接触间隙等，要另外验证。这是我们的适用性问题，不是作者已经证明的失败。
- **关系/状态**：把“保留什么信息”放到 WM 训练目标的直接例子；摘要、作者 repo 与 proceedings 核实。

### FocusVLA — Focused Visual Utilization for Vision-Language-Action Models

- **来源**：[论文全文](https://arxiv.org/html/2603.28740)，2026-03-30，所读 v1。
- **做什么**：用 cascaded attention 使动作特征分别查询视觉信息；按动作查询—视觉 key 的分数保留 top-K，另用通道 gate 抑制噪声。
- **关键点**：动作生成过程直接参与视觉信息的筛选。
- **证据**：LIBERO、RoboTwin 和实物实验，以及结构/特征使用方式的消融。
- **边界**：action-query attention 不能直接当作测量价值；它仍可能受当前模型偏差影响。筛选已有特征不增加原始证据。
- **关系/状态**：动作引导分配的直接前作；方法公式与实验结构片段核实。

### GridS — See What Matters: Differentiable Grid Sample Pruning for Generalizable Vision-Language-Action Model

- **来源**：[论文全文](https://arxiv.org/html/2605.11817)，2026-05。
- **做什么**：全局图像特征预测少量连续坐标，在已有特征网格中双线性采样并加入位置编码；通过动作学习目标联合优化。
- **关键点**：下游任务梯度可训练“在哪里取特征”，无须额外 attention 真值。
- **证据**：所读版本 LIBERO 表中 π0 dense 为 94.4%，GridS-16 为 96.0%；π0.5 dense 为 96.7%，GridS-16 为 97.7%；另有 ALOHA 和实物测试。
- **边界**：坐标预测依赖图像全局特征，动作监督不等于显式给定候选动作；插值不创造传感器未测到的细节。LIBERO 平均收益不能替代精细容差评测。
- **关系/状态**：学习式采样的直接 baseline；方法和主表片段核实。旧综述“都没有超过 dense”的概括不适用于这里的表格。

## 5. World Model、时间、不确定性与接触

### AHEAD — Intercepting the Future: Latent-Space Predictive World Model for Dynamic VLA Manipulation

- **来源**：[论文 v2](https://arxiv.org/html/2606.02486v2)；2026-06-01 首发、10-03 修订；页面注明 CoRL 2026。
- **做什么**：在冻结 VLA 前预测未来 patch tokens；语言与运动显著性选区域，光流速度/加速度提供条件，多样本差异控制 rollout 何时停止。
- **关键点**：空间上预测哪里、时间上预测多远和不确定性联合决定计算分配。
- **证据**：20 个动态仿真场景、5 类实物动态任务，含传送带与拦截。
- **边界**：目标是独立运动和延迟补偿；短时运动近似有条件限制。预测分歧主要反映模型采样及速度扰动，光流系统性错误仍可能造成一致地预测错。作者明确讨论此问题。
- **关系/状态**：时空自适应 WM 的直接前作；方法、实验、局限片段核实。不能再笼统声称“尚无人组合时间、不确定性和局部预测”。

### ContactWorld — What Representations Matter for Vision-Tactile Latent World Models in Contact-Rich Manipulation

- **来源**：[论文 v3](https://arxiv.org/abs/2606.13877v3)；2026-06-11 首发，09-24 修订；[全文](https://arxiv.org/html/2606.13877)。
- **做什么**：固定 WM、训练与规划框架，比较视觉与触觉表示，覆盖 12 个接触任务。
- **关键点**：直接研究表示的空间结构、运动连续性和预测稳定性，而不只报告重建质量。
- **证据**：仿真平均规划成功率腕部 RGB 20.7%、正面 RGB 22.0%、点云 32.1%、点云+触觉力场 36.1%；实物部分为 6 任务、2 平台、3 触觉系统、900 次试验。
- **边界**：结论限定所测架构/任务；不同硬件的表示与传感器力学没有完全解耦，复杂连续接触任务的推广仍待检验。
- **关系/状态**：支持“表示仍影响接触操作”的直接近期证据；不证明我们的 LoD 有效。方法、结果与局限片段核实。

### OmniVTA — Visuo-Tactile World Modeling for Contact-Rich Robotic Manipulation

- **来源**：[论文](https://arxiv.org/abs/2603.19201)，2026-03-19 首发，所读 v3 08-10；[项目](https://mrsecant.github.io/OmniVTA/)。
- **做什么**：预测短期视觉与触觉演化，以预测接触状态调节模态融合，使用触觉反馈修正动作；包含 OmniViTac 数据集。
- **关键点**：未来接触状态参与决定使用什么信息。
- **证据**：擦拭、剥离、装配等接触操作；有预测触觉、融合 gate 等消融。所读消融中 gate 相对直接融合进一步改善平均成功率。
- **边界**：调节模态权重不等于主动选择触碰位置或传感动作；预测、策略和反馈各自贡献应分开。
- **关系/状态**：交互阶段驱动的信息使用及多模态 WM 的直接前作；方法与消融片段核实。

### DreamZero — World Action Models are Zero-shot Policies

- **来源**：[论文](https://arxiv.org/abs/2602.15922)，2026-02-17；[作者代码](https://github.com/dreamzero0/dreamzero)。
- **做什么**：基于视频生成 backbone 联合预测未来视频和动作，用时空先验支持任务/环境泛化。
- **关键点**：提供将预测与动作结合的 WAM 路线。
- **证据/边界**：作者报告实物泛化与跨 embodiment 结果；这些不直接隔离局部细节或 sensing 分配的贡献。
- **关系/状态**：框架参考，不作为“精细局部感知问题已经解决”的证据，也不代表我们需要采用其模型规模；摘要与作者 repo 核实。

## 6. 信息缺失时获取新观测

### AVR — Active Vision-Driven Precise Robot Manipulation with Viewpoint and Focal Length Optimization

- **来源**：[论文 v4](https://arxiv.org/abs/2503.01439v4)；2025-03-03 首发，09-26 修订。
- **做什么**：双臂系统结合头部追踪的云台视角控制与电动光学变焦；仿真插件用 ROI 视角变化、裁剪与超分辨率增强数据。
- **关键点**：改变观察方向与目标成像尺度，直接服务操作。
- **证据**：作者报告仿真与实物成功率提升及遮挡/环境变化实验。
- **边界**：真实光学变焦、仿真裁剪和生成式超分不是同一种信息获取；遥操作视角控制也不等于已学习自主 sensing 决策。
- **关系/状态**：硬件 sensing 的直接前作；v4 摘要核实。暂不沿用旧版本混杂的“精度百分比”表述。

### MS-MEM — Multi-Skill Manipulation-Enhanced Mapping via Uncertainty- and Disturbance-Aware Action Selection

- **来源**：[论文全文](https://arxiv.org/html/2609.02493)，2026-09-02；页面标为 under review。
- **做什么**：维护 evidential 场景 belief，统一比较换视角、推和抓取；用信息增益及场景扰动约束选择行动。
- **关键点**：sensing 和 manipulation 可以共同服务于消除遮挡与降低不确定性。
- **证据**：相对单技能和不约束扰动的基线，建图准确性和场景扰动指标改善。
- **边界**：主要目标是货架场景理解/建图，不是精细装配成功率。地图信息增益不自动等于控制收益。
- **关系/状态**：主动获取缺失信息的直接机制参考；摘要与动作选择部分核实。

### EyeRobot 2.0 — Active Gaze for Precise Manipulation without Wrist Cameras

- **来源**：[论文](https://arxiv.org/abs/2610.03710)，2026-10-02。
- **做什么**：静态双目相机（1600×1200），通过 warping 合成"注视"视图，没有物理移动的相机；中心裁剪金字塔经冻结 DINOv3，动作在注视相对坐标系中表示；注视用 RL 训练。
- **证据**：去掉裁剪金字塔，实物 66.5 → 46.5%；抓取物遮挡腕部相机时 48% vs 22%（ego + wrist）。
- **边界**：基线在 256 px 训练，增益与输入分辨率混杂；未给 token 预算。
- **关系/状态**：主动/foveated 感知的最新直接竞争者，也是"替代腕部相机"的反方论点。摘要 + 部分全文核实（[lit/D](../lit/D_active_foveation_tokens.md)）。

### FoveaVLA — Foveation Actions Replace the Wrist Camera in VLAs

- **来源**：[论文](https://arxiv.org/abs/2610.20064)，2026-10-14。
- **做什么**：π0.5 在输出每段动作时预测下一交互区域，从全分辨率 RGB + 深度裁剪局部图像并加入输入。
- **证据**：实物单相机 70.8%、双相机 77.1%，带腕部相机的 π0.5 为 52.1%（作者报告）。
- **边界**：读取的是原图中已有的高分辨率信息，不是获得新观测；token 预算是否固定不明，可能是增加 token。注视从动作块中学习，不需要 RL。
- **关系/状态**：动作相关的视觉资源分配的直接前作。摘要核实。

### Observe Then Act — Asynchronous Active Vision-Action Model

- **来源**：[论文](https://arxiv.org/abs/2409.14891)，v1 2024-09，v3 2025-02。
- **做什么**：在 RLBench 上把 next-best-view 相机策略与夹爪策略联合训练。
- **关系/状态**：学习"看哪里再操作"的直接先例。仅检索 agent 阅读，未逐表核对。

### AW4RE — Active World-Model with 4D-informed Retrieval for Exploration and Awareness

- **来源**：[论文](https://arxiv.org/html/2604.16733)，2026-04-17；[作者项目](https://www.kavai.world/)。发表状态待定：arXiv comments 写 "submitted to" ICLR 2026 World Models workshop，作者页标注 ICLR workshop；两者分开记录，未找到正式录用信息。
- **做什么**：给定历史和候选 sensing action，检索时空证据、构造局部几何支持并生成补全，预测该相机配置下的观测。
- **关键点**：显式建模“如何观察”对未来观测的影响，并区分证据支持与生成补全。
- **证据**：主要在 Waymo 数据上检验视角、尺度、时间跨度和稀疏支持下的生成一致性。
- **边界**：没有证明精细 manipulation 的闭环收益；不能充当解决同一操作任务的论文。
- **关系/状态**：方法层参考，用于避免把“WM 预测 sensing action”误当空白；原文方法与实验范围核实。

### InsertAnything — 力反馈插入（替代路径的例子）

- **来源**：[论文](https://arxiv.org/abs/2609.24511)，2026-09。
- **做什么**：sim-to-real 插孔 RL，策略输入为目标位姿与紧凑的三维指尖力反馈。
- **证据**：多种孔型下名义最小间隙 0.02 mm；在孔位估计有误差时提高成功率、降低峰值接触力（摘要）。
- **边界**：不是"只靠力"——使用（带误差的）目标位姿；预抓取、目标参考标定、预插入设置需看全文。
- **关系/状态**：说明控制与接触反馈能替代一部分视觉精度要求，不说明任务几何信息不需要。摘要核实。

## 7. 其他路线如何保留而不制造噪音

- 点云、voxel、Gaussian、视频和 latent 保持为表示选择，不因本次读了 WM 就删除显式几何路线。
- Gaussian/时序记忆以及其他精细触觉策略，若只在讨论中提到名称、尚无足够方法与实验核查，不在这里写成已确定优势。后续只有会改变候选方向判断时再补卡片。已核实摘要的一例：GaussMemory（[2608.14986](https://arxiv.org/abs/2608.14986)）用任务驱动的 3DGS 场景记忆服务长时程任务，不涉及测量精度。
- **待核实的经典路线**（凭记忆列出，尚未打开原文，不可引用）：visual servoing（闭环修正相对误差，不需要绝对几何）；关键点/关系表示（kPAM）；基于模型的位姿跟踪（FoundationPose）；带柔顺控制的装配（Factory / IndustReal / AutoMate）。它们直接关系到"是否必须精确几何"和"控制能吸收多少感知误差"，进入正式写作前需逐篇核实。
- 早期方法可解释机制或作为 baseline 来源；2021 年的单个成功/失败不能证明 2026 年仍存在同样 gap。
- 透明/反光深度恢复等更完整背景见 [A2](../lit/A2_geometry_depth.md)。它们与一般细结构、接触容差的关系必须逐项解释。

## 8. 需要随版本维护的修正

1. 旧 [LIT_REVIEW](history/LIT_REVIEW.md) 对部分分支使用“nobody”的表述；这些是历史检索判断，不是覆盖全领域的否定证据。
2. GridS 所读版本有超过 dense 的表格结果，不能保留“所有 token 分配方法只胜过 pruned baseline”的绝对说法。
3. AFP v3 是训练期 grounding，不应泛称为推理期动态资源分配。
4. AHEAD 已覆盖部分时空预测预算组合，研究机会应写成具体改进方向。
5. ContactWorld 支持表示重要性，但不证明几何精度越高一定越好，也不证明点云普遍优于所有 latent。
6. “语义监督”“动作损失训练”“动作查询 attention”“候选动作的信息价值”分别标注，避免都叫 action-conditioned 后丢失关键区别。
7. 2026-10-19：StereoPolicy 的 59% 是真机 5 任务平均，不是 ToolHang；ToolHang 上 StereoPolicy-DP 为 94%。此前与 84/28 并列为同一设置是错误的（[reviews/01](reviews/2026-10-19_01_claude_review.md)）。
8. 2026-10-19：AW4RE 的 workshop 状态改为"待定"（投稿 vs 收录分开记录）。
9. 2026-10-19：补入 EyeRobot 2.0、FoveaVLA、Attention-DP3（2026-10-15 已在旧综述核实，此前漏收）和 FlowRAM、Observe Then Act、InsertAnything。

## 9. 真机精密任务：毫米级容差下起作用的是什么

来源：2026-10-20 的独立检索（[lit/E](../lit/E_vla_fine_geometry.md)）。2026-10-23 RW 提供的逐篇核实已覆盖 Neuromeka、ReTac-ACT、Blind Precise Assembly、RL Token，下表这几行已按原文更正；其余条目仍是检索记录，正式引用前回原文核对。

这组工作和 §2–§4 的表示/分配类工作几乎没有交集：在真正面对毫米级容差的真机任务里，起作用的往往是局部观测、闭环修正、失败数据和非视觉反馈，而不是更好的全局表征。由此得到的阶段分工（接近 / 接触前对齐 / 接触与插入）已写入 [GAPS §3](GAPS.md)。

| 工作 | 任务与精度 | 关键做法 | 对我们的意义 | 核实 |
|---|---|---|---|---|
| Neuromeka 工厂部署（2604.22235） | 电缆插 PCB 孔，间隙 0.3–0.6 mm | 抓取用腕部视觉伺服；插孔用 ACT + 孔掩码 + 60×60 局部裁剪 + L1 损失 + 力传感器卡滞重试；只用 RGB | 结构化、以目标为中心的局部观测 + 力反馈胜过微调 π0.5；深度在细小反光结构上不可靠。注意：其 99.4% 是产品质检通过率，不是单次插孔成功率；系统还含重试等工程设计 | 原文已核（2026-10-23） |
| RL Token（2604.23073） | M3 螺丝、扎扎带、插头，毫米到亚毫米 | 冻结 π0.6，关键阶段在线 RL | 作者认为示范噪声限制模仿学习的精度上限，是"失败来自感知"之外的候选解释 | 检索记录 |
| RoCo Challenge 获胜方案（2603.15469） | 齿轮装配 | L2 改 L1、构造失败恢复数据 | 损失函数本身会让策略在接近目标时"差不多就停" | 检索记录 |
| ReTac-ACT（2603.09565） | 插孔，间隙 3 → 0.1 mm | 视触门控融合 | 0.1 mm 时视触 80%、纯视觉 ACT 15%；论文也有 π0.5 基线，但 80 / 15 这组对比对应的是 ACT；试验少，只作支持性证据 | 原文已核（2026-10-23，RW 提供的逐篇核实） |
| From Reach to Insert（2605.04649） | 插孔，间隙低至 0.05 mm | 模仿学习接近 + 触觉增强 RL 插入 | 支持阶段分工 | 检索记录 |
| Blind Precise Assembly（2610.23849） | 插销、齿轮、螺母 | 只用关节本体感知的盲策略，纯仿真 RL 零样本迁移 | 部分装配可以靠接触和本体感知完成（不代表全流程不需要视觉）；真机插销 73%，实测单侧间隙 0.5–1.5 mm；为 MuJoCo 提供精确凸块拼装零件的生成器（称优于凸分解和 MuJoCo SDF） | 原文已核（2026-10-23） |

**对本项目的影响**：感知改进的评测终点宜放在接触前对齐（见 [lit/E §6](../lit/E_vla_fine_geometry.md) 的入射平面协议）；"对齐误差≠插入成败"，倒角与柔顺控制能容忍大于间隙的对齐误差，论文只宜宣称感知能力。robosuite 的 Threading 环由方块拼成，缩孔不受凸分解堵孔问题影响；若换成网格零件需另行处理碰撞几何。

## 10. 基准与评测协议

来源同 §9。

| 基准 | 类型 | 容差梯度 | 要点 | 核实 |
|---|---|---|---|---|
| MetaFine（2605.19986） | 仿真 + 少量真机校准 | 否 | 组合式诊断框架；二元成功率最多高估 70%；编码器保留局部空间结构是关键瓶颈。检索记录的分阶段数字（π0.5 抓取 39%、对齐 0%，换编码器后对齐 32%）需读全文 | 摘要核实 |
| Peg-in-Bench（2609.00906） | 真机，3D 打印 | 0.1 / 1 / 3 mm | 5 种形状 × 3 档容差，附场景生成器；尚无基线 | 检索记录 |
| ManipulationNet（2603.04363） | 真机，共享协议 | 含 0.02 mm 档 | Peg-in-Bench 的容差设定来源 | 检索记录 |
| MimicGen Threading / Square | 仿真 | 否 | Threading 已测：针截面 10 mm、环孔 16 mm，单侧约 3 mm（E02 §1）；Square 间隙未测。Mulligan 的 Square-Narrow 指初始分布窄，不是窄间隙 | 本 repo 测量 / 检索记录 |

**定位提醒**：MetaFine 的插孔只有一个任务、没有容差扫描，但体量很大；检索的判断是"容差维度更适合作为方法论文的组成部分，单独做 benchmark 难与之竞争"。这一点影响"预算 × 容差"该如何定位，目前记为待定，不作为决定。

## 11. 2026-10-23 补充：语义与阶段驱动的输入、层级 VLM、非视频世界模型

来源：2026-10-23 的讨论与检索。多数只读了摘要或项目页，标为"原文已核"的读过方法与实验部分。这些工作与 [CANDIDATES C1](CANDIDATES.md) 的关系见该文件的前作表。

| 工作 | 做了什么 | 与我们的关系 | 核实 |
|---|---|---|---|
| [FoveaVLA](https://arxiv.org/html/2610.20064)（2610.20064） | π0.5 用 PaliGemma 位置 token 预测下一步关注框（标签来自 DROID 上的 RoboInter 标注，预测 8 步之后），原分辨率裁剪作为额外图像槽位，动作专家不变；从 π0.5 base 全参数微调，约 7.5 万条 DROID，8×H100 | "改 VLA 输入而不改架构"的范例；关注框随动作类型变化，支持"不同阶段看不同地方" | 原文已核 |
| [EyeRobot 2.0](https://arxiv.org/html/2610.03710)（2610.03710） | 不用现成 VLA：冻结 DINOv3 ViT-S/16 + 6 层 Transformer，按任务从头训练；注视策略用 PPO；以注视点为中心的多尺度裁剪和动作坐标系；8×L40S | "自己的小策略 + 改输入"的范例 | 原文已核 |
| [Point Bridge](https://arxiv.org/pdf/2601.16212)（2601.16212） | Gemini-2.5-flash 选任务物体，Molmo 定位，SAM2 跟踪，提升为 3D 关键点作为策略输入 | 语义驱动输入的最近前作；丢掉稠密点云，物体级 | 摘要 |
| [HAMSTER](https://arxiv.org/pdf/2502.05485)（ICLR 2025） | 微调 VLM 生成末端 2D 粗路径，画在图像上交给低层 3D 策略（RVT-2、3DDA）；每个 episode 查询一次或几次 | 高层告诉低层"往哪走"，不改低层感知输入 | 摘要 |
| [What Matters in Orchestrating Robot Policies](https://arxiv.org/html/2606.10267)（2606.10267） | 系统比较层级 VLA：高层语言子任务，切换方式、观测表示、VLM 选择、记忆。成功检测优于固定时长和 VLM 预测时长；给 VLM 检测框和接触信息帮助大；开思考比换大模型有用 | 高层只输出语言子任务，明确不研究点等其他输出；C1 的"接口传什么"以它为对照 | 原文已核 |
| [GHOST](https://ghost-human-demo.github.io/)（RSS 2026，2606.10025） | 在夹爪开合处把任务切成子目标，每个阶段预测一个 3D 末端目标 | 支持"任务分阶段、各阶段目标不同"；没有研究注视或注意力 | 项目页 |
| [DAPL](https://arxiv.org/html/2603.09882v2)（RSS 2026，2603.09882） | 1280 点（目标 512 / 环境 512 / 末端 256），每点带质量和速度，预测一步后的点位置和速度；编码器冻结后供 PPO 使用；点级世界模型 42.0% vs 点级重建 11.75%，再加速度到 58.25%、加物理属性到 71.88%（Table II） | "预测优于重建"的证据；RW 判断不适合精细插入（被抓物体相对夹爪静止） | 原文已核 |
| 点云 / 粒子世界模型：[PointWorld](https://arxiv.org/abs/2601.03782)、[ParticleFormer](https://proceedings.mlr.press/v305/huang25c.html)、[Particle-Grid](https://arxiv.org/html/2506.15680v2) | 预测点流或粒子动力学，多用于 MPC；PointWorld 约 200 万条轨迹 | 非视频世界模型的主线；都没在毫米级容差任务上评测 | PointWorld 摘要页已核，其余摘要 |
| Gaussian 世界模型：[ManiGaussian](https://ecva.net/papers/eccv_2024/papers_ECCV/html/5194_ECCV_2024_paper.php)、[GWM](https://arxiv.org/html/2508.17600v1)、[GAF](https://arxiv.org/html/2506.14135v1)；物理 + Gaussian：PEGS、DreMa、GaussTwin | 预测未来 Gaussian，作为策略辅助目标或神经仿真器 | 同上 | 摘要 |
| 4D 世界模型：TesserAct、RynnWorld-4D、Embody4D | 生成 RGB-D(-法线 / 光流) 再提升为 4D | 仍是生成式扩散骨干，算力重 | 二手摘要 |
| 隐藏动力学的上下文推断：Tan 等、ICWM、Zeva | 见 [lit/G](../lit/G_hidden_dynamics_wm.md) | 对应 CANDIDATES C7 | 见 lit/G |
