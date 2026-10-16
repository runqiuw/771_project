# A2 · 更好的几何/深度感知能否提升操作成功率？对哪些情形有效？（2019 → 2026-10）

作者：文献 agent A2（2026-10-15）。服务于 RW 的问题：在有限的 3D 感知预算下，细结构（细线、小孔）先在**传感**阶段丢失（我们的 SAPIEN stereo 中低于约 6–7 px 宽就丢失，且被填成背景深度），再在**策略流水线**中丢失（Adapt3R 的 crop 和 grid）。

**标注约定**
- **VERIFIED (full text)**：读过 arXiv HTML/ar5iv 的方法和实验部分。
- **VERIFIED (abstract)**：只读了摘要或 abs 页。
- **VERIFIED (README/repo)**：读了代码仓库页面。
- **UNVERIFIED**：来自记忆或 URL 推断，未在原文核实（主要是会议名）。
- 文中引用均为意译；直接引语少于 15 词。

**对任务书的两处更正**
1. **DREDS/SwinDRNet 不是 SAPIEN 仿真**。DREDS 用 Blender 光追渲染 IR 散斑，再做自写的 stereo matching（VERIFIED full text）。基于 SAPIEN 的 active-stereo 仿真是另一篇：Zhang et al., T-RO 2023（SimSense，下文 A-2）。RW 现在用的 SAPIEN 3 `StereoDepthSensor` 源自后者。
2. 任务书要求核实的 sub-line 都存在。但 (e) 里几乎找不到"把感知列为失败原因并给出数字"的线缆论文，最接近的是手术缝线 IL 评测（E-3）。

---

## 0. 一句话结论

"更好的深度 → 更好的操作"在**透明/反光物体的抓取**上证据充分：多篇论文在同一机器人上直接比较 raw vs restored depth，提升 25–60 个百分点。在**模仿学习策略**上，2025–2026 年才出现受控证据：
- CDM：sim-to-real 用 raw depth 时 0/30，用 CDM 时 14–26/30；
- R3DP：DP3 用 GT depth 57.6%，换成 Depth Anything V2 预测深度后 28.2%；
- StereoPolicy：ToolHang 上 3DDA 用 GT depth 84%，换成 FoundationStereo 深度后 28%。

但这条线有几个明显空白：
- **没有任何一篇做"细结构宽度（px/mm）× 传感器 × 策略成功率"的受控扫描**；
- "细"几乎总和"透明/反光"混在一起报告；
- 唯一明确提到细物体的定量结果（Robo3R 的 thin 5/5 vs 2/5、CDM 的 fork）样本量很小。

RW 的 S-curve 加上策略扫描能填补这块。

---

## 1. 按 sub-line 的论文卡片

### (a) 面向抓取的透明/反光/细物体深度补全与估计

#### A-0 · Dex-Net 2.0（Mahler et al., RSS 2017）[前史，仅作定位]
- **核心**：失败模式之一是 RGB-D 传感器"failed to measure thin parts"，使这些区域在规划器看来像是可以穿过的（VERIFIED full text, ar5iv）。
- **证据**：传感器是 Primesense Carmine。只展示了 4 个失败样例（Fig. 9），没有给频次。整体结果是已知物体 93%（80 次）、新物体 80%（50 次）。
- **判定**：PARTLY。这是定性观察，不是测量。
- **相关性**：这是"细结构在传感阶段丢失 → 下游决策错误"最早的明确记录之一。它与 RW 的"丢失像素被填背景深度"是同一机制：缺失区域被当作空的。

#### A-1 · ClearGrasp（Sajjan et al., arXiv 2019-10；ICRA 2020 UNVERIFIED）
- **核心主张**：从单张 RGB-D 估计透明物体的 3D 几何。网络预测 surface normal、透明 mask 和 occlusion boundary，再通过全局优化补全深度。在抓取上"开箱即用"即可提升（VERIFIED full text, ar5iv）。
- **深度指标**（Table II）：
  - ClearGrasp：RMSE 0.038，δ1.05 72.9；
  - DeepCompletion：RMSE 0.054；
  - DenseDepth（单目）：RMSE 0.270。
- **抓取实验**：RealSense；3–5 个透明物体堆放。每种设置先训 500 次 trial-and-error，再测 50 次。抓取网络（FCN affordance）用 raw 和 ClearGrasp 深度**分别训练**，比较是公平的（同训练预算）。
  - suction：64% → 86%；
  - parallel-jaw：12% → 72%。
- **判定**：SUPPORT，但范围窄。只有一个场景类型，每个条件 50 次测试，抓取器只做 top-down。
- **局限**：
  - 作者列出：遮挡边界完全包围的区域会得到任意深度；clutter、背景变化、焦散会让结果变差。
  - 我补充：只测透明物体，没测细结构；平行夹爪 12% 的 baseline 极低，放大了效应。
- **与 RW 的关系**：这是"深度补全 → 抓取"的奠基证据。它补的是**有洞（hole）的深度**；RW 的问题是细结构被**填成背景值**，那里没有洞，ClearGrasp 式的 mask→补全 流程未必能触发。
- **代码/数据**：项目页 sites.google.com/view/cleargrasp。arXiv 摘要只说"will be released"（VERIFIED abstract）；开源情况 UNVERIFIED，据记忆已开源。

#### A-2 · SimSense：physics-grounded active stereo 仿真（Zhang et al., T-RO 2023；arXiv 2201.11924）
- **核心主张**：一条物理驱动的主动双目仿真链（材质获取 → 光追 IR → IR 噪声 → stereo matching），生成的深度带有和真实传感器相似的材质相关误差。在它上面训练的感知和 RL 策略可以零样本迁移到真实世界（VERIFIED full text）。
- **实现细节**：
  - 对标 D415；
  - census transform + 4-path SGM（Hamming cost），后处理为 uniqueness test、sub-pixel、LR check、median filter；
  - 论文**未给出匹配窗口尺寸**；
  - 已集成进 SAPIEN。
- **抓取实验**（SAC → depth BC，零样本上真机，每物体 10 次，共 80 次）：

  | 训练深度 | 成功 |
  |---|---|
  | clean depth | 49/80（61%） |
  | DepthSynth | 55/80（69%） |
  | SimSense | 77/80（96%） |

  另外 10 个未见的难物体报告为 100%，但没有给出 trial 数。
- **其他实验**：
  - 6D pose（PVN3D 10°/10mm）：clean 11.5 → SimSense 63.4。
  - 用仿真测试集给 9 个算法排名：SimSense 深度与真实排名的相关系数是 0.98–0.99，clean 深度为负相关。
  - 一个对 RW 有用的副发现：在真实深度上先用 ClearGrasp/TransCG 补全，再送进 PVN3D，反而**更差**（1.67 / 0.00）。说明补全器的分布偏移会伤害下游。
- **判定**：SUPPORT。核心对比是"仿真深度有多真"，比较公平：同一策略，只换训练深度。
- **局限**：
  - 作者列出：只测一种传感器（D415）；样本小（8 个真实难物体加 9 个打印件）；没有模拟 motion blur 和 rolling shutter。
  - 我补充：**没有细物体结果**，不能直接支持 RW 的 S-curve 结论。
- **与 RW 的关系**：**最直接相关**。它是 RW 所用 SAPIEN `StereoDepthSensor` 的方法论来源，并且证明了"训练时用逼真的 stereo 伪影"比"用干净深度"对 sim-to-real 关键。RW 的 S-curve 没有对真实传感器做标定，可以引用本文的噪声参数和 SGM 设置作为依据，但仍需自己标定。注意：RW 观察到的 7×7 窗口是 SAPIEN 3 的 census 窗口参数，本文未写明窗口尺寸（UNVERIFIED）。
- **代码**：集成在 SAPIEN 中（VERIFIED abstract）。

#### A-3 · DREDS + SwinDRNet（Dai et al., ECCV 2022；arXiv 2208.03792）
- **核心主张**：
  - DREDS：用 Blender 渲染 D415 式的 IR 散斑，加上 stereo matching 和大量域随机化，得到约 130K 带真实感噪声的合成数据；
  - SwinDRNet：RGB-D 融合的深度恢复网络，只在合成数据上训练就能迁移到真实数据（VERIFIED full text）。
- **深度指标**（STD-CatKnown 真实数据，RMSE）：
  - SwinDRNet 0.015、LIDF 0.019、NLSPN 0.114；
  - CatNovel：SwinDRNet 0.025、LIDF 0.041。
- **抓取实验**（Franka + D415；GraspNet-baseline 预训练模型，**不重训**；6 轮清台，每轮 4–5 个难物体）：

  | 输入 | 成功率 | 完成率 |
  |---|---|---|
  | raw depth | 19/49（38.8%） | 40% |
  | SwinDRNet 恢复后 | 25/26（96.2%） | 100% |

- **判定**：SUPPORT，但统计力弱。只有一个 baseline（raw），约 26–49 次尝试，没有和其他补全方法做抓取对比。公平性：抓取器固定，只换深度，设计干净。
- **局限**：
  - 作者：模拟 IR 时用可见光渲染近似；
  - 我补充：没有细物体或细结构分析；跨传感器（D435）只测了 2 个场景。
- **与 RW 的关系**：提供了"主动双目仿真数据 + 恢复网络 → 下游抓取"的完整范式；RW 可以直接借用其权重做细结构测试（见 §4）。
- **代码/数据/权重**：github.com/PKU-EPIC/DREDS（VERIFIED abstract）。

#### A-4 · ASGrasp（Shi et al., arXiv 2405.05648；ICRA 2024 UNVERIFIED）
- **核心主张**：不再"补全深度"，而是直接从 **IR 左右图加 RGB** 做 RAFT-Stereo 式迭代匹配。输出两层深度（可见面和背面），再用 GSNet 抓取。这样绕开了 raw depth 本身的错误（VERIFIED full text）。
- **证据**：
  - 合成数据集 STD-GraspNet 约 115K 组，Blender + DREDS 管线。
  - 仿真抓取（seen）：Ours 91.9%，GSNet raw 49.7%，SwinDR-GSNet 63.9%，GT 完整点云 oracle 94.1%。
  - 真机（Franka + D415；18 个物体，6 个场景）：

    | 方法 | Overall SR | 透明物体 SR |
    |---|---|---|
    | GSNet raw | 39.4% | 7.7% |
    | SwinDR-GSNet | 57.1% | 41.7% |
    | Ours | 95.2% | 100% |

- **判定**：SUPPORT（透明物体抓取）。与 SwinDR 比较时抓取器相同，公平；作者也承认 SwinDR 在 novel 场景的数字因任务提前结束而偏高。
- **局限**：边界有 bleeding 伪影；第二层深度没有 baseline；**没有细物体结果**（论文未报告）。
- **与 RW 的关系**：信号很重要，**从原始 IR stereo 对出发比修补 raw depth 更好**。这意味着 RW 的 S-curve 丢失点在 IR 对里可能还有信息，可以用 learned stereo 找回（见 B 线）。
- **代码**：项目页 pku-epic.github.io/ASGrasp；代码开源与否 UNVERIFIED。

#### A-5 · D3RoMa（Wei et al., arXiv 2409.14365；CoRL 2024 UNVERIFIED）
- **核心主张**：用扩散模型生成 disparity，条件为左右图和 raw 视差，推理时加 LR 一致性引导。训练用 Isaac Sim 生成的 HISS 合成数据（约 10K 对，D415 内参）（VERIFIED full text）。
- **证据**：
  - 真机 Franka 抓取（Table 7）：Overall raw 0.45、ASGrasp 0.50、D3RoMa 0.77；其中透明物体 0.25 / 0.43 / 0.63。
  - trial 数未在可读文本中给出。
  - STD-CatNovel 上 RMSE 反而比 SwinDR 差（0.040 vs 0.025），MAE 更好。
- **判定**：PARTLY。抓取提升明显，但 trial 数不明；ASGrasp 在这里只有 0.50，与 ASGrasp 原文的 95% 差距很大，说明不同论文间的数字不可直接比较。
- **局限**：约 670 ms/帧；没有细物体结果。
- **代码**：项目页 PKU-EPIC.github.io/D3RoMa；代码 UNVERIFIED。

### (b) Learned stereo 与深度 foundation model 在机器人中的使用

#### B-1 · SimNet（Laskey et al., arXiv 2106.16118；CoRL 2021 UNVERIFIED，URL 含 "corl"）
- **核心主张**：只用非真实感的合成双目 RGB 训练一个 learned stereo cost volume 加多头网络（分割、OBB、关键点、视差）。在透明和反光物体上胜过结构光 RGB-D（VERIFIED full text）。
- **证据**（Toyota HSR，4 个家庭，每种方法 40 次抓取）：
  - SimNet 37/40，结构光 RGB-D 25/40；
  - 难物体（透明/反光）19/20 vs 7/20；容易物体 18/20 vs 18/20。
- **判定**：SUPPORT，限于透明和反光物体。注意：两种方法使用不同的相机（Zed 2 vs Xtion），因此不只是算法不同。
- **局限**：baseline 是结构光传感器，不是 D4xx 主动双目；没有细物体分析；T-shirt 只报告关键点 mAP，没有折叠成功率。
- **与 RW 的关系**：这是"learned stereo 替代传感器深度"在操作中最早的系统性证据。被动双目加学习对细结构的效果，与 RW 观察到的"passive close-range stereo 能保留细物体，但会把宽度放大约 2×"可以对照。
- **代码**：作者声称会发布；UNVERIFIED。

#### B-2 · FoundationStereo（Wen et al., NVIDIA, arXiv 2501.09898；CVPR 2025 UNVERIFIED，仓库标题如此标注）
- **核心主张**：在 1M 合成双目对（FSD）上训练，用 DepthAnythingV2 做 side-tuning，配合 hybrid cost filtering，实现零样本强泛化（VERIFIED full text）。
- **证据**：
  - 零样本（只用 Scene Flow 训练）：Middlebury BP-2 5.5、ETH3D BP-1 1.8、KITTI-15 D1 4.9；
  - 使用更多数据后：Middlebury 1.1、ETH3D 0.5；
  - **机器人和细结构只有定性图**（DROID 场景、Fig. 1/3），没有任何操作实验。
- **算力**（RTX 3090，Middlebury）：

  | 分辨率 | 峰值显存 | 每帧时间 |
  |---|---|---|
  | full | 18.5 GB | 8.1 s |
  | half | 10.5 GB | 3.0 s |
  | quarter | 2.3 GB | 0.55 s |

  仓库提供 ViT-small 版本（11-33-40）、`--scale 0.5`、TensorRT（约 6×）（VERIFIED README/repo）。仓库说明它也适用于 RealSense D4xx 的 IR 对。
- **判定**：作为"深度更准"它是 SUPPORT；作为"能帮到操作"，本文**没有证据**（NOT addressed）。下游证据见 C-1（StereoPolicy 的反例）和 C-4（StereoPatch 的正例）。
- **局限**：作者承认效率未优化，透明物体在训练集中有限。
- **代码/权重**：已开源（VERIFIED repo）。后续的 Fast-FoundationStereo（arXiv 2512.11130）声称快 10× 以上，精度接近（VERIFIED abstract）。

#### B-3 · Prompt Depth Anything（Lin et al., arXiv 2412.14015；CVPR 2025 UNVERIFIED）
- **核心**：以低分辨率 LiDAR 深度作为 prompt，让 Depth Anything 输出 4K 级的度量深度。
- **机器人部分**（VERIFIED full text，但表格抽取有乱码）：Unitree H1 右臂，ACT 策略，iPhone 相机。漫射物体 60 条演示，透明物体 80 条。Table 4 显示 PromptDA 深度在透明和反光测试物体上普遍优于 LiDAR 和 RGB，但**列名对应不清，trial 数未给出**。
- **判定**：PARTLY（数据不可完整核实）。
- **相关性**：低。它说明的是"对 LiDAR 深度做 RGB 引导上采样"能帮 ACT，没有涉及细结构。

#### B-4 · Camera Depth Models / "Manipulation as in Simulation"（Liu et al., ByteDance Seed, arXiv 2509.02530, 2025-09）★
- **核心主张**：为每款相机训练一个 RGB + raw depth → 去噪度量深度的 CDM（双分支 ViT，DINOv2 初始化，DPT 解码）。噪声模型从真实数据学得（hole 噪声加 value 噪声）。这样，**只用仿真干净深度训练的策略**可以零样本上真机（VERIFIED full text）。
- **数据**：ByteCameraDepth，170K+ 对，覆盖 7 款相机、10 种配置（D405/D415/D435/D455/L515/ZED/Kinect）。
- **证据 1：depth-only IL**（UR5 + D435；每任务 50 条演示，15 次测试）：

  | 子任务 | raw depth | CDM |
  |---|---|---|
  | pick toothpaste | 0/15 | 10/15 |
  | put into cup | 0/15 | 6/15 |
  | pick bowl | 6/15 | 11/15 |
  | stack bowl | 3/15 | 9/15 |

- **证据 2：零样本 sim-to-real**（每任务 30 次）：

  | 任务 / 相机 | raw | PromptDA | PriorDA | CDM（同款相机） |
  |---|---|---|---|---|
  | Kitchen（含玻璃微波炉门）/ D435 | 0/30 | 0/30 | 7/30 | 26/30 |
  | Canteen（含**细叉子**）/ D435 | 0/30 | 1/30 | 0/30 | 14/30 |
  | Canteen / L515 | 0/30 | 0/30 | 3/30 | 22/30 |

  CDM 有相机特异性：用 L515 的 CDM 处理 D435 数据时，Canteen 为 0/30。
- **判定**：SUPPORT（depth-only、sim-to-real 设定）。raw depth 一列全为 0，说明 sim-to-real 的深度鸿沟本身足以让策略完全失败，而 CDM 能大幅弥合。
  - 公平性尚可：同一策略、同一数据，只换深度后处理器。
  - 但 raw 等于 0 是地板效应，夸大了相对提升。每任务只有 30 次，2 个任务，1 台机器人，1 个视角。
- **局限**：
  - 作者：CDM 需要每款相机单独采数据训练；大面积错误的 raw prompt（如金属平面）会误导 CDM；D405、ZED2i 等只做了可视化。
  - 作者自己的可视化也显示**细叉子在 raw depth 中几乎不存在，CDM 只部分恢复**。这正是 RW 的问题：当细结构的 raw 深度被填成背景值（而不是洞）时，CDM 必须靠 RGB 语义推翻错误的 prompt，作者把这一点列为已知失败模式。
- **与 RW 的关系**：★ **最接近"深度质量 → 策略成功"的受控研究**。它没有按细结构宽度分组，这正是 RW 能补的空白。
- **代码/权重**：作者声明开放所有权重和数据，项目页 manipulation-as-in-simulation.github.io（VERIFIED full text 中的声明；仓库本身 UNVERIFIED）。

### (c) Feed-forward 3D 重建用于操作

#### C-1 · StereoPolicy（arXiv 2605.09989, v3 2026-09；venue 未知）★
- **核心主张**：不显式计算深度，把左右图送进 shared encoder 加 stereo cross-attention transformer，再接 DP 或 VLA。这样能胜过 RGB、RGB-D 和点云 baseline（VERIFIED full text）。
- **证据**：
  - 真机 5 个任务，每任务 200 条演示、20 次测试。平均成功率：

    | 方法 | 平均 |
    |---|---|
    | StereoPolicy | 59% |
    | RGBD-3DDA | 45% |
    | RGB | 43% |
    | RGB-D | 41% |
    | DP3 | 27% |
    | PointNet | 14% |

    其中玻璃杯挂杯任务：StereoPolicy 3/20，深度类方法全部 0/20。
  - **关键消融（仿真 ToolHang，100 条演示，3 个 seed）**：

    | 方法 | 深度来源 | 成功率 |
    |---|---|---|
    | RGBD-3DDA | 仿真完美深度 | 84% |
    | RGBD-3DDA | FoundationStereo 深度 | 28% |
    | RGBD-3DDA | Fast-FS 深度 | 22% |
    | RGB-D | 仿真完美深度 | 56% |
    | RGB-D | FoundationStereo 深度 | 44% |

    作者的解释是 FS 的深度误差破坏了重建出的 3D 坐标。
- **判定**：
  - 对"stereo 特征胜过显式深度"：PARTLY。真机每任务只有 20 次；真机 RGB-D 的深度来源没写清楚；表 2 抽取有乱码，ToolHang 的 baseline 映射是我推断的。
  - 但这个消融对 RW 很有价值：在 ToolHang 这类**细柄、精细插入**任务上，即使是 SOTA learned stereo 的深度误差，也能让 3D 策略从 84% 掉到 28%。这是"深度质量对精密任务影响巨大"的直接证据。
  - 需要注意：可能的混杂因素是策略在完美深度上训练、在 FS 深度上测试（train/test 不一致），论文表述不够清楚。
- **局限**：透明物体的绝对成功率仍很低；增益在 VLA 上"modest"；FS 变体延迟约 1 s。
- **代码**：项目页 stereopolicy.github.io；代码 UNVERIFIED。

#### C-2 · R3DP（arXiv 2603.14498, v2 2026-03）
- **核心主张**：以 VGGT 特征（慢系统，关键帧）加 TFPNet（快系统，预测中间帧特征）和多视角融合作为 DP 的 3D 感知，取代深度相机点云（VERIFIED full text）。
- **证据**（RoboTwin 10 个任务，每任务 100 次；附录称 baseline 使用相同的演示和超参数）：

  | 方法 | 平均成功率 |
  |---|---|
  | DP3（GT depth + bbox crop） | 57.6% |
  | **DP3 + Depth Anything V2 预测深度** | **28.2%** |
  | DP 单视角 | 36.1% |
  | π0 | 59.9% |
  | R3DP | 69.0% |

  真机 4 个任务，每任务 30 次：DP3（双 D435）48.4%，R3DP 71.7%。
- **判定**：
  - 对"VGGT 特征优于点云"：PARTLY。仿真中 DP3 在若干任务上仍更好；真机只有 4 个任务。
  - 对 RW 最有价值的是 DP3 与 DP3+DA2 那一行：**同一策略、同样数据，深度从 GT 换成单目估计后，成功率减半（57.6 → 28.2）**。这是我找到的少数受控"深度质量 → 策略"数字之一。
- **局限**：没有噪声扫描，没有细物体分析；透明 Tube Insert 上 DP3 为 97%（仿真 GT 深度，不能代表真实传感器）。
- **代码**：项目页 dazazh.github.io/r3dp-project-page；代码 UNVERIFIED。

#### C-3 · Robo3R（Yang et al., RSS 2026；arXiv 2602.10101）[仅定位，由另一 agent 深挖]
- **核心**：由 RGB 加机器人状态，前馈输出度量尺度、位于 base 坐标系的点云。用 masked point head 和 keypoint PnP 精化外参。训练数据是 4M 合成帧（VERIFIED abstract；部分实验数字 VERIFIED full text，仅浏览）。
- **与本线相关的数字**（每项 16 次）：

  | 任务 | Robo3R 点云 | 深度相机（D455）点云 |
  |---|---|---|
  | Maniflow：Insert Screw | 15/16 | 7/16 |
  | Maniflow：Sweep Bean | 14/16 | 4/16 |
  | 运动规划：thin | 5/5 | 2/5 |
  | AnyGrasp：small | 11/16 | 6/16 |

  论文给出定性示例：可重建 1.5 mm 物体。
- **定位**：这是"前馈重建取代深度传感器、并明确声称覆盖细/小物体"的第一篇。证据规模小（5–16 次），且没有给出与深度相机的数值几何误差对比（只有定性图）。约 970M 参数，4090 上 43.5 Hz（单目）。
- **与 RW 的关系**：它回答的是"换掉传感器"；RW 问的是"给定传感器和预算，怎么分配"。二者互补。可以用 RW 的 S-curve 测试 Robo3R 在 <6 px 细结构上是否真的优于 SGM。

#### C-4 · StereoPatch（arXiv 2609.15509, 2026-09）
- **证据**（VERIFIED full text）：同一个 StereoPatch-ACT 策略，**每台相机分别重采演示、分别训练**，各测 74 次 seen 位置抓取：

  | 相机 / 深度来源 | 成功 |
  |---|---|
  | AR0234 双目 + Fast-FoundationStereo | 66/74（89%） |
  | D435 | 54/74（73%） |
  | D405 | 38/74（51%） |

- **判定**：PARTLY。相机、数据和深度源同时改变，无法把差异只归因于深度质量（我的判断）。任务是普通抓取，不是细/精密任务；精密 peg insertion 只有 36%。
- **相关性**：中。它是 FS 系 learned stereo 在真机策略中**正面**的证据，与 C-1 的负面消融形成对照：在训练和测试都用同一深度源时，learned stereo 的深度可以胜过 D4xx。

### (d) 直接度量"深度/点云质量 → 策略成功"的研究

#### D-1 · DP3 README 警告（Ze et al., 仓库）
- README 明确写道：D435 "might lead to failure of DP3"，原因是"very low quality of point clouds"；作者用的是 L515；强烈建议裁掉桌面和背景（VERIFIED README）。
- **判定**：这是经验性警告，**没有给出数字**。

#### D-2 · RoboManipBaselines（Murooka et al., AIST, arXiv 2509.17057）
- 同一个 DP3 分别用 D455（stereo）和 Femto Bolt（ToF）测试，每个设置 40 次 rollout。作者称 ToF 的成功率明显更高，因为 D455 在自由空间里就有明显噪声（VERIFIED full text 文字部分）。
- **具体成功率只在 Fig. 13 中，文本里没有**；任务名、演示是否相同也未说明。
- **判定**：PARTLY。方向与 DP3 的警告一致，但数字无法核实。
- **代码**：github.com/isri-aist/RoboManipBaselines。

#### D-3 · Point Cloud Matters / OBSBench（Zhu et al., arXiv 2402.02500；NeurIPS 2024 D&B UNVERIFIED）
- 在 ManiSkill2 和 RLBench 的 19 个任务上比较 RGB、RGB-D 和点云（VERIFIED full text）：
  - 点云在平均成功率上最好（ACT：PointNet 0.39 vs RGB 0.32）；
  - 相机视角偏移下点云退化最少；
  - post-sampling 优于 pre-sampling，坐标比颜色更重要。
  - **但没有深度噪声模型**，"visual change"实验改的是光照、光追 spp 和背景色。
- 真机（双 D415）上点云仍优于 RGB 和 RGB-D，每任务只有约 20 次（数字为 0.80/0.40/0.80 vs RGB 0.60/0.05/0.65）。
- **判定**：对 RW 的问题是 NOT。它比较的是模态，不是深度质量。
- **相关性**：低到中。它支持"在仿真干净深度上，点云 ≥ RGB"，但这一结论恰恰没有经过传感器噪声的检验。
- **代码**：github.com/HaoyiZhu/PointCloudMatters。

#### D-4 · EquiForm（arXiv 2601.17486, 2026-01）[已在 LITERATURE.md 中，仅补充]
- 在 MimicGen 点云上加各向同性高斯噪声做 σ 扫描。作者称 DP3 和 Canonical Policy 随 σ 快速退化（VERIFIED full text 文字部分；Fig. 14 的数值不可读，σ 单位未说明）。
- 真机 D415、256 点、每任务 10 次：DP3 1/10、2/10、0/10、1/10。
- **判定**：PARTLY。高斯噪声不是 stereo 伪影。RW 已经证明真实机制是"丢失加填背景"，而不是高斯抖动，所以这类噪声扫描不能代替 RW 的实验。

#### 本线的受控数字汇总（来自上文 B-4、C-1、C-2）
- CDM：raw 0/30 → CDM 14–26/30（sim-to-real）。
- R3DP：GT 57.6% → DA2 28.2%（同策略、同数据）。
- StereoPolicy：GT 84% → FS 28%（ToolHang）。

**目前为止，没有一篇按物体尺寸、细度或像素宽度分层报告。**

### (e) 细线、可形变物体和线缆感知

#### E-1 · HANDLOOM（Viswanath et al., arXiv 2303.08975, 2023）
- 用学习方法在**灰度图**上追踪线缆。追踪准确率 80%，解结成功 64%（VERIFIED abstract）。整条 Berkeley AUTOLab 线缆工作都绕开深度。
- **相关性**：中。它说明线缆领域默认放弃深度，依赖 2D 高分辨率外观。

#### E-2 · TRACE（Berkeley AUTOLab, arXiv 2609.29103, 2026-09）
- 明确规定只用单目 RGB，理由是 RGB-D 对细的可形变线缆给出"sparse and unreliable measurements"（VERIFIED full text）。
- 设置：YuMi 双臂，4K 俯视相机，距离 1 m。
- 结果：
  - 4 根线缆、约 40 个交叉时，追踪成功约 90%，HANDLOOM 2.0 约 60%（摘要数字）；
  - 背景杂乱会把 Tier 4 从 89% 降到 65%；
  - 6–8 根线缆时只能追踪约 30% 的长度。
- 失败归因：密度和杂乱干扰感知，但感知错误与操作错误没有分开计量。
- **判定**：对"深度不可靠"是 PARTLY，属于定性动机陈述，没有测量。

#### E-3 · 手术缝线跟随 IL 评测（arXiv 2605.28736, 2026-07）★
- SO-101 机械臂，两台 USB RGB 相机（**没有深度**），160 条演示，每个模型 20 次测试（VERIFIED full text）。
- 成功率：ACT 50%、DP 65%、SmolVLA 65%、π0 75%。
- **失败分解**：深度方向（接近距离）错误占 20–35% 的 episode，是主导失败；横向错误 0–25%。
  - 即使有 160 条演示，深度错误也不下降；
  - 作者把它归因于细、低对比度物体的感知信号不足，并把深度感知列为下一步重点。
- **判定**：SUPPORT"细线的深度/距离估计是瓶颈"，但**这是"没有深度传感器"的设定**，并不说明加上深度传感器就能解决。按 RW 的 S-curve，亚毫米缝线在任何 D4xx 上都会丢失。
- **代码/数据/权重**：已开源，github.com/rajpurkarlab/Suture_Follow_Evaluation（VERIFIED full text 中的声明）。

#### E-4 · 触觉穿针（Yu et al., arXiv 2311.02396；CoRL 2023 UNVERIFIED，PMLR v229）
- 论文认为线尾末端对普通相机"virtually invisible"，因此改用指尖触觉找线头，再用 RL 插入（VERIFIED full text）。
- 设置：线径 0.2–2 mm，针眼间隙 0.6–2.4 mm。
- 结果：真机平均 63.3%，视觉伺服 baseline 47.2%；触觉找线头误差 1.7–4.1 mm。
- **相关性**：中。它代表一类路线：**当视觉深度在亚毫米尺度失效时，直接换模态**（触觉）。这说明 RW 的结论有边界：在约 6 px 以下，"分配点预算"已经无能为力。

#### E-5 · APF-PF（Ahmad et al., arXiv 2010.08063, 2020；无人机避障）[传感器侧旁证]
- D435，640×480，8 mm 延长线：只看到"less than 300 points"，很多帧远少于这个数（VERIFIED full text）。论文未给出距离。
- **相关性**：这是一个可以和 RW 的 S-curve 对照的真实传感器数据点。在 640×480 下，8 mm 落在多少 px 取决于距离：约 1 m 时约 3.4 px，0.5 m 时约 6.8 px（我的估算，fx≈425，UNVERIFIED）。

---

## 2. 时间线表

| 时间 | 论文 | sub-line | 关键证据 | 判定 | 核实 |
|---|---|---|---|---|---|
| 2017 | Dex-Net 2.0 | (a) 前史 | 深度缺失细部 → 规划器误判可穿过（定性） | PARTLY | full text |
| 2019-10 | ClearGrasp | (a) | 平行夹爪 12% → 72%，suction 64% → 86%（每条件 50 次） | SUPPORT（窄） | full text |
| 2020-10 | APF-PF | (e) 旁证 | D435 上 8 mm 线缆 <300 点 | 数据点 | full text |
| 2021-06 | SimNet | (b) | learned stereo：难物体 19/20 vs RGB-D 7/20 | SUPPORT（透明/反光） | full text |
| 2022-01 → T-RO 2023 | SimSense（SAPIEN active stereo） | (a)(d) | 仿真深度真实度：抓取 61% → 96%（80 次） | SUPPORT | full text |
| 2022-08 ECCV | DREDS / SwinDRNet | (a) | GraspNet：38.8% → 96.2% | SUPPORT（小样本） | full text |
| 2023-03 | HANDLOOM | (e) | 灰度追踪，不用深度 | — | abstract |
| 2023-11 | 触觉穿针 | (e) | 亚毫米线：视觉不可见 → 触觉，63% vs 47% | 旁证 | full text |
| 2024-02 | Point Cloud Matters | (d) | 仿真点云 ≥ RGB；没有深度噪声 | NOT（对 RW 的问题） | full text |
| 2024-05 | ASGrasp | (a)(b) | IR stereo 直出深度：透明 7.7% → 100% | SUPPORT | full text |
| 2024-09 | D3RoMa | (a)(b) | 扩散 stereo：0.45 → 0.77 | PARTLY | full text |
| 2024-12 | Prompt Depth Anything | (b) | ACT 抓透明物体（表格不清） | PARTLY | full text（残缺） |
| 2025-01 | FoundationStereo | (b) | 零样本 SOTA；没有操作实验 | 未涉及 | full text + repo |
| 2025-09 | CDM / Manipulation as in Sim | (b)(d) | sim-to-real：raw 0/30 → 14–26/30；细叉子只部分恢复 | SUPPORT | full text |
| 2025-09 | RoboManipBaselines | (d) | DP3：ToF > D455（数字只在图中） | PARTLY | full text |
| 2025-12 | Fast-FoundationStereo | (b) | 快 10×+ | — | abstract |
| 2026-01 | EquiForm | (d) | 高斯噪声扫描：DP3 快速退化 | PARTLY | full text |
| 2026-02 → RSS 2026 | Robo3R | (c) | 前馈点云 vs D455：Insert Screw 15/16 vs 7/16；thin 5/5 vs 2/5 | PARTLY（小样本） | abstract + 浏览 |
| 2026-03 | R3DP | (c)(d) | DP3：GT 57.6% → DA2 28.2% | SUPPORT（受控） | full text |
| 2026-05/09 | StereoPolicy | (b)(c)(d) | ToolHang：3DDA GT 84% → FS 28% | PARTLY / 强信号 | full text |
| 2026-07 | 缝线跟随 IL | (e) | 深度方向错误占 20–35%，是主导失败 | SUPPORT（无深度设定） | full text |
| 2026-09 | StereoPatch | (b)(c) | FFS 89% > D435 73% > D405 51% | PARTLY（混杂） | full text |
| 2026-09 | TRACE | (e) | 只用 RGB；称深度对线缆不可靠 | PARTLY | full text |

---

## 3. 已确立的结论与开放问题

### 已确立（多篇独立、相互一致的证据）
1. **透明和反光物体**：raw active-stereo 深度会让下游抓取严重失效（透明物体 raw SR 约 8–39%）。补全或 learned stereo 能把它提升到 70–100%。证据来自 ClearGrasp、DREDS、ASGrasp、D3RoMa、SimNet 五条独立结果。限定条件：都是**抓取**，都是**桌面手持尺度物体**，都是**每条件几十次**。
2. **训练用深度的真实感很重要**：SimSense 和 CDM 两条独立结果都说明，干净深度训练的策略直接用到真实传感器上会显著退化，最差到 0/30。
3. **深度误差确实会传递到 3D 策略**，而且幅度很大：
   - R3DP：DP3 用 DA2 估计深度，成功率减半；
   - StereoPolicy：3DDA 用 FS 深度，84% → 28%；
   - DP3 README 和 RoboManipBaselines：D4xx stereo 比 ToF 差。
4. **从 IR/RGB 双目原始信号出发**（ASGrasp、D3RoMa、SimNet、StereoPolicy、StereoPatch）通常优于修补 raw depth，说明 raw depth 丢掉的信息在双目图像里还在。

### 开放问题（RW 能填的空白）
1. **没有任何受控研究给出"细结构宽度 × 传感器/深度源 × 策略成功率"的曲线**。
   - 相关文献把"细"和"透明/反光"混在一起；
   - 少数明确的细物体数字（Robo3R thin 5/5 vs 2/5、CDM 细叉子、StereoPatch）都是 5–30 次的单点；
   - 没有一篇按 px 宽度分层。
   - RW 的 S-curve（≤4.5 px 存活 0–10%，6–7 px 约 50%）加上策略扫描，是新的贡献。
2. **"更好的深度 → 更好的策略"在分布外和精密任务上只有零星证据**。精密插入只有 Robo3R 的 Insert Screw（16 次）和 StereoPolicy 的 ToolHang 消融（仿真）。其余几乎都是抓取或 pick-place。
3. **"丢失被填成背景深度"这种失效模式没有被单独研究**。
   - ClearGrasp 和 CDM 的 hole 噪声模型都假设缺失表现为洞或无效值。
   - CDM 作者承认：raw prompt 大面积错误时，CDM 会被误导。
   - RW 观察到的细结构 +90–160 mm 的背景填充，正是这种"自信的错误"。现有补全模型能否修正它，**尚无人测过**。
4. **传感误差和流水线误差的分解**：所有论文都只报告端到端成功率。没有人把"传感器丢失"与"crop、下采样、grid 丢失"分开计量（LITERATURE.md 的 H4 也得出了同样结论）。
5. **在 SGM 失效的尺度以下，learned stereo 和前馈重建能否恢复细结构**？FoundationStereo 只有定性图，Robo3R 有一个 1.5 mm 定性示例。这些都没有定量结果。

---

## 4. 值得复现的结果与笔记本可行性
硬件：RTX 4060 8 GB，23 GB RAM。

| # | sub-line | 复现内容 | 可行性 |
|---|---|---|---|
| R1 | (a)(b) | **在 RW 的 SAPIEN S-curve 场景上加一层"恢复器"**：同一组 IR 对或 raw depth，分别送进 SwinDRNet（DREDS 权重）、CDM-D435、FoundationStereo（ViT-S，`--scale 0.5`）/ Fast-FS。测细圆柱（0.5–10 mm，0.3–0.6 m）的存活率和宽度误差，看 S-curve 能左移多少。 | **高**，约 1–2 天。三者都是纯推理。FS 在 quarter 分辨率下峰值 2.3 GB（3090 实测），720p 的 half 分辨率约 10.5 GB 会超 8 GB，需用 quarter 或 ViT-S + 480p。FS 和 CDM 的推理目前只在 Linux/Docker 下验证过，要在 Windows 原生环境试，或通过 WSL2 用 CUDA。直接回答开放问题 1、3、5。 |
| R2 | (d) | **R3DP 式的受控降级**：在 robosuite/MimicGen 的 Threading 或 Square 上，用同一策略（建议 Adapt3R 并关闭 hand crop，或 encoder=dp3）在两种 test-time 深度下评估：GT depth，以及 "SAPIEN-stereo 风格降级"（按 S-curve 删除细像素并填背景深度）。可以只做 test-time 降级（零额外训练），也可以 train+test 同降级。 | **中**。复用 P3 的估算：减量训练约 8.7 h/次，两三个条件约 1–2 天。只做 test-time 降级时，只需对已有 checkpoint 做 50 次 rollout × 每次 62 s ≈ 1 h/条件。注意：MuJoCo 渲染没有 IR 散斑，所以"降级"只能是 RW 从 SAPIEN 标定出的经验 S-curve 映射，而不是物理仿真，需在报告中说明。 |
| R3 | (b)(d) | **StereoPolicy ToolHang 消融的小版本**：在 robomimic ToolHang 上训一个 RGB-D/3D 策略，测 GT depth 与 FS depth 的差距。 | **低到中**。ToolHang 每次 rollout 较长；FS 每帧推理在 4060 上可能 >1 s，评估很慢。建议预先离线算好 FS 深度，或只在 R1 中测 FS 的几何误差。 |
| R4 | (e)(a) | **用 APF-PF 数据点和 SimSense 的 D415 参数做 sanity check**：在 SAPIEN 中复现 640×480 的 D435 看 8 mm 线缆，比较点数和"<300 点"是否同一量级。 | **很高**，<半天。可以作为 RW 的 S-curve 与真实传感器之间最低限度的外部校验（目前 RESULTS.md 标注"Not calibrated"）。 |
| R5 | (c) | **Robo3R 在细结构上的 S-curve**（如果代码和权重发布）：约 970M 参数，fp16 权重约 2 GB，单帧推理在 8 GB 上可能可行。 | **待定**，代码发布情况 UNVERIFIED。由负责 Robo3R 的 agent 确认。 |

**各 sub-line 的首选**：
- (a)：R1 中的 SwinDRNet 部分；
- (b)：R1 中的 FS 和 CDM 部分；
- (c)：R5（看权重是否发布）；
- (d)：R2；
- (e)：R4。

**最小可发表组合**：R4 + R1 + R2。三者合起来是一条从"传感器丢失"经"恢复器能否找回"到"策略成功率变化"的完整链条，文献中目前没有。

---

## 5. 来源（均已用 WebFetch 打开）
- ClearGrasp：arxiv.org/abs/1910.02550；ar5iv.labs.arxiv.org/html/1910.02550
- SimSense：arxiv.org/abs/2201.11924；ar5iv.labs.arxiv.org/html/2201.11924
- DREDS：arxiv.org/abs/2208.03792；ar5iv.labs.arxiv.org/html/2208.03792
- ASGrasp：arxiv.org/html/2405.05648
- D3RoMa：arxiv.org/html/2409.14365
- SimNet：ar5iv.labs.arxiv.org/html/2106.16118
- FoundationStereo：arxiv.org/html/2501.09898；github.com/NVlabs/FoundationStereo
- Fast-FoundationStereo：arxiv.org/abs/2512.11130
- Prompt Depth Anything：arxiv.org/html/2412.14015
- CDM：arxiv.org/html/2509.02530
- StereoPolicy：arxiv.org/html/2605.09989
- StereoPatch：arxiv.org/html/2609.15509
- R3DP：arxiv.org/html/2603.14498
- Robo3R：arxiv.org/abs/2602.10101；arxiv.org/html/2602.10101
- Point Cloud Matters：arxiv.org/html/2402.02500
- RoboManipBaselines：arxiv.org/html/2509.17057
- EquiForm：arxiv.org/html/2601.17486
- DP3 README：github.com/YanjieZe/3D-Diffusion-Policy
- HANDLOOM：arxiv.org/abs/2303.08975
- TRACE：arxiv.org/html/2609.29103
- 缝线跟随：arxiv.org/html/2605.28736
- 触觉穿针：arxiv.org/html/2311.02396
- APF-PF：ar5iv.labs.arxiv.org/html/2010.08063
- Dex-Net 2.0：ar5iv.labs.arxiv.org/html/1703.09312
- Multi-stage cable routing（arxiv.org/abs/2307.08927）：读了摘要。它基于 RGB 视觉，没有感知失败分析，因与 RW 问题关系弱而未收录。
