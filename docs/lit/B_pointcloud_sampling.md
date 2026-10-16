# B · 点云表示、降采样与点预算：面向操作策略的批判性时间线综述（2017 → 2026-10）

日期：2026-10-15 · 分支 B · 作者：Claude Code（为 RW 所写）· 前置阅读：`RESULTS.md`、`LITERATURE.md`

**状态标记**（与 LITERATURE.md 一致）
- **VERIFIED (full text)**：读了 arXiv HTML/PDF 的方法和实验部分。
- **VERIFIED (abstract)**：只读了摘要或项目页。
- **UNVERIFIED**：只见于搜索摘要、凭记忆，或者原文打不开。不要引用。

**注意**：网页由抽取文本的工具读取，表格数字经过一个小模型转述。写进课程报告前，每个数字都要对照 PDF 再核一遍。凡是标"（推断）"的，是我的推理，不是论文的说法。

---

## 0. 结论先行

1. **到 2026-10，没有任何已发表的点数（N）消融是在精密任务上做的**（精密任务指穿针、插孔、mm 级间隙插入）。已有的点数曲线全部来自以下场景：
   - ModelNet 分类（PointNet）；
   - LIBERO-90（Adapt3R Table 17，按列名推断）；
   - 真机 Pick&Place（iDP3）；
   - RoboCasa 的按钮、旋钮、拉杆（Fourier-IL）；
   - RoboTwin Easy（R3D）。

   所以"N 不重要"在精密任务上**既没有被证明，也没有被证伪**。
2. **曲线平还是升，取决于两件事：有多少预算浪费在无关几何上，以及编码器能不能用上细节。**
   - **平的情况**：Adapt3R（特征 FPS，加 table/EE crop）；Fourier-IL 中**不加** Fourier features 的 baseline。
   - **上升后饱和的情况**：iDP3（**不 crop** 的自我中心点云，1024 → 4096：43 % → 54 %，p≈0.08）；PointNet 分类在约 1K 点饱和。
   - **与编码器容量交互**：R3D 的 ViT-tiny 在 8192 点反而下降，small/base 上升。Fourier-IL 只有加 FF 时点越多越好。
   - **据此提出的假说（推断）**：N 有用的前提是 (a) 预算被背景稀释，**并且** (b) 编码器能利用高频细节。PointNet/max-pool 类编码器满足不了 (b)，因为输出只由 ≤K 个 critical points 决定（PointNet 定理 2）。
3. **"256/512 点足够"是一条没有实验支撑的引用链。** DP3 只给了一句经验陈述，没有点数消融。EquiBot 说降点数"不损害性能"，但没有给表。Canonical Policy 降到 256 点时引用的是 PointNet++（引的是 FPS 本身）。EquiForm 又说 256 点不影响性能并引用 Canonical Policy；同一篇论文的真机失败分析却把"均匀降采样丢掉小物体细节"列为失败原因，自相矛盾。
4. **crop 的依赖性很强，但只在几何均匀采样（xyz-FPS）时强。**
   - DP3 Table VII：去掉 crop 后 78.3 → 45.3。Assembly 99 → 19、Stick-Push 97 → 40、Pen 43 → 14，Hammer/Door 不受影响。
   - Adapt3R（特征 FPS）的 world crop（Table 15）和 EE crop（Table 3）都只差约 1 个点。
   - 这和 RW 的 P2 结论一致：**crop 本身就是一种分配**。
5. **点在哪里比点有多少更重要，这条证据比 N 本身强，但都混入了其他变量。**
   - Ren et al. 2024：按类别等量采样 vs 全场景均匀采样，97.6 vs 61.4。
   - Ling et al. 2023：固定 512 点时，agent 身上的点越多越好。
   - Point Cloud Matters：先编码后 FPS（post）比先 FPS（pre）高约 0.14。
6. **没有任何论文把感知损失（sensing）和采样损失（sampling）分开测量。** 相关但不完整的有：
   - 3DDA 的深度噪声实验（只测 sensing 噪声）；
   - Fourier-IL 的 jitter 和体素实验（两者混在一起）；
   - Point Cloud Matters 的 pre/post sampling（只测 sampling 的信息损失，而且和架构混在一起）。

   RW 的 P1 + D 已经做到了这些论文没有做的事。
7. **对 RW 的直接含义**：Adapt3R Table 17 的平曲线**不能**外推到 Threading。原因有四：它（推断）在 LIBERO-90 上测，用的是特征 FPS，加了 hand crop，而 P2 已经证明 Threading 的针在 crop 后约为 0 点。**Adapt3R 的"DP3 地板"可能部分来自实现差异**：仓库 `dp3.yaml` 中 `use_layernorm: false`，而原 DP3 编码器带 LayerNorm；R3D 显示归一化方式能让成功率在 1 % 和 60 % 之间翻转。
   - 对照数据：EquiDiff 报告的 DP3（1024 点，xyzrgb，4 相机）在 Threading D2 上有 12 %（100 demo）/ 23 %（200 demo）。
   - 这一点是推断，需要实验确认。

---

## 1. 通用采样器（简要）

| 方法 | 日期 / venue | 主张（转述） | 证据 | 判定 | 对机器人精密任务的意义 | 状态 |
|---|---|---|---|---|---|---|
| **PointNet** (Qi et al.) | CVPR 2017 | max-pool 使全局特征只由一个 critical point set 决定，其大小 ≤ 瓶颈维度 K，所以对缺点很鲁棒 | ModelNet40：缺 50 % 点，精度只降 2.4 %（furthest）/ 3.8 %（random）；点数增加时性能上升，**约 1K 点饱和**；64 点也"decent"；分割失败案例中"小部件被附近大部件覆盖" | SUPPORTED（分类） | **关键机理**：DP3 编码器就是 PointNet + max-pool。**平的 N 曲线可能反映编码器只用了少数 critical points，而不是信息不需要**。细结构点若不成为 critical point，就等于不存在 | VERIFIED (full text, PDF) |
| **PointNet++ / FPS** (Qi et al.) | 2017（NeurIPS 2017，venue UNVERIFIED） | 分层局部特征；点集密度不均时，均匀密度训练的网络会显著退化，需要多尺度分组 | 分类、分割基准 | SUPPORTED（通用视觉） | FPS 按几何覆盖分配点，与"任务重要性"无关。RW P1 已经定量：细圆柱只得到 1–2 % 的点 | VERIFIED (abstract) |
| **Learning to Sample / S-NET** (Dovrat, Lang, Avidan) | CVPR 2019 | FPS 与任务无关；学习任务相关的采样更好 | 两个标准数据集上多个任务优于 FPS | PARTLY（只有分类、检索等，没有控制任务） | 证明"按任务采样"在感知任务上可行，但没有闭环控制证据 | VERIFIED (abstract) |
| **SampleNet** (Lang, Manor, Avidan) | CVPR 2020 | 可微松弛：采样点是输入点的软混合，能端到端训练 | 分类、重建、配准，均优于 FPS 和学习型方法 | PARTLY（同上） | 可作为 H5（可学习采样器）的候选；**至今没有找到用动作损失训练它的策略论文** | VERIFIED (abstract) |
| **APES** (Wu et al.) | 2023（CVPR 2023，venue UNVERIFIED-snippet） | 用 attention 选取物体轮廓（edge）上的显著点，不生成新点 | "常见基准"（分类、分割） | PARTLY | 偏好边缘与细结构的思路接近 `w_thin` | VERIFIED (abstract) |
| **REPS** (Zhang et al.) | arXiv 2403.05047，2024-03 | 学习型采样器倾向聚集在高特征强度区域，会**损害小尺度结构**；用"去掉该点再由邻域重建"的难度给点打分 | 多个常见任务（摘要层面） | PARTLY | 它点名的失效模式正是"小尺度结构被挤掉"，与 RW 的问题一致，但只在形状任务上测过 | VERIFIED (abstract) |
| **CFPS** (Bhardwaj et al.) | arXiv 2411.16995，2024-11 | 用网络预测曲率，把 FPS 集中低曲率的点换成未选中的高曲率点；用 RL 训练，比可微采样稳定 | 分类、分割、补全 | PARTLY | "曲率加权 FPS"已经存在，RW 的 `w_thin` 作为采样器不新 | VERIFIED (abstract) |
| **LFPS** | 据称是 ICLR 2025 投稿 | — | 两次搜索都没找到 | — | 不要引用 | UNVERIFIED |

**小结**：通用采样器文献的共同点是：只在形状级任务上评估；不考虑多相机密度差；不考虑传感器丢失细结构；不闭环。所以"有人做过非均匀采样"不等于"有人证明它对控制有用"。

---

## 2. 机器人策略：逐篇评审（按时间顺序）

### 2.1 Ling et al., "On the Efficacy of 3D Point Cloud RL"（arXiv 2306.06799，2023-06）— VERIFIED (full text)
- **主张**：固定 512 点时，让更多点落在 agent 身体上（而不是地面上），表现更好。
- **证据**：
  - DM Control（PlaNet 基准）；数字只在 Fig. 8 里；没写 seed 数。
  - ManiSkill 设置里预设了**按语义配额**：目标物体 800 点、机器人 400 点（App. A.2.5）。
- **判定**：PARTLY。方向清楚，但任务是运动控制，不是精密操作；数字不在正文里。
- **局限**：不是操作任务；没有测总点数；配额是人工设定的。
- **对 RW 的含义**："按类别给配额"在 2023 年就是默认做法（ManiSkill）。这支持"分配比总量更重要"，但没有精密任务证据。

### 2.2 DP3（Ze et al.，arXiv 2403.03954，RSS 2024）— VERIFIED (full text)
- **表示**：
  - 单相机，84×84 深度图，xyz，不用颜色；
  - bounding box crop 去掉桌面和地面；
  - FPS 到 512 或 1024 点；
  - 编码器是 MLP（3→64→128→256，带 LayerNorm）+ max-pool。
- **关于点数的主张**："512 or 1024 points is sufficient for all the tasks"。**论文里没有点数消融，也没有 FPS vs 随机/均匀采样的对比**，只给了理由（FPS 覆盖更好、随机性更小）。
- **crop 消融（Table VII）**：
  - 6 个任务：Adroit Hammer/Door/Pen，MetaWorld Assembly/Disassemble/Stick-Push。
  - 每个任务 10 demo，3 seed。
  - 平均 78.3 → 45.3。Pen 43 → 14，Assembly 99 → 19，Stick-Push 97 → 40，Disassemble 69 → 32；Hammer 100 → 98，Door 62 → 69。
  - 指标是"每 200 epoch 评估 20 回合，取最高 5 次的平均"，**偏乐观**。
- **编码器消融（Table V）**：PointNet++ 2.2、PointNeXt 2.3、Point Transformer 1.0，都远低于 DP3 编码器的 78.3。
  - R3D（§2.18）后来把这归因于 BatchNorm，而不是架构本身。
- **判定**：
  - 关于 crop 的主张：SUPPORTED（效应大，而且跨任务）。
  - "512/1024 足够"：NOT（没有证据，只是经验陈述）。
- **局限**：
  - crop 消融把两件事混在一起（推断）：去掉 crop 后，(a) 同样 N 个 FPS 点被摊到桌面和地面上，**等于目标物体的点预算下降**；(b) 背景作为分布外干扰进入了输入。实验没有把二者分开。例如可以加一组"不 crop 但 N 放大到让目标点数相同"的对照，但论文没有做。
  - 没有任何精密任务。
- **对 RW 的含义**：这是"点放在哪里很重要"的最强旧证据。它同时说明，在 xyz-FPS 下，N 的效应与 crop 纠缠在一起。

### 2.3 Point Cloud Matters（Zhu et al.，arXiv 2402.02500，v3 2024-10；venue UNVERIFIED）— VERIFIED (full text，前约 75 %)
- **主张**：
  - 点云在 19 个任务上平均排名最好；
  - 坐标比颜色重要；
  - **post-sampling**（先在完整点云上编码，再在特征图上 FPS 选种子并做 kNN 池化）优于 **pre-sampling**（先 FPS 再编码）。
- **证据（Table 6，ManiSkill2，只有均值）**：

  | 编码器 | 策略 | pre | post |
  |---|---|---|---|
  | PointNet（xyz+rgb） | ACT | 0.31 | 0.45 |
  | PointNet（xyz+rgb） | DP | 0.39 | 0.45 |
  | SpUNet | ACT | 0.21 | 0.41 |
  | SpUNet | DP | 0.19 | 0.41 |

- **判定**：PARTLY。post 版本同时改了架构（加了 kNN 分组），所以差距不全是"降采样造成的信息损失"。点数没有写，也没有扫。
- **对 RW 的含义**：这是**唯一一个近似测量"采样前丢失信息的代价"的结果**（约 0.06–0.22），但没有涉及传感器，也没有精密任务。它和 Adapt3R 的特征 FPS 属于同一类（先有特征，再选点）。

### 2.4 3D Diffuser Actor（Ke et al.，arXiv 2402.10885；CoRL 2024，venue UNVERIFIED）— VERIFIED (full text)
- **表示**：
  - CLIP-RN50 特征图的每个 patch 是一个 3D token（patch 内深度取平均）；多视角聚合。
  - **用 FPS 只保留部分视觉 token 以节省计算**：RLBench 20 %，CALVIN 33 %。
  - 图像 256×256（RLBench）、200×200（CALVIN）。
- **点数/token 数消融**：没有。
- **精密任务**：RLBench 多视角 Insert Peg 65.6 %、Place Cups 24.0 %、Stack Cups 47.2 %。附录把"末端位姿预测不准"列为高精度任务的主要失败模式。
- **sensing**：单视角深度加噪声，σ=0.01 时 78.4 → 72.4，σ=0.03 时 → 50.1（3 seed × 25 回合）。**这测的是传感器噪声，不是采样**。
- **判定**：关于采样没有主张，所以无从判定。噪声结果 SUPPORTED。
- **局限**：这是关键帧策略；20 % FPS 比例的影响没有测。
- **对 RW 的含义**：它是"patch 级稀疏 token + FPS"的另一种实例，与 Adapt3R 的 32×32 网格同源，**分辨率瓶颈同样在特征图上**（推断）。

### 2.5 EquiDiff（Wang et al.，arXiv 2407.01812；CoRL 2024，venue UNVERIFIED）— VERIFIED (full text)
- **表示**：
  - EquiDiff 用 4 相机构建 64³ 体素（4 通道）。
  - DP3 baseline 用 1024×6（xyzrgb）点，只保留"above the table"的点；降采样方法没写。
- **关于点数的消融**：没有。
- **关键数字（Table 6，3 seed，取 50 次评估中的最大值，偏乐观）**：

  | 任务 | EquiDiff (100 / 200 demo) | DP3 (100 / 200 demo) |
  |---|---|---|
  | Threading D2 | 38.7 / 52.7 | **12.0 / 23.3** |
  | Square D2 | 38.7 / 48.0 | 6.7 / 6.0 |

- **对 RW 的含义**：**DP3 在 Threading 上并不是天然为 0**。Adapt3R 报告的 0.2 %（D1，1000 demo）很可能与相机数（2 vs 4）、颜色、归一化或实现有关（推断）。这削弱了"DP3 在我们的任务上必然是地板"的结论。

### 2.6 EquiBot（Yang et al.，arXiv 2407.01479；CoRL 2024，venue UNVERIFIED）— VERIFIED (full text)
- **表示**：单视角、**物体中心**的点云（真机用 Grounded-SAM + DEVA 分割，只保留相关物体）。真机 1024 点，Can/Square 用 256/512 点；采样方法没写。
- **主张**：减少点数会让训练更快，并且"不损害性能"（App. E）。
- **证据**：**没有给表或图**。
- **判定**：NOT（关于点数）。
- **局限**：分割已经替策略完成了分配，所以点数不敏感是意料之中的。
- **对 RW 的含义**：这是"分配做对了，N 就可以很小"的一个间接例子，但没有证据。

### 2.7 iDP3（Ze et al.，arXiv 2410.10803，2024-10；IROS 2025 来自 repo 标题，UNVERIFIED-snippet）— VERIFIED (full text)
- **表示**：
  - 头戴 L515，在**相机坐标系**下工作；
  - **不做 crop**，理由是自我中心视角难以去掉背景和桌面；
  - 用"体素 + 均匀"级联采样取代 FPS（为了速度）；
  - 默认 4096 点。
- **点数消融（Table III，真机 Pick&Place，4 种设置，每行约 130 次试验）**：

  | 点数 | 成功数 / 试验数 | 成功率 |
  |---|---|---|
  | 1024 | 56/129 | 43 % |
  | 2048 | 65/128 | 51 % |
  | 4096 | 75/139 | 54 % |
  | 8192 | 72/132 | 55 % |

  - 作者说法：在他们的任务上"gets saturated"。
  - 我的检验：1024 vs 4096 双比例 z ≈ 1.7，**p ≈ 0.08**。seed 数没有报告，应该是每个设置 1 个策略。
- **判定**：PARTLY。趋势一致，但统计上处于临界水平；每个设置一个训练种子；混在一起的因素是：杯子和手大小相近，属于"中等精度"。
- **局限**：
  - 4 个子设置中，3rd-1/3rd-2 两列（第三人称视角）上 N 并没有单调效应（例如 3rd-1：18 → 17 → 19 → 14）。
  - 没有 crop 对照，所以不知道"更多点有用"是不是因为"背景占走了预算"。
- **对 RW 的含义**：这是**唯一一条在 3D 策略上明确上升的点数曲线**，而它恰好出现在**不 crop** 的设置里。这支持第 0 节的假说：N 的作用与预算被稀释的程度有关。

### 2.8 PointPatchRL（Gyenes et al.，arXiv 2410.18800；CoRL 2024 / PMLR 270）— VERIFIED (full text)
- **表示**：
  - 128×128 深度图；
  - 体素（sofaenv 5 mm）后随机降到 ≤1000 点，或者随机降到 ≤800 点；
  - FPS 选中心 + kNN（k=32）组成 patch，再送入 transformer；
  - 包含 ThreadInHole 任务。
- **消融**：只对 k ∈ {8, 16, 32} 做了，结论是"相对鲁棒"。**没有点数、体素或采样消融**。
- **判定**：关于采样没有主张。
- **对 RW 的含义**：同一组作者后来做了 Fourier-IL，那篇才真正碰到点数问题（§2.19）。

### 2.9 Ren et al., "Learning Generalizable 3D Manipulation With 10 Demonstrations"（arXiv 2411.10203，2024-11；venue 未写）— VERIFIED (full text)
- **主张**：按类别等量采样（背景、每个任务相关物体各取相同点数，共 1024 点）优于全场景均匀采样。
- **证据**：
  - Table II 平均值：Ours 97.6 vs wo/cat（全场景均匀采样）**61.4**；
  - MetaWorld 10–11 个"最难"任务；主实验每个任务 60 次试验，seed 0/1/2；
  - 掩码来自 SAM + Cutie，不是 GT。
- **判定**：PARTLY。效应很大（+36 点），但：
  - 正文没有说明 wo/cat 是否仍然使用类别标签或掩码特征；
  - 消融的试验数没有报告；
  - 没有逐任务结果；
  - MetaWorld 不是精密任务。
- **对 RW 的含义**：这是**截至目前对"固定预算下分配更重要"最直接的消融**，几乎就是 RW 的"mask-FPS / 类别配额" baseline。RW 必须引用它，并在 Threading 上复现它的思路，因为 reviewer 会问"类别配额是不是就够了"。

### 2.10 FPV-Net（arXiv 2502.12320，2025-02；venue 未写）— VERIFIED (full text)
- **表示**：4096 点，FPS 选 256 个中心，kNN 32，得到 256 个 token。
- **点数/采样消融**：没有。
- **相关观察**：RoboCasa 中需要精确抓杯的 Coffee 任务上，以点云为条件反而会掉分。
- **对 RW 的含义**：说明 patch 化本身并不能自动解决精度问题。在本综述里只是一个旁证。

### 2.11 Adapt3R（Wilcox et al.，arXiv 2503.04877；CoRL 2025）— VERIFIED (full text，含附录)
- **表示**：
  - CLIP-RN50 特征图，xyz 用最近邻缩放到特征图大小；
  - 转到 EE 坐标系，去掉 z<0（"cropping out most of the arm"）；
  - world crop（"entire table is visible"）；
  - **按特征距离做 FPS**，p=512。
- **点数（Table 17，BAKU 头）**：

  | 列 | p=128 | p=256 | p=512 | p=1024 |
  |---|---|---|---|---|
  | Orig. | 0.917 | 0.919 | 0.919 | 0.918 |
  | IIWA | 0.725 | 0.745 | 0.718 | 0.672 |

  - 作者结论："not particularly sensitive"。
  - **基准没有写明**。列名（Orig / UR5e / Kinova3 / IIWA / Small / Medium / Large）以及 Orig≈0.919（与 Table 3 中 LIBERO-90 的 91.9 一致）都表明是 **LIBERO-90**（推断）。seed 数没有写。
- **crop（Table 15，同一套设置）**：
  - None / Loose / Tight-No-EE / Tight，Orig 列分别为 0.917 / 0.914 / 0.913 / 0.919，几乎一样；
  - 只在相机变化时有"noticeable"的提升。
- **Table 3（LIBERO-90，BAKU）**：
  - No EE Crop 平均 79.2 vs 80.0；
  - **Position-FPS 71.4 vs 特征 FPS 80.0**。正文说"6.6 %"，与表不符。差距主要来自相机旋转列：θ=1.0 时 65.1 vs 82.9。**原始视角下二者相同**（91.6 vs 91.9）。
- **App. A**：作者自己诊断 DP3 在高精度任务上失败，原因是稀疏点云"缺乏辨别对齐所需的粒度"。
- **判定**：
  - "对 p 不敏感"：在 LIBERO-90 上 SUPPORTED；**推广到精密任务：NOT（没有测）**。
  - 特征 FPS 优于 xyz-FPS：只在相机变化下 SUPPORTED，原视角下 NOT。
- **局限**：
  - Table 17 在 LIBERO-90 上测，没有精密任务；
  - 特征 FPS 加两层 crop 已经把背景去掉了，所以 p 的效应被预先抹平；
  - 32×32 的 xyz 网格才是真正的分辨率上限，但从来没有被消融（RW P2 已定位到 `adapt3r.py:197-200`）；
  - 作者对 DP3 的诊断是"粒度不足"，而他们的修复是加语义特征，**并没有加粒度**。
- **对 RW 的含义**：Table 17 不能拿来反驳 H1。RW 的 P2 已经从机理上解释了它：在 Threading 上，crop 之后候选点里几乎没有针。

### 2.12 Canonical Policy（Zhang et al.，arXiv 2505.18474，v2 2025-11）— VERIFIED (full text)
- **表示**：4 相机，FPS 到 256 点；理由是"computational efficiency without compromising performance"，引用 [48]（正文中指 PointNet++）。
- **点数消融**：通读全文都没有找到。
- **数字（D2，200 demo，3 seed × 50 次初始化）**：DP3 Threading 8 %、Square 3 %、Coffee 43 %；iDP3 6 / 1 / 40 %。
- **判定**：关于 256 点：NOT（没有实验，而且引用的文献并没有做过这个实验）。

### 2.13 Bach et al., informed point cloud sampling（IEEE CASE 2025，DOI 10.1109/CASE58245.2025.11163943）— VERIFIED (project page + abstract)
- **主张**：在 teacher-student RL→IL 框架中，用辅助头估计"抓取点到物体中心的距离"，再结合 EE 位置定位物体中心，生成物体中心点云并拼上合成的机器人点云；在**显著降低点云密度**的同时性能与 baseline 相当。
- **证据**：
  - 项目页上没有给出点数，也没有仿真成功率；
  - 真机抓取 12 个物体 × 5 次 = 51/60；在 9 个可比物体上 37/45 vs Wang et al. 34/45。
- **判定**：PARTLY（"密度降低而不掉性能"的数字在项目页上看不到；全文没读）。
- **局限**：
  - 任务是抓取，不是精密任务；
  - 最常见的失败是"由于精度不足而反复轻微抓偏"，恰恰是精度问题。
- **对 RW 的含义**：这是"以 EE / 物体为中心分配点"的先例，与 RW 的 gripper-ball 采样器相近。

### 2.14 Hybrid FPS（Dong, An et al.，ICIRA 2025，LNCS 16075）— VERIFIED (full text，来自 LITERATURE.md)
- **方法**：一半（或 40 %）的 512 点由"曲率 + 局部密度"加权 FPS 选出，比例按任务类型手工设定；**没有分割**。
- **证据**：MetaWorld 9 个任务，单相机，10 demo，乐观指标（top-3 checkpoint）；**没有隔离采样器的消融**（采样器、transformer 编码器和 SE 模块同时改了）。
- **判定**：NOT（关于采样器本身的贡献）。
- **对 RW 的含义**：只作为"几何加权 FPS 已用于策略"的先例引用。

### 2.15 PointMapPolicy（Jia et al.，arXiv 2510.20406；NeurIPS 2025）— VERIFIED (full text，v2)
- **主张**：降采样有"information-fidelity tradeoff"，会丢掉精密操作所需的细节；所以直接用**结构化点图**（RoboCasa 128×128，不降采样）加 2D 骨干网络。
- **证据**：
  - RoboCasa 16 个任务，3 seed；
  - CoffeeServeMug：PMP-xyz 69.3 vs DP3 21.3；
  - **但 baseline 同时换了编码器**：PointNet-xyz（FPS 1024）或 PointPatch（256×32），而 PMP 用的是 ConvNeXt 加 xLSTM；
  - 没有点图分辨率消融，也没有"同一编码器、降采样 vs 不降采样"的对照。
- **判定**：PARTLY。"不降采样更好"与"2D 骨干更好"混在一起，无法分开。
- **对 RW 的含义**：不降采样是预算问题的一个极端答案。但 128×128 本身就是一个由传感器决定的预算，在 RW 的 Threading 上，针在全分辨率时也只有约 52 点。

### 2.16 EquiForm（Zhang, She，arXiv 2601.17486，2026-01）— VERIFIED (full text)
- **主张**：
  - 降到 256 点（FPS）"does not affect final task performance"，引用 Canonical Policy；
  - 另一方面，失败分析（§VI-D，真机 Table Organization 和 Cloth Folding）说均匀降采样会让小物体代表性不足，建议使用自适应采样。
- **证据**：**两方面都没有实验**：没有点数消融，也没有在 256 点以外重跑失败案例。
- **数字（D2）**：Threading DP3 8 / Canonical 15 / EquiForm 39；Square 3 / 15 / 37。
- **判定**：两个主张都是 NOT（没有证据），而且彼此矛盾。
- **对 RW 的含义**：可以当作"领域内已经意识到问题"的动机引用，不能当证据。

### 2.17 Attention-DP3（Yan et al.，arXiv 2609.13318，ECCV 2026）— VERIFIED (full text，来自 LITERATURE.md)
- **做法**：用 Grounding-DINO 加 SAM2 生成掩码，构造每个点的 targetness / saliency / backgroundness 通道，经 FiLM 条件化。**点集和点数完全不变**。
- **证据**：MetaWorld 0.669 → 0.726，真机 SO101 0.52 → 0.73。
- **判定**：关于采样没有主张。
- **对 RW 的含义**：这是"用掩码做条件"而不是"用掩码分配点"。RW 可以做一个直接对比：同一个掩码，用来条件化 vs 用来花预算。

### 2.18 R3D: Revisiting 3D Policy Learning（Hong et al.，arXiv 2604.15281，2026-04）— VERIFIED (full text)
- **主张**：
  - 以往 3D 策略换强骨干后会退化，主要原因是 BatchNorm；
  - DP3 常见实现缺少数据增强；
  - 全局池化是一个瓶颈。
- **证据**：
  - Table 1：PointNet+BN 1.0 vs +LN 59.6；Uni3D+BN 0.0 vs +LN 64.7。
  - **点数 × 编码器（Table 2 vs Table 4，5 个 RoboTwin Easy 任务）**：

    | 编码器 | 1024 点 | 8192 点 |
    |---|---|---|
    | ViT-tiny | 83.8 | 68.0 |
    | ViT-small | 76.8 | 81.8 |
    | ViT-base | 73.0 | 80.2 |

  - 混杂因素：每个编码器都按对应点数**重新预训练**；Table 4 的标题写 8192，正文却说"1024-point setting"，自相矛盾；seed 没有报告。
  - ManiSkill2 PegInsertion：grasp 97 / align 75 / insert 21，但没有做点数消融。
- **判定**：
  - BN → LN：SUPPORTED。
  - 点数需要和编码器容量匹配：PARTLY（混杂因素多）。
- **对 RW 的含义**：
  - (a) **点数效应依赖于编码器容量**。在小编码器上加点会掉分，这是"平曲线 ≠ 不需要信息"的又一个例子。
  - (b) Adapt3R 仓库的 DP3 编码器默认 `use_layernorm: false`（我读的是 `third_party/Adapt3R/config/algo/encoder/dp3.yaml`），与原始 DP3 的 LayerNorm 不同。这可能是 Adapt3R 中"DP3 ≈ 0 %"的部分原因（推断）。

### 2.19 Fourier-IL（Gyenes et al.，arXiv 2606.12334，ICML 2026）— VERIFIED (full text，前约 93 %)
- **表示**：
  - 多相机点云合并到世界坐标系，先随机降到 32768 点，再做 **1 cm 体素降采样**；
  - ManiSkill 去掉桌面和背景。
- **主张**：点云策略受谱偏置（spectral bias）限制，忽略高频几何；把坐标投影到 Fourier 特征可以缓解。
- **点数实验（Fig. 6，RoboCasa 8 个按钮/拉杆/旋钮任务，PointPatch，5 seed）**：
  - 通过增大体素来减少点数；
  - **baseline 在大幅降采样下"essentially unaffected"**（曲线平）；
  - **加 FF 后**，点越多收益越大，小点云时差距明显缩小（正文写"22k"，疑为笔误）；
  - 具体体素大小和点数只出现在图中，没有读到。
- **sensing 相关**：σ=5 cm 的抖动会抹掉细节，但 FF 仍然是 24 % vs 13 %，作者承认这部分可能来自学习动态。
- **判定**：
  - 谱偏置假说：PARTLY（没有实验把输入分辨率和编码器偏置分开）。
  - "FF 让点数变得重要"：在 RoboCasa 上 SUPPORTED。
  - 在精密任务上：NOT（引言用插孔作动机，但没有做插孔实验）。
- **局限**：
  - 1 cm 体素对 1–2 mm 的针或线来说，**等于在传感器之后又加了一道分辨率上限**；
  - 任务不是精密任务。
- **对 RW 的含义**：这是**对"Adapt3R Table 17 平"最有力的替代解释**：平曲线可能来自编码器用不上额外的点，而不是信息无用。RW 的 P4 应该把编码器能力也当作一个因素，例如 DP3 编码器 ± LayerNorm，或者 nerf 位置编码（Adapt3R 已有 `xyz_proj_type: nerf`）。

### 2.20 其他已核实、与本分支相关的条目（来自 LITERATURE.md，未重读）
- **SPHINX**：2 个第三人称相机，均匀 FPS 到 1024 点，加显著性头；没有密度分配。
- **Compose-by-Focus**、**Part-Guided 3D RL**：
  - 掩码后再 FPS、按 part 采样等细节只见于搜索摘要，**UNVERIFIED**；
  - 只有摘要层面得到核实。

---

## 3. 三个专题

### (i) 所有已发表的点数（N）消融

| 论文 | 变量 / 取值 | 任务 | 精密任务？ | seed / 试验 | 曲线 | 是否和别的变量混在一起 |
|---|---|---|---|---|---|---|
| PointNet 2017 | 输入点数；缺失比例 | ModelNet40 分类 | 否 | — | 上升，约 1K 饱和；缺 50 % 只降 2–4 % | 无（分类任务） |
| Ling et al. 2023 | 固定 512 点，agent 与地面的点比例 | DMC | 否 | 没写 | agent 份额越大越好（分配，不是总量） | 只在图中 |
| iDP3 2024 | 1024 / 2048 / 4096 / 8192 | 真机 Pick&Place，4 种设置 | 中等精度 | 每行约 130 次，1 个策略 | **43 → 51 → 54 → 55 %**，上升后饱和，p≈0.08 | 不 crop；自我中心；体素 + 均匀采样 |
| Adapt3R 2025 Table 17 | p = 128 / 256 / 512 / 1024 | LIBERO-90（推断）+ 跨机器人/相机 | 否 | 没写 | **平**（Orig 0.917–0.919）；跨机器人列 ±3–7 点，不单调 | 特征 FPS + world crop + EE crop |
| R3D 2026 | 1024 vs 8192 × ViT 大小 | RoboTwin Easy 5 任务 | 否 | 没写 | tiny 下降，small/base 上升 | 每个点数重新预训练；标题与正文矛盾 |
| Fourier-IL 2026 | 体素大小 → 点数 | RoboCasa 8 个按钮/拉杆/旋钮 | 否 | 5 seed | baseline **平**；+FF 上升 | 与编码器交互 |
| DP3 / EquiBot / Canonical / EquiForm | 只有陈述 | — | — | — | **没有实验** | — |
| PointPatchRL / PointMapPolicy / FPV-Net / 3DDA / EquiDiff / PointFlowMatch | 没有点数消融 | — | — | — | — | — |

**结论**：在精密任务上没有任何点数曲线。平曲线都出现在"背景已被去掉"（crop 或特征 FPS）或"编码器用不上细节"的条件下；上升曲线出现在"没有 crop"或"编码器加强"的条件下。这一模式与"N 本身不重要、重要的是落在目标上的有效点数和编码器能力"的解释一致（推断，需要实验）。

### (ii) 有没有论文把 sensing 损失和 sampling 损失分开？
**没有。** 最接近的几项：
- **只测 sensing 一侧**：
  - 3DDA 的深度高斯噪声（σ=0.03 时 78 → 50）；
  - DP3 README 说 D435 点云质量差，可能导致 DP3 失败；
  - iDP3 承认观测"quite noisy"；
  - Robo3R（来自 LITERATURE.md）：用更好的几何替换原始 D455 深度后，Insert Screw 从 7/16 升到 15/16。这是"感知提升，带来精密任务提升"的证据，但没有采样维度。
- **只测 sampling 一侧**：
  - Point Cloud Matters 的 pre vs post FPS（与架构混在一起）；
  - Ren et al. 的类别等量 vs 均匀采样；
  - Adapt3R 的特征 FPS vs xyz-FPS。
- **两侧混在一起**：Fourier-IL 的体素降采样（分辨率）和 σ 抖动（噪声），但没有在同一任务上做 2×2 设计。
- **RW 的 P1 + D 已经提供了这些论文都没有的工具**：P1 显示 ≤2 mm 时，原始点云本身只有约 54 点（1 mm）；D 显示 ≤4.5 px 宽的结构几乎全部丢失，并被填成背景深度。下一步只需要在策略层面做一个 2×2：理想深度 vs 立体深度 × 均匀 FPS vs 分层加权。

### (iii) 对 crop 的依赖
| 证据 | 采样器 | crop 效应 |
|---|---|---|
| DP3 Table VII | xyz-FPS，512/1024 | **大**：78.3 → 45.3，6 个任务中 4 个大幅下降 |
| DP3 README | 同上 | "highly suggested to crop out the table/background" |
| iDP3 | 体素 + 均匀，不 crop | 不 crop 时 N 从 1024 → 4096 有提升（间接证据） |
| Adapt3R Table 15 / Table 3 | 特征 FPS | **小**：原视角下 ≤0.6 点；相机变化时有可见提升 |
| EquiDiff DP3 baseline | — | 只保留"above the table"（默认就 crop） |
| RW P2 | Adapt3R 默认（特征 FPS + hand crop） | **反方向**：hand crop 把针从 52 点削到 5 点（全分辨率时），使关键几何约为 0 |

**解读（推断）**：crop 是一种粗粒度的分配。当采样器对任务无感（xyz-FPS）时，crop 承担了全部分配工作，所以效应大；当采样器有特征感知时，crop 是冗余的。但 crop 也可能**删掉关键几何**（RW P2 的 hand crop）。没有任何论文报告过 crop 的这一失效模式，这是 RW 可以写的一个具体贡献点。

---

## 4. 时间线表

| 日期 | 论文 / venue | 表示与预算 | 点数 / 采样 / crop 证据 | 精密任务？ | 判定（关于采样或预算） | 状态 |
|---|---|---|---|---|---|---|
| 2016-12 / CVPR 2017 | PointNet | 原始点 + max-pool | 约 1K 饱和；critical set ≤ K；缺 50 % 只降 2–4 % | 否 | SUPPORTED（分类） | VERIFIED (full text) |
| 2017-06 | PointNet++ | FPS + 分组 | 密度不均会退化 → 多尺度分组 | 否 | SUPPORTED（通用） | VERIFIED (abstract) |
| 2018-12 / CVPR 2019 | S-NET | 学习型采样 | 优于 FPS（形状任务） | 否 | PARTLY | VERIFIED (abstract) |
| 2019-12 / CVPR 2020 | SampleNet | 可微采样 | 优于 FPS（分类、重建、配准） | 否 | PARTLY | VERIFIED (abstract) |
| 2023-02 | APES | 边缘 attention 采样 | 形状基准 | 否 | PARTLY | VERIFIED (abstract) |
| 2023-06 | Ling et al. 3D PC RL | 按类别配额（800/400） | agent 份额越大越好 | 否 | PARTLY | VERIFIED (full text) |
| 2024-02 | Point Cloud Matters | FPS pre vs post | post 高约 0.06–0.22 | 否 | PARTLY | VERIFIED (full text) |
| 2024-02 / CoRL 2024* | 3D Diffuser Actor | patch token，FPS 留 20 % | 没有 token 数消融；深度噪声敏感 | 部分（Insert Peg） | — | VERIFIED (full text) |
| 2024-03 / RSS 2024 | DP3 | 单相机，xyz，FPS 512/1024，crop | **crop 消融大**；没有点数消融 | 否 | crop SUPPORTED；N NOT | VERIFIED (full text) |
| 2024-03 | REPS | 重建打分采样 | 保护小尺度结构（形状） | 否 | PARTLY | VERIFIED (abstract) |
| 2024-07 / CoRL 2024* | EquiDiff | 64³ 体素；DP3 baseline 1024 xyzrgb | DP3 Threading D2 12 / 23 % | Threading、Square | — | VERIFIED (full text) |
| 2024-07 / CoRL 2024* | EquiBot | 物体中心，256–1024 点 | "降点不伤性能"，没有数据 | Can/Square | NOT | VERIFIED (full text) |
| 2024-10 | iDP3 | 自我中心，不 crop，4096 点 | **1024 → 4096：43 → 54 %**，然后饱和 | 中等 | PARTLY | VERIFIED (full text) |
| 2024-10 / CoRL 2024 | PointPatchRL | 体素 5 mm，≤1000 点，patch | 只做了 k 消融 | ThreadInHole（没有点数消融） | — | VERIFIED (full text) |
| 2024-11 | Ren et al. 10 demos | 按类别等量采样 1024 点 | **97.6 vs 61.4（均匀）** | 否 | PARTLY | VERIFIED (full text) |
| 2024-11 | CFPS | 曲率加权 FPS | 形状任务 | 否 | PARTLY | VERIFIED (abstract) |
| 2025-03 / CoRL 2025 | Adapt3R | 32×32 特征网格，特征 FPS，p=512，EE/table crop | **p 曲线平（LIBERO-90，推断）**；特征 FPS 只在相机变化时更好；crop 效应小 | 否（Table 17） | 在 LIBERO 上 SUPPORTED；推广到精密任务 NOT | VERIFIED (full text) |
| 2025-05 | Canonical Policy | 256 点 FPS | 没有实验 | Threading、Square | NOT | VERIFIED (full text) |
| 2025 / CASE 2025 | Bach et al. | 物体中心 + 合成机器人点 | 密度降低、性能相当（项目页无数字） | 否（抓取） | PARTLY | VERIFIED (project page) |
| 2025-10 / ICIRA 2025 | Hybrid FPS | 50/50 曲率密度加权 FPS | 没有隔离消融 | 否 | NOT | VERIFIED (full text) |
| 2025-10 / NeurIPS 2025 | PointMapPolicy | 128×128 点图，不降采样 | 与编码器混在一起 | Coffee 插杯 | PARTLY | VERIFIED (full text) |
| 2026-01 | EquiForm | 256 点 FPS | 两个主张都没有实验，且互相矛盾 | Threading、Square | NOT | VERIFIED (full text) |
| 2026-04 | R3D | 1024 / 8192 点，FPS | 点数 × 编码器交互；BN → LN | PegInsertion（没有点数消融） | PARTLY | VERIFIED (full text) |
| 2026-06 / ICML 2026 | Fourier-IL | 1 cm 体素 | **baseline 平，+FF 随点数上升** | 否 | PARTLY | VERIFIED (full text) |
| 2026-09 / ECCV 2026 | Attention-DP3 | 点集不变，掩码条件化 | — | 否 | — | VERIFIED (full text) |
| — | LFPS | — | 没找到 | — | — | UNVERIFIED |

\* venue 凭记忆写的，属于 UNVERIFIED。

---

## 5. 已确立 vs 未解决

**已确立（多篇独立证据）**
1. 在 xyz-FPS 下，**点落在哪里**会显著影响成功率。证据：DP3 的 crop 消融、Ren 的类别采样、Ling 的 agent 份额、Point Cloud Matters 的 pre/post。
2. 在背景已经被去掉的条件下，PointNet 或 max-pool 类编码器对总点数不敏感。证据：PointNet 理论、Adapt3R Table 17、Fourier-IL 的 baseline。
3. 编码器归一化和容量会改变结论。证据：R3D 的 BN/LN 对比，以及点数与 ViT 大小的交互。
4. 均匀降采样对小物体和细结构不利，领域内已经普遍意识到（EquiForm、PointMapPolicy、Adapt3R App. A、REPS），**但都是作为动机或失败分析提出的，没有定量**。

**未解决**
1. **精密任务上的点数曲线**：没有任何数据。
2. **感知损失与采样损失的分解**：没有任何论文做过。
3. 平曲线到底来自"信息不需要"、"信息已经被 crop 或传感器删掉"，还是"编码器用不上"，三者没有被分开。RW P2 已经给出 Threading 上"已被删掉"的机理证据。
4. **crop 的负面效应**：crop 删掉关键几何。除 RW P2 外没有报告。
5. 类别配额或掩码 FPS 是否已经足够，层次化 LoD 还能带来多少增益：Ren et al. 是唯一的直接对照，而且不是精密任务。
6. DP3 在 MimicGen 精密任务上的"地板"有多少来自实现：Adapt3R 0.2 % vs EquiDiff 12 %，二者在 D1/D2、相机数、颜色、LayerNorm 上都不同。

---

## 6. 值得在 RW 笔记本上复现的 1–3 个结果

成本依据 `experiments/E03_train_cost/REPORT.md`：
- 100 demo、N=512 时，每个 epoch 1.13 min；
- 训练 101 epoch 时：N=128 约 1.5 h，N=512 约 1.8 h，N=2048 约 3.0 h；
- 失败的 rollout 每次约 62 s，50 次约 0.8 h；
- 每个 run 启动约 3.5 min；每个 checkpoint 1.12 GB（建议关掉 `save_all_checkpoints`）。

所有改动都通过 Hydra override 完成，**不改 Adapt3R 代码**。

### R1 · 在精密任务上做 Adapt3R 的 p 扫描并打开 hand crop（复现并检验 Table 17 和 Table 3 的"No EE crop"）
- **设计**：Threading，`algo/encoder=adapt3r`，`algo.encoder.downsample_mode=pos`（xyz-FPS，这是 p 理应最敏感的设置），做 2×2：
  - `algo.encoder.do_hand_crop ∈ {true, false}`
  - `algo.encoder.num_points ∈ {128, 1024}`

  每个 run 训练时按 batch 记录"针、环上的点数"（用 lodsampling 计数）。
- **预期（预注册）**：按 P2 的结果，crop=true 时 p 曲线平（针约为 0 点）；crop=false 时针在 32×32 网格上约有 2–4 点（按 P2 的比例推算），所以可能仍然平。**如果平，就说明分辨率瓶颈在 32×32 网格上，而不是在采样上**。这本身就是一个可以报告的、反驳 Table 17 外推的结果。
- **成本**：每个 run 约 100 demo × 50 epoch ≈ 1.0–1.5 h 训练 + 50 次 rollout ≈ 0.8 h，**4 个 run 约 8 h**，1 个 seed。
- **风险**：100 demo 下成功率可能接近 0（Adapt3R 用 1000 demo 才到 44 %）。补救是加一个离线指标：在留出的示范上按 align/insert 阶段计算动作 MSE，不需要额外的 rollout 时间。

### R2 · DP3 风格的 crop × N（同时复现 DP3 Table VII 和 iDP3 Table III 的方向，但换成精密任务）
- **设计**：Threading（或者 Square，它的 wrist 相机能看到螺母边缘），`algo/encoder=dp3`（全 128×128×2 点，xyz-FPS），做 2×2：
  - `algo.encoder.do_crop ∈ {true, false}`
  - `algo.encoder.num_points ∈ {512, 4096}`

  另外**建议**加 `algo.encoder.pointcloud_extractor_factory.use_layernorm=true`，以贴近原始 DP3，并避开 R3D 指出的归一化陷阱。
- **检验的假说**：N 的效应只在 crop=false（预算被稀释）时出现，也就是 crop × N 存在交互。这正是从 DP3 和 iDP3 推出、但没有人直接测过的东西。
- **成本**：每个 epoch 的时间**没有测过**。在 32k 点上用 dgl 做 FPS，N=4096 时可能比 512 慢数倍。建议先跑 1 个 epoch 计时（约 10 min）。粗估每个 run 2–3 h，**4 个 run 约 10 h**。
- **风险**：DP3 的地板效应（Adapt3R 报告 0.2 %）。EquiDiff 的 12 % 说明打开 LayerNorm 或改相机配置后未必是地板。同样用离线阶段 MSE 做次要指标。

### R3 · 几乎零成本的诊断：critical point 分析（检验"编码器有没有用上细结构点"）
- **做法**：拿 R1 或 R2 训练好的 checkpoint，在 `data/p2_clouds/` 的帧上前向，记录 max-pool 每个通道的 argmax 点，统计它们落在针、环（GT 标签）上的比例，并与"点数占比"对比。如果是 attention 编码器，就改看注意力权重。
- **意义**：直接区分"点在场但没被用"（编码器瓶颈，对应 PointNet 定理和 Fourier-IL）与"点不在场"（采样或感知瓶颈，对应 P1、P2、D）。这样就补上了文献里缺失的第三种分解。
- **成本**：写脚本约 1–2 h，运行几分钟，不需要额外训练。

**优先级建议**：先跑 R3 的脚本（随便拿一个已有 checkpoint 就能开发），再跑 R1（复用 P3 已经验证过的配置，风险最低），R2 留给 CHTC 或第二周。

---

## 7. 检索与阅读记录（2026-10-15）
- **读了全文（arXiv HTML/PDF）**：
  - DP3（2403.03954）、iDP3（2410.10803）
  - Adapt3R（2503.04877，含附录 Table 15/17）
  - 3D Diffuser Actor（2402.10885，含附录）
  - EquiDiff（2407.01812）、EquiBot（2407.01479）
  - PointMapPolicy（2510.20406v2）、Fourier-IL（2606.12334）
  - PointPatchRL（2410.18800）、Point Cloud Matters（2402.02500）
  - Ling et al.（2306.06799）、Ren et al.（2411.10203）、FPV-Net（2502.12320）
  - R3D（2604.15281）、EquiForm（2601.17486）、Canonical Policy（2505.18474）
  - PointFlowMatch（2409.07343，没有点数消融）
  - PointNet（1612.00593，PDF 转文本）
- **只读了摘要或项目页**：
  - PointNet++、S-NET、SampleNet、APES、REPS、CFPS；
  - Bach et al. 项目页（Fraunhofer 仓库连接被拒）；
  - FOCI Policy（2609.08743，与点采样无关，已排除）。
- **代码（只读）**：`third_party/Adapt3R/config/algo/encoder/{dp3,adapt3r,base}.yaml`、`adapt3r/algos/encoders/{dp3,point_cloud_base}.py`。确认了两点：
  - dp3 编码器默认 `use_layernorm: false`，并支持 `do_crop`、`tight_crop`、`num_points`、`downsample_mode` 等 override；
  - 被 crop 掉的点被乘以 0（落到原点），而不是被删除。
- **没找到**：LFPS；任何"精密任务 × 点数"的策略论文；任何"sensing vs sampling"分解的策略论文。
