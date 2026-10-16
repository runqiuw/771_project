# 分支 C:Coarse-to-fine / "zoom into the important 3D region" 方法综述(2021 → 2026-10)

日期:2026-10-15 · 撰写:Claude Code(子代理,分支 C)· 读者:RW

**状态标记**
- **VERIFIED (full text)**:读过 arXiv HTML / ar5iv 的方法 + 实验部分(用文本抽取工具读取,表格可能被抽取工具误读;写进课程报告前请对照 PDF 复核数字)。
- **VERIFIED (abstract)**:只读了摘要页 / 项目页 / 会议页。
- **UNVERIFIED**:只在搜索摘要中出现,或没有打开原文。不要引用。

原则(RW):"有人做过" ≠ "他们解决了"。下文对每篇论文分开写 **claim / evidence / verdict / limitations**。

---

## 0. 结论先行(TL;DR)

1. **作者自己的消融说明 zoom 有用,但量级只在"18 任务平均"上测过,没有一篇在 insert peg 上单独消融 zoom。**
   - RVT-2 去掉 multi-stage:81.4 → 63.9(−17.5)。
   - VIHE 去掉 zoom-in:77 → 63(−14)。
   - Act3D 3 级 → 2 级:98.1 → 93.6(−4.5,5 个单任务)。
   - ActiveVLA 的 zoom 没有被单独隔离:"view selection + zoom" 合计 +4.2。
   - CLAP 完全没有去掉 crop 的消融。
2. **在 zoom 固定不变的前提下,insert peg 的波动远大于 zoom 本身的贡献。**
   - SAM2Act 换 encoder:28 → 97 区间内都有,具体为 SAM 28 / DINOv2 69 / SAM2 84 / SAM2 + RVT-2 上采样 91。
   - ARP → ARP+ 只是"更多层":42.7 → 97.3。
   - 没有 zoom 的 3D Diffuser Actor 也有 65.6,高于 RVT-2 的 40.0。
   - RVT-2 自身在别人的复现中只有 30.7 / 28.0。
   - 结论:**insert peg 的精度主要由 backbone / 容量 / 训练决定;zoom 是 RVT 系列的必要组件,但不是决定性因素。**
3. **本分支没有任何一篇 3D zoom 方法在连续闭环控制下运行。**
   - C2F-ARM、PerAct、Act3D、RVT、RVT-2、VIHE、SAM2Act、BridgeVLA、CLAP、ActiveVLA 全部是"预测下一个 keyframe + motion planner"(ActiveVLA 正文未提 planner,但动作定义是 keyframe)。
   - 闭环的"局部"方法(Valassakis 2021、SPHINX、ManipGen、FocusPool、AMP)都不是 3D zoom:它们靠**腕部相机 / 2D 注意力 / 新的近距测量**获得局部信息。
4. **毫米级插入仍未解决。** 具体有四个问题:
   - (a) zoom 只是从**同一个点云**重新渲染,没有新测量。RVT-2 在真机上不得不把相机挪近。
   - (b) 最后一段接触由 planner 开环执行。RVT-2 的 plug 失败中 100 % 是"插入时的小误差"。
   - (c) RLBench insert peg 的公差没有任何论文报告,25 个 episode 的方差很大。
   - (d) 没有一篇报告预测 keyframe 的毫米级位置误差。
   - Valassakis 2021 是唯一做到 0.5 mm 的,用的是**闭环腕部 RGB**,并且明确发现 **depth 在 0.5 mm 公差下成功率为 0**。
5. **可复现性**:RVT-2 有官方 checkpoint(HF `ankgoyal/rvt/rvt2/model_99.pth`,868 MB),只做评测无需训练。但 CoppeliaSim 4.1 + PyRep 只支持 Ubuntu,在 RW 的笔记本上需要 WSL2 + 无头渲染(未测)。

---

## 1. 时间线表

| 时间 | 论文 | Venue | Zoom / 局部机制 | 信息来源 | 控制方式 | 精度证据(insert peg 等) | 状态 |
|---|---|---|---|---|---|---|---|
| 2021-05 | Coarse-to-Fine Imitation Learning (Johns) | ICRA 2021 | 粗:线性移动到 bottleneck;细:回放 demo 速度 | 腕部相机 | 粗开环,细为回放(推断为开环) | 无精度指标 | VERIFIED (abstract) |
| 2021-05 | Coarse-to-Fine for Sim-to-Real (Valassakis, Di Palo, Johns) | IROS 2021 | 粗:ICP 位姿 + 规划到 bottleneck;细:**EE 周围裁剪的图像** → 速度 | **腕部 RGB(新测量)** | **细阶段闭环** | 0.5 mm square peg;RGB 1/1/1 vs depth 0.8/0.3/0(2.5/1.25/0.5 mm) | VERIFIED (full text, ar5iv) |
| 2021-06 | C2F-ARM (James et al.) | CVPR 2022 | 2 级 16³ voxel,迭代 zoom | 同一点云重新体素化 | next-best-pose + planner(RL) | 8 个 RLBench 任务,无 peg;作者说 peg-in-hole 需要更好的控制器 | VERIFIED (full text, ar5iv) |
| 2022-09 | PerAct (Shridhar et al.) | CoRL 2022 | **无 zoom**,单级 100³(约 1 cm) | 同一点云 | keyframe + planner | insert peg 多任务 0 %,单任务 16 % | VERIFIED (full text, ar5iv) |
| 2023-06 | RVT (Goyal et al.) | CoRL 2023(未在页面确认) | **无 zoom**,5 个虚拟正交视图 220 px | 从点云重新渲染 | keyframe + planner | insert peg 11.2 | VERIFIED (full text) |
| 2023-06 | Act3D (Gervet et al.) | CoRL 2023(arXiv 页未列) | 3 级 ghost point:全局 → 16 cm → 4 cm 球 | 同一组 2D 特征 / 点云 | keyframe + planner | insert peg 27(256 px)/ **47(512 px)** | VERIFIED (full text) |
| 2024-02 | 3D Diffuser Actor (Ke et al.) | CoRL 2024(未在页面确认) | **无 zoom**(放弃 Act3D 的 c2f,改为 diffusion) | 同一点云 | keyframe + planner(CALVIN 上输出轨迹) | insert peg **65.6** | VERIFIED (full text) |
| 2024-03 | VIHE (Wang et al.) | 未确认 | 3 级;后两级在预测的夹爪位姿处渲染 5 个**虚拟 in-hand 视图**,FOV 每级减半 | 从点云重新渲染 | keyframe + planner | insert peg **84**(100 demos) | VERIFIED (full text) |
| 2024-06 | RVT-2 (Goyal et al.) | RSS 2024 | 2 级,zoom ×4,在 stage-1 热图处重新渲染 | 从点云重新渲染 | keyframe + planner | 仿真 insert peg 40.0;真机高精度平均 33.3 → 53.3 % | VERIFIED (full text) |
| 2024-10 | ARP / ARP+ (Zhang et al.) | 未确认 | 沿用 RVT-2 的 zoom | 同上 | keyframe(+ 真机 primitive) | insert peg:RVT-2 复现 30.7 / ARP 42.7 / ARP+ 97.3 | VERIFIED (full text) |
| 2024-10 | ManipGen / Local Policies (Dalal et al.) | ICRA 2025(搜索结果) | 全局规划 → **局部腕部 depth 策略** | **腕部 D405(新测量)** | 局部闭环 60 Hz | FurnitureBench Insert 真机 80 % | VERIFIED (full text v1) |
| 2024-12 | SPHINX (Sundaresan et al.) | 未确认(arXiv 无 venue) | salient point → waypoint;近处切换到 dense | 点云(waypoint)+ **腕部 RGB(dense)** | waypoint 线性控制 + 闭环 dense DP | 无公差;作者承认最后对准 / 插入不精确 | VERIFIED (full text) |
| 2025-01 | SAM2Act (Fang et al.) | ICML 2025 (PMLR 267) | 沿用 RVT-2 的 c2f + SAM2 多分辨率上采样 | 同上 | keyframe + OMPL | insert peg **84.0** | VERIFIED (full text) |
| 2025-02 | HEP (Zhao, Wang et al.) | ICML 2025(仅搜索结果) | 高层 keypose → **frame transfer**(非裁剪) | 64³ voxel | 开环 + 闭环两种设置 | 无插入任务 | VERIFIED (full text) |
| 2025-06 | BridgeVLA (Li et al.) | 未确认 | 沿用 RVT-2 的 c2f(对裁剪放大后的点云做第二次前向) | 同上 | keyframe + planner | insert peg 88.0 | VERIFIED (full text, 部分) |
| 2025-09 | CLAP (Hu et al.) | ICLR 2026 | VLM(Qwen2.5-VL-3B)预测 3D keypoint → "zoom in and crop" → RVT-2 风格细阶段 | 同上;仿真 4 相机含腕部 | keyframe + planner | GemBench 62.0;无精度任务 | VERIFIED (full text) |
| 2026-01 | ActiveVLA (Liu et al.) | CVPR 2026(LITERATURE.md 已核) | VLM 热图定位 → 主动选视角(K=3) → **3D zoom-in ×4** | **同一点云**("narrowed field of view") | keyframe | insert peg **92.4**;RLBench 91.8 | VERIFIED (full text) |
| 2026-01 | PALM (Wang, Zhuang et al.) | RA-L 2026 | 粗全局 + 局部策略,"local visual focus" | 2D | 局部策略 | 只有 OOD 掉点数字 | VERIFIED (abstract) |
| 2026-03 | Cortical Policy (Zhang et al.) | 未确认 | 沿用 RVT-2 两级;加腕部锚定的动态视图 | 点云 + 腕部外参 | 未说明 | insert peg 38.7(RVT-2 复训 28.0) | VERIFIED (full text) |
| 2026-07 | Action Map Policy (Huang et al.) | arXiv | **无 zoom**;多视图像素分类,闭环 action chunk | 2 侧视 + in-hand RGB | **闭环** | MimicGen Square-D2 50 / Threading-D2 30 | VERIFIED (full text) |
| 2026-09 | FocusPool (Wang, Zhuang et al.) | arXiv | 可学习 2D cross-attention pooling,EE 状态做 query | 多视 RGB | 闭环 DP | Threading-D2 40.7 vs "RVT-2(RGB 改编)" 12.7 | VERIFIED (full text) |

---

## 2. 逐篇评审

### 2.1 Coarse-to-Fine for Sim-to-Real (Valassakis, Di Palo, Johns; IROS 2021) — VERIFIED (full text, ar5iv)

- **Claim**:粗阶段(位姿估计 + 规划)加细阶段(学习的闭环策略),在大任务空间里实现"sub-millimetre"插入。
- **Evidence**
  - 粗阶段:RGB 网络估计初始位姿,ICP 用 depth 点云精修,线性移动到物体上方几厘米的 bottleneck。
  - 细阶段:**腕部 D435 图像,在 EE 周围裁剪**,输出 EE 坐标系下的速度(vx, vy, vz, ωz),闭环运行到任务结束。
  - 三个任务:圆 peg 5 mm、螺旋插入 2.5 mm、方 peg 0.5 mm,Sawyer。
  - 传感器对比(方 peg,2.5 / 1.25 / 0.5 mm 公差):
    - RGB 1 / 1 / 1;
    - 灰度 1 / 1 / 0.55;
    - 双目 IR 1 / 1 / 0.05;
    - **depth 0.8 / 0.3 / 0**。
  - 主结果(coarse-to-fine vs 仅 ICP vs 仅端到端)只在 Fig. 4 中,抽取工具读不到数值;正文说 c2f 接近或达到 100 %。
  - 初始位姿数量在抽取文本中显示为"20"(可能是 20 个),**需对照 PDF**。
- **Verdict:PARTLY → 主体 SUPPORTED。** 0.5 mm 结果来自闭环细阶段 + RGB;传感器对比是自身设置下的直接对照。
- **Limitations**
  - 只有 3 个插入任务,3–4 DoF,单一机械臂。
  - 训练依赖仿真的特权信息(完美 depth、专家动作)。
  - 假设物体在腕部相机视野内。
  - **与 RW 最相关的发现**:作者报告真实 depth 在近距离不够精确,depth 策略在亚毫米公差下失败。这与 RW 的 D 实验(≤2 mm 在立体深度中丢失)方向一致。

### 2.2 C2F-ARM (James, Wada, Laidlow, Davison; CVPR 2022) — VERIFIED (full text, ar5iv)

- **Claim**:对体素化场景做迭代"zoom"(coarse-to-fine Q-attention),得到近乎无损的平移离散化,让离散 Q-learning 可以用于视觉操作;样本效率高。
- **Evidence**
  - 默认 2 级,每级 16³ voxel。
  - Fig. 5 对 (depth, voxel size) 做了扫描,(8, 8) 最差;作者指出加一级比放大网格更省显存。
  - 8 个 RLBench 任务,5 个 seed。C2F-ARM 用 10 个 demo,基线用 100 个。
  - 数字只在曲线图里。
  - 真机 5 个任务,每个 3 个 demo 从零训练,未给评测次数。
- **Verdict:PARTLY。** 证明了"多级 zoom 能在固定体素预算下得到更细的平移分辨率"。
  - 没有"无 c2f"的消融。
  - 没有精度任务:作者自己说 peg-in-hole 这类接触任务需要改进控制器。
- **Limitations**
  - 体素里只有原始 RGB 和点云,作者建议改为体素化特征。
  - next-best-pose + 规划器。
  - **PerAct 的对照实验给出了反例**:C2FARM-BC(32³ → 32³ @ 0.15 m³,约 0.47 cm)在 open drawer 上约 33 %(接近随机),单级 100³ 的 PerAct 超过 70 %(PerAct §4.3)。至少在 BC 设定下,"多级 zoom"不自动优于"单级高分辨率"。

### 2.3 PerAct (Shridhar, Manuelli, Fox; CoRL 2022) — VERIFIED (full text, ar5iv)

- **Claim**:Perceiver 处理体素 + 语言,做多任务 6-DoF BC,优于 2D 和 3D ConvNet 基线。
- **与本分支的关系**:**单级 100³ 体素(约 1 cm),没有 zoom**,是"不 zoom 的 3D 基线"。
- **Evidence**
  - 体素尺寸消融(open drawer):32³ 28 %、64³ 88 %、100³ 80 %。
  - **insert peg 多任务 0 %,单任务 16 %**;place cups、stack cups 多任务也是 0 %。
  - 25 个 episode,未报 seed。
- **Verdict**:对"高精度"而言 **NOT**(作者自己承认):高精度任务可能因为"差几厘米或几度"而失败。
- **Limitations**:keyframe + motion planner;1 cm 体素是硬上限。

### 2.4 RVT (Goyal et al.; 2023) — VERIFIED (full text)

- **Claim**:从点云重新渲染虚拟正交视图,再用多视 transformer,比 PerAct 更好更快。
- **Evidence**:RLBench 62.9 vs PerAct 49.4;insert peg 11.2 vs 5.6;每个模型跑 5 次 × 25 个变体。
- **与 zoom 相关的消融**
  - **分辨率 220 → 100:62.9 → 51.1(−11.8)**。
  - 单个正面视图:35.8。
  - 用真实相机代替虚拟视图:透视 10.4、正交 22.9。
  - 说明"渲染分辨率 + 视图布局"很关键。
- **Verdict:SUPPORTED**(就其 claim 而言)。
- **Limitations**
  - 作者把 marker 任务的失败归因于"稀疏、带噪的点云",并**主动提出类似 C2F-ARM 的 zoom-in 视图作为未来方向**,这正是 RVT-2 的起点。

### 2.5 Act3D (Gervet, Xian, Gkanatsios, Fragkiadaki; CoRL 2023) — VERIFIED (full text)

- **Claim**:3D 特征场 + coarse-to-fine 的 ghost-point 采样,以"连续分辨率"找下一个 keyframe 的夹爪位置。
- **Evidence**
  - 3 级:整个工作空间 → 16 cm 球 → 4 cm 球。训练 1000 个点,推理 10 000 个点。
  - 粗级 attend 32×32 token / 相机;细级 attend 128×128 中最近的 32×32。
  - RLBench 74 任务单任务 83 %,18 任务多任务 65 %。
- **与 zoom 相关的消融**
  - 只用 2 级:98.1 → 93.6(−4.5,**仅 5 个单任务**)。
  - 推理时只用 1000 个 ghost point:−4.9。
  - 不共享权重:−17.5。
  - 绝对位置编码代替相对位置编码:−42.7。
  - backbone:CLIP 65.1 / ImageNet 53.4 / 无 backbone 45.2。
  - **§7.5 高精度任务**:insert peg 29(256 px)→ **47(512 px)**;screw nail 31 → 55;sort shape 34 → 43。
- **Verdict:PARTLY。**
  - "c2f 有帮助"被支持,但幅度小(−4.5,5 个任务)。
  - **在精度任务上,输入分辨率(=真实测量密度)带来的提升(+18)大于去掉一级 c2f 的损失。**
  - 相对位置编码和 backbone 的影响远大于 c2f。
  - 未报告 seed 和 trial 数。
- **Limitations**
  - keyframe + BiRRT。
  - 作者说噪声 depth 会让真机动作预测不精确。

### 2.6 3D Diffuser Actor (Ke et al.; 2024) — VERIFIED (full text)

- **与本分支的关系**:**反例**。它继承 Act3D 的 3D token 场景编码,但**明确不再采样 3D 点 / 不做 c2f 动作图**,改为 diffusion 去噪 keypose。
- **Evidence**
  - RLBench 81.3;**insert peg 65.6 ± 4.1(Act3D 24.0)**;stack cups 47.2;place cups 24.0。
  - 消融:去掉相对注意力 71.3;2D 版本 47.0。
  - 真机 12 个任务 × 10 次:insert peg into hole 50、into torus 30。
- **Verdict**:与 zoom 相关的推论是:**没有 zoom 也能在 insert peg 上比 RVT-2(40.0)高 25 个点。** zoom 不是 insert peg 成功的必要条件。
- **Limitations**:需要标定和深度;只有准静态任务;推理较慢。

### 2.7 VIHE (Wang et al.; 2024) — VERIFIED (full text)

- **Claim**:在预测的夹爪位姿处渲染"虚拟 in-hand 视图",逐级细化,对 peg insertion 这类高精度任务尤其有效。
- **Evidence**
  - 3 级;后两级 5 个 110×110 虚拟相机,FOV 为工作空间的 1/2^i。
  - RLBench 18 任务:VIHE 77 vs RVT 60、Act3D 65。
  - **insert peg 84**(10 demos 时 24);RVT 为 12。
  - 25 个变体,未报 seed。
  - 消融(100 demos,full 77):
    - **no zoom-in 63(−14)**;
    - 推理只用 stage 0:50(−27);只用 stage 1:71;
    - 无跨级注意力 69;
    - 预测绝对位姿而不是相对细化 71;
    - in-hand 视图固定旋转 69。
- **Verdict:PARTLY → 本分支对 zoom 隔离得最好的一篇。**
  - "no zoom-in" 保留了多级和 in-hand 视图,只去掉 FOV 缩小,结果 −14 个平均点。
  - 但**没有给出 insert peg 上的消融数字**。
  - 没有多 seed,不能判断 84 的方差。
  - 真机 6 个任务 × 10 次,43/60 vs RVT 25/60,其中没有插入任务。
- **Limitations**:keyframe + planner;需要标定的 RGB-D;in-hand 视图仍然来自**同一个点云**,被遮挡或缺失的几何无法"渲染出来"。

### 2.8 RVT-2 (Goyal et al.; RSS 2024) — VERIFIED (full text)

- **Claim**:多阶段(coarse → zoom ×4 → fine)加一系列工程改进,从少量 demo 学到高精度操作。项目页称"millimeter-level precision"。
- **Evidence(仿真)**
  - RLBench 18 任务 81.4 vs RVT 62.9、Act3D 65.0、PerAct 49.4。
  - 每个任务 25 个 episode × 4 次评测。
  - insert peg 40.0、place cups 38.0、sort shape 35.0、stack cups 69.0。
- **Evidence(真机)**
  - Franka + **单个 Azure Kinect,而且被挪近了工作空间**;每任务约 10 个 demo,每任务 10 次测试。
  - 16 mm peg 50 → 60、8 mm peg 40 → 50、plug 10 → 50,**高精度平均 33.3 → 53.3 %**。
  - 失败归因:
    - plug 100 % 是"插入插座时的小误差";
    - 16 mm peg 75 % 是放置小误差;
    - 8 mm peg 40 % 小误差、40 % 没到目标、20 % 没抓住。
- **消融(Table III,只有平均值)**
  - 无 multi-stage:81.4 → 63.9(−17.5),训练时间降到 67 %。
  - 去掉参数合理化(220 → 224、patch 11 → 14):−4.2。
  - 去掉位置条件旋转:−2.5。
  - 5 个视图代替 3 个:−1.7。
- **Verdict:PARTLY。**
  - (a) multi-stage 消融同时去掉了第二次渲染和推理(更多计算、更多有效像素),**而且没有按任务报告**,所以无法知道 insert peg 上 zoom 贡献多少。
  - (b) ARP 指出 RVT-2 原始结果使用了 logical time-step 输入,去掉后复现为 77.0(insert peg 30.7)。Cortical Policy 在匹配设置下复训 RVT-2 为 77.5(insert peg 28.0)。**insert peg 40.0 ± 0.0 难以复现**。
  - (c) 真机每任务 10 次、3 个精度任务,"33.3 → 53.3"是 30 次试验的差异,统计上很弱。项目页的"毫米级精度"没有任何毫米误差测量支撑。
- **Limitations(作者自述)**
  - 插入时的小位置误差;
  - 建议加入力觉,或用反应式策略处理最后插入;
  - 只适用于训练中见过的实例;
  - 多任务训练会伤害部分任务。
  - 第二阶段从**同一个点云**重新渲染。作者提到,点云屏幕空间分辨率不高于图像分辨率时会出现噪声,而 marker 是"点很少的细结构"。

### 2.9 ARP / ARP+ (Zhang et al.; 2024) — VERIFIED (full text)

- **与本分支的关系**:沿用 RVT-2 的 zoom,改为自回归的 action chunk。
- **Evidence**
  - RLBench:ARP 81.2、**ARP+ 86.0**、RVT-2 复现(不带时间步)77.0。
  - insert peg:RVT-2 30.7 / ARP 42.7 / **ARP+ 97.3**。
  - ARP+ 与 ARP 网络定义相同,只是"更多层"(MACs 几乎相同)。
  - 3 次独立运行。
  - 真机拧螺母(约 2 mm 对准公差):8/10;±5 mm 噪声下 6/10。
- **Verdict**:与 zoom 相关的启示是,**zoom 固定时,仅改变层数就能让 insert peg 从 42.7 变到 97.3。** 这一项的方差盖过了任何 zoom 消融。没有 zoom 消融。
- **Limitations**:keyframe;ARP+ 的细节未披露。

### 2.10 SAM2Act (Fang et al.; ICML 2025) — VERIFIED (full text)

- **Claim**:SAM2 编码器 + 多分辨率上采样 + 记忆;对 insert peg 这类精度任务尤其重要。
- **Evidence**
  - RLBench 86.8 vs RVT-2 81.4。
  - **insert peg 84.0 ± 5.7 vs 40.0**;sort shape 64.0;place cups 47.0。
  - 4 次评测,25 个测试 demo。
  - 消融(**c2f 保持不变**):
    - 换回 RVT-2 原始上采样:平均 84.2,但 **insert peg 91.0(高于完整模型)**;
    - 换 encoder 后的 insert peg:SAM 28、Depth Anything V2 58、DINOv2 69。
  - 真机 10 + 10 次 / 任务,没有插入任务。
- **Verdict**:"多分辨率上采样对精度任务关键"为 **NOT / 自相矛盾**。自己的消融显示,去掉它 insert peg 反而更高。"insert peg 大幅提升"的主因是 backbone(SAM2 vs SAM 相差 56 个点)。
- **Limitations**:keyframe + OMPL;作者说尚未扩展到灵巧的连续控制。

### 2.11 BridgeVLA (Li et al.; 2025) — VERIFIED (full text, 前 100k 字符)

- **与本分支的关系**:PaliGemma VLM 预测 2D 热图;**沿用 RVT-2 的 c2f**:对"裁剪、放大后的点云"做第二次前向。
- **Evidence**
  - RLBench 88.2,**insert peg 88.0**,place cups 58.4。
  - 消融:不用热图 31.4;给 VLM 加 3D 位置输入 56.2。
  - 没有去掉 c2f 的消融。
- **Verdict**:对 zoom 而言无证据;insert peg 的提升与 VLM 预训练、热图对齐有关。
- **Limitations**:keyframe + 采样式 motion planner。

### 2.12 CLAP (Hu et al.; ICLR 2026) — VERIFIED (full text) / venue VERIFIED (mlanthology)

- **Claim**:语言对齐的 3D keypoint + 粗到细,泛化更好;GemBench 比 SOTA 高 12 %,只用 1/5 的轨迹。
- **Evidence**
  - Qwen2.5-VL-3B(LoRA)在 3 个正交视图上预测像素 keypoint,再提升到 3D;然后"zoom in and crop"。正文和附录都**没有给出裁剪大小**。
  - 细阶段:SigLIP RGB + DINOv2 depth + 3D 位置编码,接 MVT。仿真 4 相机含腕部;真机 1 个 D435i。
  - GemBench:CLAP 62.0 vs BridgeVLA 50.0、RVT2 44.0。**基线数字全部抄自 BridgeVLA 论文**。
  - 5 seed × 20 episode。
  - L1 上 CLAP(83.9)低于 3D-LOTUS(94.3)和 BridgeVLA(91.1)。
- **消融**
  - 最大的单项增益来自"上一步指令":48.3 → 60.1。
  - **完全没有去掉 coarse crop 的消融**。
  - 细阶段输入:RGB 60.9 / RGB + D 60.8 / 加 3D PE 62.0,差异在噪声范围内。
- **Verdict**:就 c2f 对精度的作用而言 **NOT**(没有测量);就泛化 claim 而言 PARTLY(基线未重跑)。
- **Limitations(作者)**:keyframe 只适合结构化任务;**没有纠错机制,一步错就失败**。没有精度任务。

### 2.13 ActiveVLA (Liu et al.; CVPR 2026) — VERIFIED (full text)

- **Claim**:把主动感知注入 VLA,即粗定位 → 主动选视角 → 3D zoom-in,在精细操作上更强。
- **Evidence**
  - 骨干来自 BridgeVLA(原文:"adopts the pre-trained VLM backbone from BridgeVLA")。
  - **zoom 是从同一个相机位姿、用更窄的 FOV 对已有点云重新渲染**,没有新测量。
  - zoom ×4。Fig. 5 只说"1 → 4 提升精度,过度 zoom 损失上下文",正文没有数字。
  - RLBench 91.8;**insert peg 92.4 ± 1.9**(BridgeVLA 88.0)。
  - **"5 trials"**,没有 seed。
  - 消融(RLBench / COLOSSEUM / GemBench):
    - fixed view 87.6 / 63.6 / 48.9;
    - 加 view selection 89.4 / 64.5 / 49.4;
    - 加 view selection + zoom 91.8 / 65.9 / 51.3。
    - **zoom 没有单独去掉 view selection 来隔离**。
    - fixed-view 基线是否保留了 BridgeVLA 的 c2f 第二次前向,正文没有说。
  - 延迟 0.26 → 0.53 s。
  - 真机 4 个任务(KINOVA + D455),没有给 trial 数;总分正文 96.3 与表格 91.8 不一致。
- **Verdict:PARTLY(偏弱)。**
  - zoom + 选视角合计 +4.2(RLBench),在 5 次试验下方差未知。
  - insert peg 相对 BridgeVLA 只多 +4.4。
  - 真机评估文档不足。
- **Limitations**:keyframe;信息仍只来自已有点云(被遮挡的部分换视角也渲染不出来,只能利用多相机融合后已有的点);GemBench L4 只有 1.2 %。

### 2.14 SPHINX (Sundaresan et al.; arXiv 2412.05426) — VERIFIED (full text)

- **Claim**:混合模式。点云上的 salient point 作为 waypoint 锚点,靠近物体后切换为 dense 高频策略。
- **Evidence**
  - FPS 降到 1024 点;salient 目标为 5 cm 半径内的软标签。
  - **dense 模式只看腕部 RGB + 本体感受,不看点云**,并且没有裁剪。
  - 4 个真机任务 + 2 个仿真任务(Robomimic Can、Square),平均 86.7 %,共 440 次真机试验。
  - 消融(Square):vanilla waypoint 13 → 加辅助 salient 65.5 → SPHINX 86.5。
- **Verdict**:对"salient 锚点 + 模式切换"为 PARTLY。**对"局部 3D 精度"没有证据**:点云只用于粗定位,精细阶段完全靠腕部 2D。
- **Limitations(作者)**
  - **dense 策略在最后对准 / 插入时不精确**;
  - 线性控制器只适合准静态任务;
  - 依赖点云质量和标定。
  - 是"闭环局部"但不是"3D zoom"。

### 2.15 ManipGen / Local Policies (Dalal et al.; ICRA 2025) — VERIFIED (full text v1)

- **与本分支的关系**:全局(VLM + Grounded SAM + Neural MP 在全局点云上规划)到局部(**腕部 D405 depth 84×84**,60 Hz 闭环,仿真 RL → DAgger 蒸馏)。
- **Evidence**
  - **locality 半径消融(仿真 pick)**:8 cm 97.4 / 16 cm 95.7 / 32 cm 89.6 / 64 cm 72.5。这是本分支里少见的"越局部越好"的定量曲线。
  - 真机 FurnitureBench Insert 80 %(Transic 45 %)。
- **Verdict**:PARTLY。locality 消融只做在 pick 上,不是插入;插入只有真机单个数字,公差未报告。
- **Limitations**:VLM 和位姿估计的级联错误;depth 对反光、透明物体失效;作者强调**近距离精确的 depth(D405)至关重要**,还需要补洞和平滑。

### 2.16 HEP (Zhao, Wang et al.; ICML 2025) — VERIFIED (full text)

- **机制**:高层在 64³ 体素上预测平移 keypose,低层等变 diffusion 在该 keypose 坐标系下生成轨迹("frame transfer",**不是裁剪**)。
- **Evidence**:闭环 10 个任务 79 % vs EquiDiff 57 %。消融 6 个任务:完整 0.94 / 去掉 FT 0.78 / 去掉等变 0.70。
- **Verdict**:frame transfer 有用(SUPPORTED);与精度插入无关,没有插入任务。
- **Limitations**:frame transfer 只覆盖平移。

### 2.17 Cortical Policy (2026-03) / BridgeVLA++ (2026-08)

- **Cortical Policy**(VERIFIED full text):沿用 RVT-2 两级,加腕部锚定的动态视图。
  - insert peg 38.7(RVT-2 复训 28.0,VIHE 84)。
  - 消融不涉及 zoom。
  - 它的价值在于提供了**又一个 RVT-2 insert peg 的独立复现(28.0)**。
- **BridgeVLA++**(VERIFIED abstract):加入时空记忆;摘要未提 zoom 或精度数字。

### 2.18 2026 年的闭环"局部"对照(非 3D zoom)

- **Action Map Policy**(2607.10706,VERIFIED full text)
  - 机制:闭环,在多视图上做像素分类,triangulate 得到位姿,12 步 chunk,**没有 zoom**。
  - MimicGen Square-D2 50 / Threading-D2 30(DiffPo 20 / 26)。
  - 文中"1 mm"只是 224 px 下的**重建误差**分析,不是策略精度。
- **FocusPool**(2609.08408,VERIFIED full text)
  - 机制:可学习的 2D 注意力池化,query 由 EE 状态调制,闭环 DP。
  - MimicGen Threading-D2 40.7 vs "RVT-2(RGB 改编)" 12.7;作者自己承认这不是同等比较。
  - 消融只用 seed 0;没有 compute-matched 对照。
- **PALM**(2601.19514,VERIFIED abstract):粗全局 + 局部策略,只报 OOD 掉点幅度。

---

## 3. 三个具体问题的回答

### (i) 精度增益中有多少归因于 zoom 本身?(按论文自己的消融)

| 论文 | 消融 | 结果 | 指标范围 | 混杂 |
|---|---|---|---|---|
| RVT-2 | 无 multi-stage | 81.4 → 63.9(−17.5) | 18 任务平均 | 同时少一次渲染 + 推理;无每任务数字 |
| VIHE | no zoom-in(保留多级 + in-hand) | 77 → 63(−14) | 18 任务平均 | 最干净;无 insert peg 数字;无 seed |
| Act3D | 3 级 → 2 级 | 98.1 → 93.6(−4.5) | 5 个单任务 | 推理点数也影响(−4.9) |
| Act3D | 输入 256 → 512 px(不是 zoom) | insert peg 29 → 47 | 单任务 | 说明**测量分辨率**本身有 +18 |
| RVT | 渲染 220 → 100 px(不是 zoom) | 62.9 → 51.1 | 平均 | 分辨率影响与 zoom 同量级 |
| ActiveVLA | 加 view selection + zoom | 87.6 → 91.8(+4.2) | 平均 | zoom 未单独隔离;5 trials |
| CLAP | — | 无 | — | 无 crop 消融 |
| C2F-ARM | depth / voxel 扫描 | 只有图 | 8 个 RL 任务 | 无"无 c2f";PerAct 的对照显示单级 100³ > C2FARM-BC |

**zoom 固定、其他因素变化时的 insert peg**(说明其他因素的方差更大):

| 来源 | 变化 | insert peg |
|---|---|---|
| RVT-2 原文 / ARP 复现 / Cortical 复训 | 训练和评测协议 | 40.0 / 30.7 / 28.0 |
| SAM2Act 换 encoder | SAM / DAv2 / DINOv2 / SAM2 | 28 / 58 / 69 / 84 |
| SAM2Act 换上采样 | 多分辨率 vs RVT-2 原版 | 84 vs **91** |
| ARP vs ARP+ | 只加层数 | 42.7 vs 97.3 |
| 3DDA(**无 zoom**) | — | 65.6 |
| BridgeVLA / ActiveVLA | VLM 骨干 / 加主动视角 | 88.0 / 92.4 |

**判断**
- 在 RVT 类架构里,zoom 对 18 任务平均值贡献约 14–18 个点(两篇),是真实效应。
- 但**没有任何论文报告 zoom 在 insert peg 这类精度任务上的单独贡献**。
- zoom 固定时,insert peg 随 backbone、层数、上采样、评测协议在 28–97 之间变动;没有 zoom 的 3DDA 也有 65.6。
- 所以"RLBench 精度任务的提升归功于 zoom"这一叙事**没有被论文自身的证据支持**。更稳妥的说法是:zoom 让 RVT 式的 2D 渲染能够达到足够的有效分辨率(这是必要条件),而之后的大部分增益来自表征和容量。

### (ii) 有没有在闭环连续控制中工作的?

- **3D zoom 系列:没有。**
  - C2F-ARM、PerAct、RVT、Act3D、3DDA(RLBench)、VIHE、RVT-2、ARP、SAM2Act、BridgeVLA、CLAP 都是 keyframe + motion planner。
  - ActiveVLA 的动作是 keyframe,正文没提 planner。
  - 闭环只发生在"每个 keyframe 重新观测一次"的频率上(RVT-2 原文就是这么描述的)。
  - SAM2Act 和 RVT-2 都明确把连续或反应式控制列为未来工作。
- **闭环的"局部"方法都不靠从已有点云中 zoom。**
  - Valassakis 2021:腕部 RGB 裁剪,闭环速度控制。
  - SPHINX:腕部 RGB dense DP。
  - ManipGen:腕部 depth,60 Hz。
  - FocusPool:2D 注意力。
  - AMP:多视像素分类,无 zoom。
  - HEP:frame transfer。
- **空白**:没有找到"闭环、连续控制下,每一步对 3D 点云做 zoom 或局部重分配,并在毫米级插入上报告结果"的工作。这与 RW 的项目(固定预算下的点分配 + 闭环 DP)正好相邻。

### (iii) 毫米级插入还有哪些没解决?

1. **信息上限:zoom 不产生新测量。**
   - RVT-2、VIHE、ActiveVLA、BridgeVLA 的 zoom 都是对**同一个融合点云**重新渲染。
   - RVT-2 在真机上把相机挪近来"保证点云质量";RVT 把 marker 失败归因于稀疏点云。
   - Act3D 的分辨率 256 → 512 让 insert peg +18。
   - Valassakis:depth 在 0.5 mm 公差下成功率为 0,RGB 为 1。
   - 这与 RW 的 P2 / D 结论(Threading 关键几何 ≈ 0 点;≤2 mm 在立体深度中丢失)一致:**瓶颈在 zoom 之前**。
2. **最后几毫米是开环执行。**
   - keyframe + planner 无法在接触中修正。
   - RVT-2 的 plug 失败全部是插入时的小误差;作者建议加反应式策略或力觉。
   - CLAP 作者承认没有纠错机制。
3. **评估无法支持"毫米级"的说法。**
   - RLBench insert peg 的几何公差没有任何一篇论文报告(我也未核实任务定义)。
   - 每任务 25 个 episode;同一模型的复现差 12 个点。
   - 真机每任务 10 次。
   - **没有一篇报告预测 keyframe 的平移误差(mm)分布。**
   - "毫米级"在 RVT-2 项目页上只是宣传语;AMP 的 1 mm 是重建误差。
4. **细结构与遮挡。** in-hand 或换视角渲染无法恢复被夹持物或手遮挡、从未被相机测到的几何。RW 的 P2 发现 Threading 腕部视角被遮挡,是同一类问题。
5. **连续控制下的预算分配**(每步点云如何分配)在本分支没有被研究过。

---

## 4. 已确立 vs 未解决

**已确立**(多篇论文、多种设置下一致)
- 在 keyframe 范式下,对 RVT 类 2D 渲染架构,多级 zoom 能显著提高 18 任务平均成功率(RVT-2 −17.5、VIHE −14 的消融)。
- 单级粗网格(PerAct 1 cm)在精度任务上接近 0(多任务 insert peg 0 %)。
- 输入或渲染分辨率直接影响精度任务(RVT −11.8;Act3D insert peg +18)。
- keyframe 方法的主要真机失败模式是最后插入时的小位置误差(RVT-2、SPHINX 的作者都这样说)。
- 闭环、近距离的局部观测(腕部相机)能做到很高精度(Valassakis 0.5 mm;ManipGen 的 locality 曲线),但都依赖**新测量**,而不是从已有点云 zoom。

**未解决 / 证据不足**
- zoom 在精度任务(insert peg)上的单独贡献:没有任何每任务的消融。
- RLBench 精度任务的提升有多少是 zoom、多少是 backbone 或容量:现有证据指向后者。
- 闭环、连续控制下的 3D zoom 或局部重分配:没有找到。
- 固定 token / 点预算下"zoom = 重新分配"与"zoom = 加预算"的区别:RVT-2 和 ActiveVLA 都是**加了一次渲染和推理**(训练时间约 1.5×,延迟 0.26 → 0.53 s),没有一篇做 compute-matched 对照。
- 毫米级精度的度量:没有任何论文报告 keyframe 的毫米误差,也没有报告任务公差。

---

## 5. 值得复现的 1–3 个结果(RW 笔记本:RTX 4060 8 GB,23 GB RAM)

### R1(首选):RVT-2 官方 checkpoint 在 insert peg 上的评测 + 推理时点云预算 / 噪声扫描(免训练)

- **可用性**(VERIFIED,README + HF 页面)
  - HF `ankgoyal/rvt` 的 `rvt2/` 下有 `model_99.pth`(868 MB)、`mvt_cfg.yaml`、`exp_cfg.yaml`(`stage_two` 开启,224 px,3 视图)。
  - README 给出了评测命令(`eval.py --model-folder runs/rvt2 --model-name model_99.pth --tasks ... --eval-episodes 25 --headless`)。
  - 98 GB 的 replay buffer 只有训练才需要。
  - 模型许可:NVIDIA Source Code License / CC-BY-NC-SA-4.0,只能非商用。
- **要做的事**
  - (a) 先复现 insert peg 的 40.0,看会不会落到 28–31。
  - (b) **推理时**对输入点云做 xyz-FPS 或随机下采样(N 扫描),或给 depth 加噪,测 insert peg 成功率和 keyframe 平移误差(mm)。这直接回答"在已有 zoom 的模型里,点云预算 / 测量质量对精度的影响"。
  - (c) 推理时把 zoom 因子从 4 改小(需要先在 RVT 代码里找到对应参数,未核实)。注意这是分布外推理,只能作为诊断。
- **可行性风险**
  - CoppeliaSim 4.1 + PyRep 只提供 Ubuntu 16.04/18.04/20.04 构建,README 提到无头服务器有问题(issue #2)。
  - RW 已有 WSL2(P3 用过),但 CoppeliaSim 的 OpenGL 在 WSL 下可能走 CPU 渲染,速度慢。
  - Python 3.8 + PyTorch 1.12 + cu113 与 RTX 4060(sm_89)的兼容性需要验证;CUDA 11.3 的 wheel 可能不支持 sm_89,可能要升到 cu117 或更高(README 说 cu117 "not heavily tested")。
  - PerAct 的预生成测试集大小未知;也可以用 RLBench 自带的生成器只生成 insert peg 的 25 个 episode。
  - 估计:72M 参数的推理在 8 GB 上没有问题;主要成本是环境搭建(估 0.5–2 天)。
  - **结论:可行但不确定**,先花半天验证 CoppeliaSim 能在 WSL2 中无头运行。

### R2:ManipGen 式的"局部半径"曲线,在 RW 自己的 MimicGen 管线里做模仿学习版本

- 原结果:仿真 pick,8 cm 97.4 → 64 cm 72.5。
- 在 RW 的 Adapt3R / DP3 管线上加一个以夹爪为中心的球形裁剪(r ∈ {4, 8, 16, 32 cm, 全局}),点预算固定,在 Square 上测试。
- Threading 的腕部视角被遮挡,依据见 RESULTS.md P2。
- 这等于把"zoom"改写为"固定预算下的空间重分配",是 RVT-2 / ActiveVLA 都没有做过的 compute-matched 对照。
- 成本参考 P3:减量设置每次扫描约 8.7 h。**可行**,但要先按 RESULTS.md 的建议关掉 `do_hand_crop`,或使用全分辨率点云。

### R3(低优先级):Valassakis 2021 的"传感模态 × 公差"表在仿真中的类比

- 原结果:depth 在 0.5 mm 下为 0、RGB 为 1。
- 用 RW 已有的 SAPIEN StereoDepthSensor(D 实验),在一个插入任务上比较理想 depth、立体 depth、腕部 RGB 输入的闭环策略。
- 工作量大(需要新任务和训练),只建议作为后续工作。它能直接把 RW 的"传感 vs 采样"假设与已发表的结论对接。

---

## 6. 来源与核实状态

| 论文 | 链接 | 读取范围 |
|---|---|---|
| Valassakis et al. 2021 | https://arxiv.org/abs/2105.11283 | VERIFIED (full text, ar5iv;Fig. 4 数值未读到) |
| Johns 2021 | https://arxiv.org/abs/2105.06411 | VERIFIED (abstract) |
| C2F-ARM | https://arxiv.org/abs/2106.12534 | VERIFIED (full text, ar5iv;数值只在图中) |
| PerAct | https://arxiv.org/abs/2209.05451 | VERIFIED (full text, ar5iv) |
| RVT | https://arxiv.org/abs/2306.14896 | VERIFIED (full text) |
| Act3D | https://arxiv.org/abs/2306.17817 | VERIFIED (full text);CoRL 2023 venue 未在页面确认 |
| 3D Diffuser Actor | https://arxiv.org/abs/2402.10885 | VERIFIED (full text);venue 未确认 |
| VIHE | https://arxiv.org/abs/2403.11461 | VERIFIED (full text);venue 未确认 |
| RVT-2 | https://arxiv.org/abs/2406.08545 · https://robotic-view-transformer-2.github.io/ | VERIFIED (full text);RSS 2024 由项目页确认 |
| ARP | https://arxiv.org/abs/2410.03132 | VERIFIED (full text) |
| ManipGen | https://arxiv.org/abs/2410.22332 | VERIFIED (full text v1);ICRA 2025 来自搜索结果(UNVERIFIED) |
| SPHINX | https://arxiv.org/abs/2412.05426 | VERIFIED (full text);venue UNVERIFIED |
| SAM2Act | https://arxiv.org/abs/2501.18564 | VERIFIED (full text);ICML 2025 由 PMLR 页确认 |
| HEP | https://arxiv.org/abs/2502.05728 | VERIFIED (full text);ICML 2025 来自搜索结果(UNVERIFIED) |
| BridgeVLA | https://arxiv.org/abs/2506.07961 | VERIFIED (full text, 前 100k 字符);venue 未确认 |
| CLAP | https://arxiv.org/abs/2509.23575 | VERIFIED (full text);ICLR 2026 由 mlanthology 确认 |
| ActiveVLA | https://arxiv.org/abs/2601.08325 | VERIFIED (full text);CVPR 2026 见 LITERATURE.md |
| PALM | https://arxiv.org/abs/2601.19514 | VERIFIED (abstract) |
| Cortical Policy | https://arxiv.org/abs/2603.21051 | VERIFIED (full text) |
| Action Map Policy | https://arxiv.org/abs/2607.10706 | VERIFIED (full text) |
| BridgeVLA++ | https://arxiv.org/abs/2608.05042 | VERIFIED (abstract) |
| FocusPool | https://arxiv.org/abs/2609.08408 | VERIFIED (full text) |
| RVT GitHub / HF checkpoint | https://github.com/NVlabs/RVT · https://huggingface.co/ankgoyal/rvt | VERIFIED (README, HF 文件列表) |

**未覆盖或未核实**
- CQN(coarse-to-fine Q-network,动作空间 c2f):arXiv ID 未找到,未读。
- ChainedDiffuser:未读。
- "Fourier Features for high-precision point-cloud IL"(2606.12334)、"Curse of Precision"(2607.23108):只在搜索结果中出现,UNVERIFIED,可能属于其他分支。
- RLBench insert peg 的几何公差:未核实。
