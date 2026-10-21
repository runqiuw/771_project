# F. FlowRAM（arXiv 2506.16201）全文精读

类型：冻结（2026-10-21 全文精读）

来源：arXiv HTML v1（https://arxiv.org/html/2506.16201，含附录 A–E）全文抽取阅读；CVPR 2025 poster 页（https://cvpr.thecvf.com/virtual/2025/poster/33579）。表格由文本抽取得到，写进报告前请对照 PDF 复核数字。下文引号内为原文短语，均标注节号/表号。

---

## 1. 发表场所

- arXiv 正文与 arXiv 摘要页**都没有**写 CVPR（摘要页无 Comments / Journal-ref 字段；正文中出现的 "CVPR" 全部是参考文献条目）。
- CVPR 2025 官网 poster 页列出该论文（Event: CVPR 2025，类型 "2025 Poster"），CVF open access 也有 `Wang_FlowRAM_Grounding_Flow_CVPR_2025_supplemental.pdf`。
- 结论：**CVPR 2025（poster）**，依据是 CVPR 官网，而非 arXiv 文本。引用时写 CVPR 2025 即可。

## 2. Dynamic Radius Schedule（DRS）：区域中心、每步计算、半径

- **中心 = 当前 flow 步的带噪动作的位置分量（即正在被生成的下一关键帧末端执行器位置）**，不是目标物体，也不是工具尖端。§3.3 Eq.(7)：$\mathcal{M}_i=\{(p_i,r_i)\}$，其中 $p_i$ 是 "the noise-perturbed position at time step i"；推理时 "gradually converges towards the ground-truth position of the end-effector"。
- 动作定义（§3.2 Eq.6）：$a_{pos}$、$a_{rot}$ 是 "position and rotation of the end effector"；关键帧是 "critical intermediate poses of the end-effector"。所以 $p_i$ 就是 $x_t$ 的 3D 位置分量（$x_t \in \mathbb{R}^9$，§3.4）。
- 每步计算：推理按 Eq.(13) 欧拉积分 $x_{t+\Delta t}=x_t+v_\theta(x_t,t,\mathcal{C})\Delta t$；每步以当前 $x_t$ 的位置为中心、$r_i$ 为半径重新采样点云再送入网络（Fig.2 说明："a dynamic radius schedule adjusts the perception radius over random discrete time steps"，训练时同样按随机时间步对应的半径采样）。论文**没有**给出逐步重采样的伪代码细节（附录 Alg.2 未体现 DRS）。
- 半径：$r_i=f(i)$ 单调递减，"$r_{min}\le r_i<r_{i-1}<\dots<r_0$"；实现为 "linear radius control strategy"，$r_i=(1-i)(r_0-r_{min})+r_{min}$（§3.3），并说可改为 "cosine annealing"。
- **$r_0$、$r_{min}$ 的具体数值全文未给出**（正文、Table B 超参表都没有）。另：公式里 $(1-i)$ 暗示 $i$ 已归一化到 [0,1]，与 "index of the discrete time steps" 的表述不一致；"$p_0$ = 真值" 与 "$r_0$ = 最大半径" 的下标方向也互相矛盾——属于原文记号瑕疵，不要据此推断细节。

## 3. 区域内如何采样、点数、外部是否丢弃

- 采样方式：论文只说与 "Farthest Point Sampling (FPS) over the global space" 不同，"Task-relevant regions are sampled with a higher resolution"（§3.3）；**区域内具体用均匀/FPS/其他未说明**。
- 点数预算：Table B "sampled semantic tokens $N_1$ 4096"、"sampled geometric tokens $N_2$ 1024"。注意 §3.3 把 $N_1$ 定义为几何点数、$N_2$ 为 RGB 特征点数，与 Table B 命名相反——无法确定几何点到底是 1024 还是 4096。
- 区域外是否丢弃：**未明确**。原文说 DRS "not only processes global information, but also preserves finer geometric details in the task-relevant region"（§3.3），且 "Task-relevant regions are sampled with a higher resolution"——更像"区域内高分辨率"而非硬裁剪；但 Eq.(7) 称之为 "region-aware masks"。全局语义另由 CLIP 多视角图像特征 $F_{rgb}$ 提供（§3.3）。Table C 注释："If DRS is not used ... the global point cloud is downsampled"。
- 几何编码器：PointMamba（[35]）；融合：Mamba（§3.3 Eq.8–9）。

## 4. 控制形式

- **关键帧 + 运动规划器（RLBench 范式），非闭环稠密动作。** §2.1："FlowRAM follows the keyframe-based manipulation paradigm"；§4.1："we employ RLBench's native BiRRT motion planner to reach the predicted keyframe pose"；真机 §4.4："BiRRT planner integrated with MoveIt! ROS package"。附录 A.2：问题简化为 "predicting the next optimal keyframe action"。
- 输出：位置 3 + 6D 旋转 + 夹爪开合（BCE），§3.2、§3.4、附录 B。

## 5. 高精度任务、容差、关键数字、消融

- 高精度任务（Table 2，来自 [24] Hiveformer 的选取）：Screw Nail、Insert onto Square Peg、Plug Charger、Setup Checkers、Insert USB、Unplug Charger、Put Umbrella in Stand（7 个，每任务 100 demos，4 相机，128×128，§4.1）。
- **全文无任何 mm/cm 级容差数字**；"high-precision" 只是任务集合的名称。
- "+12.0%"：摘要 "outperforms previous methods by 12.0% in average success rate"。来源 Table 2：FlowRAM 52.0 vs 3D Diffuser Actor 40.0 / RVT-2 39.4 / Act3D 20.2 → **相对最强基线 3DDA 的绝对 +12.0 个百分点**（3 seeds 平均）。单项：Insert USB 57.3 vs 47.7（3DDA）/21.3（RVT-2）；Insert onto Square Peg 69.3 vs 53.1（RVT-2）。
- 10 任务多任务（Table 1）：82.3 vs 3DDA 78.4 / RVT-2† 76.2。18 任务（Table D，附录）：84.9 vs RVT-2 81.4 / 3DDA 81.3。真机 UR5（Table 5）：6 任务 49/60。
- 隔离 DRS 的消融：
  - Table 3（**10 任务多任务设定，不是高精度设定**，50 步）：Mamba 下 无 DRS 无点编码器 77.4 → 无 DRS 有点编码器 79.1 → 有 DRS 无点编码器 81.5 → 全量 82.3。即 DRS 约 +3.2（有点编码器时 79.1→82.3）。
  - Table C（附录，不同推理步数）：w/o DRS 70.5/73.6/74.0/74.6/76.5 vs w/ DRS 74.2/77.8/78.6/79.3/81.1（i=2/4/8/16/32）。
  - **没有**：半径数值/调度形状（线性 vs 余弦 vs 固定半径）的消融；**没有**在 7 个高精度任务上单独消融 DRS；没有"中心放错位置"的对照。故 "+12% 来自 DRS" 未被直接证明，它混合了 CFM、Mamba、点编码器等因素。

## 6. 会跟随被夹工具尖端，还是夹爪？

- **夹爪/末端执行器。** 中心是被生成动作的位置分量，而动作被定义为 "6-DoF end-effector pose"（§3.2）。全文没有工具、工具尖端或"夹爪→工具"偏移的概念（全文检索无相关词）。
- 推论（非原文）：对针尖距夹爪 ~13 cm 的情形，区域中心落在夹爪（TCP）处；若 $r_{min}<13$ cm，后期步骤的高分辨率区域会**不包含**针尖与针尖-目标接触区。由于 $r_0$、$r_{min}$ 未公开，无法判断实际是否覆盖。另外区域中心是"下一关键帧夹爪位置"，接近目标位置仅当夹爪本身就是交互点（如 Insert USB 中 USB 很短）。

---

## 与本项目（交互点锚定：被夹工具尖端 + 目标）的区分

1. **锚点不同**：FlowRAM 的锚点 = 正在生成的末端执行器关键帧位置（动作空间里的点，§3.3 Eq.7）；本项目锚点 = 被夹工具尖端（随抓取变化的、离 TCP 有偏移的点）+ 目标点。FlowRAM 隐含假设"夹爪 ≈ 交互点"，长工具时不成立。
2. **锚点来源不同**：FlowRAM 的中心来自 flow 采样自身的迭代（自举、从噪声开始，早期步中心不可靠，靠大半径兜底）；本项目锚点由感知/几何（抓取后工具尖端估计）给出，与动作生成解耦。
3. **控制形式不同**：FlowRAM 是关键帧 + BiRRT 规划（§4.1），区域只在每次关键帧预测时用；本项目若做闭环稠密动作，锚点需在每个控制周期随工具尖端运动更新。
4. **证据缺口可作为我们的切入点**：FlowRAM 没给半径数值、没在高精度任务上消融 DRS、无 mm 级容差、无工具尖端概念——我们可以直接对比"以 TCP 为中心"vs"以工具尖端 + 目标为中心"的区域采样，这是 FlowRAM 未覆盖的对照。
5. 引用口径：可写"FlowRAM（CVPR 2025）在 flow 生成过程中以带噪末端位置为中心逐步缩小点云感知半径"；**不要**写它"关注目标物体"或"关注工具尖端"。
