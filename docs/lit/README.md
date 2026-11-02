# lit：核心文献精读笔记

**类型：现状（索引）**。每个分支一份深读笔记，写清每篇声称什么、实验是否支撑、局限在哪。笔记本身按写作日期保留；跨分支的综合判断在 [../idea_exploration/RELATED_WORK.md](../idea_exploration/RELATED_WORK.md)。

状态标记沿用：VERIFIED (full text) / VERIFIED (abstract) / UNVERIFIED（不可引用）。数字进入正式报告前回原始 PDF 再核一次。

| 分支 | 笔记 | 日期 | 范围 | 一句话结论（2026-10-15，带后续更正） |
|---|---|---|---|---|
| A1 | [A1_robo3r.md](A1_robo3r.md) | 2026-10-15 | Robo3R 论文、代码、Robo3R-4M 数据集 | 唯一公平基线（同数据微调的 MapAnything）显示多数增益来自数据；1.5 mm claim 只有图；下游实验样本小。我们的分层复测见 [E05](../../experiments/E05_robo3r_thin/REPORT.md) |
| A2 | [A2_geometry_depth.md](A2_geometry_depth.md) | 2026-10-15 | 更好的几何/深度能否提升操作，23 篇 | 透明/反光物体上深度恢复明显改善抓取；"深度质量→策略"的受控证据 2025 年后才出现（R3DP、StereoPolicy、CDM）；没有按细结构宽度扫描的研究 |
| B | [B_pointcloud_sampling.md](B_pointcloud_sampling.md) | 2026-10-15 | 点云表示、降采样、点预算，约 25 篇 | 没有点数消融用到精密任务；xyz-FPS 下点放在哪里影响很大（Ren 97.6 vs 61.4）；曲线平还是升取决于设置与编码器（Fourier-IL、R3D） |
| C | [C_coarse_to_fine.md](C_coarse_to_fine.md) | 2026-10-15 | 粗到细 / 3D zoom，22 篇 | zoom 只在多任务平均上消融过；3D zoom 方法都是关键帧 + 规划器，只重渲染已有点云 |
| D | [D_active_foveation_tokens.md](D_active_foveation_tokens.md) | 2026-10-15 | 2D 主动视觉、foveation、token 预算，18 篇 | 同预算比较多数只赢 uniform/剪枝基线（GridS 在 LIBERO 上已有超过 dense 的结果，见 RELATED_WORK §4）；LFA ThreadNeedle 单侧间隙 5 mm；EyeRobot 2.0 无物理移动相机，增益与分辨率混杂 |
| E | [E_vla_fine_geometry.md](E_vla_fine_geometry.md) | 2026-10-20 | VLA 精细操作的几何保真、真机精密任务、基准（独立检索的冻结摘要，本 repo 只核过两篇摘要） | VLA 几何注入多只在饱和基准上验证；接触前对齐是"看清"的主战场，接触阶段转向本体感知/力/触觉；入射平面评测协议与局部相对位姿探针可借用 |
| F | [F_flowram.md](F_flowram.md) | 2026-10-21 | FlowRAM 全文精读 | 区域中心是生成中的下一关键帧末端位置（跟夹爪，不跟工具尖端）；关键帧 + BiRRT 开环；无 mm 级容差；DRS 只在 10 任务集上消融 |
| G | [G_hidden_dynamics_wm.md](G_hidden_dynamics_wm.md) | 2026-11-02 | 世界模型能否从上下文推断隐藏动力学：Tan 等（2607.27017）、ICWM、Zeva 按五层对照 | 没有一篇在外观相同、隐藏动力学不同的设置下同时测编码、预测、控制；Tan 等显示质量几乎不进入预测（斜率比 0.05）但没测控制；ICWM 只处理视角/形态，Zeva 只被动积累；ICWM 细节来自二手摘要 |

已知需要按 RELATED_WORK 更正的地方：StereoPolicy 的 ToolHang 数字以 RELATED_WORK §3 为准（StereoPolicy-DP 94%，59% 是真机平均）。

旧的跨分支综述（第二轮）冻结在 [../idea_exploration/history/LIT_REVIEW.md](../idea_exploration/history/LIT_REVIEW.md)。

新增精读笔记：按 `<分支字母><序号>_<主题>.md` 命名，并在上表加一行。
