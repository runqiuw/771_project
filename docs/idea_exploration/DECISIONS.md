# Decisions log

**类型：日志**（只追加，不改写旧行）。记录决策和会改变判断的变化：日期、变化、原因、证据链接。当前判断看 [IDEAS](IDEAS.md) / [GAPS](GAPS.md)；评审过程看 [reviews/](reviews/README.md)。实验结果另记在 [../experiments/RESULTS.md](../experiments/RESULTS.md)。

| Date | Decision | Why | Consequence |
|---|---|---|---|
| 2026-10-15 | Route A (allocating the representation budget, algorithm only) will be **simulation-only**; a real robot is needed only if we take Route B (sensor / active measurement). | RW: without a sensor component, sim results are enough for the paper. | Must pre-empt the "sim depth is perfect" critique: realistic depth simulation or noise/dropout models, more than one benchmark, claims framed as budget allocation rather than "solving real thin wires". |
| 2026-10-15 | Hybrid FPS (ICIRA 2025) treated as a weak precedent, cited only. | Full text read: hand-set curvature/density-weighted FPS mix, 9 MetaWorld tasks, sampler not ablated. | No change to the plan. |
| 2026-10-19 | 根本目标明确为"支持精细操作的有效表示"，不绑定点云或重建。 | RW 对原始 motivation 和表示选择的澄清。 | IDEAS §1。 |
| 2026-10-19 | 保留 LoD，但区分采样保留、重建改进和新增测量三种干预。 | 讨论及 E01/E02/E04/E06 的不同失效机制。 | IDEAS §2。 |
| 2026-10-19 | 暂不提前收敛研究问题；已有方法也可成为改进对象。 | RW 明确要求。 | GAPS 保留 G1–G6。 |
| 2026-10-19 | 将时间、不确定性和主动 sensing 与 WM 一并纳入探索。 | AHEAD、MWM、OmniVTA、ContactWorld 等。 | GAPS G4–G6。 |
| 2026-10-19 | 旧文献综述中"没人做过"类判断降级为检索范围内的结论。 | 新工作已覆盖动作引导采样、时空分配等部分组合。 | GAPS §2、§12。 |
| 2026-10-19 | docs 重组为 idea_exploration/、experiments/、lit/；ANALYSIS、LITERATURE、LIT_REVIEW 冻结进 history/。 | RW 要求整理文档；现状/日志/冻结三类分开维护。 | [../README.md](../README.md)。 |
| 2026-10-19 | 采纳三轮评审的共识：局部几何损失已有证据，但未证明它是失败主因，也未证明我们的分配规则优于简单方法；几何点保留率≠任务信息量（Adapt3R 图像特征通道）。 | [reviews/01–03](reviews/README.md)，代码与数字已核对。 | IDEAS 开头"当前结论"、§4；GAPS G1、§11。 |
| 2026-10-19 | 方法可以发散，但当前任务的失败环节要先用受控实验收敛。 | 评审 02 §二.3。 | GAPS §11；experiments/README 候选实验。 |
| 2026-10-19 | RELATED_WORK 更正：StereoPolicy ToolHang 为 94%（59% 是真机平均）；补入 EyeRobot 2.0、FoveaVLA、Attention-DP3、FlowRAM、Observe Then Act、InsertAnything。 | 评审 01 附录的逐篇核查。 | RELATED_WORK §3、§4、§6、§8。 |
| 2026-10-20 | 并入 2026-10-20 的独立 VLA 文献检索：冻结摘要存为 lit/E；采纳"接近 / 接触前对齐 / 接触"阶段轴，感知改进的评测终点优先放在接触前对齐；示范噪声列为策略失败的候选解释。未采纳其方法主线（VLA 内 2D token 分配），因与算力约束冲突且撞车风险高。 | 检索覆盖了本 repo 缺的 VLA 与真机精密任务文献；本 repo 只核过 MetaFine、Blind Precise Assembly 两篇摘要。 | [lit/E](../lit/E_vla_fine_geometry.md)；RELATED_WORK §9–§10；GAPS §3 阶段轴、§11 第 7 条；experiments/README 新增四个候选。 |
| 2026-10-21 | 评测终点调整：入射平面不再放在孔口外（示范在接触前不对准，Threading 偏移 p50 12.2 mm），改为 ε ≤ 0 或首次接触位置，并保留成功率与失败阶段。方法主线确认为交互点锚定；kNN 细结构项不作为独立贡献。核心开放问题改为“不用特权标签时 mask / 锚点从哪来”。 | E09（示范审计）、E10（DP3 默认 1024 覆盖 0.17–0.21，mask 感知分配 1.00，tool-tip+goal 0.92–0.98，thin 项同配额 Δ≈0）、F_flowram（区域跟随夹爪）。 | experiments/README、RESULTS；RW 计划文档需相应更新（未改）。 |
| 2026-10-21 | 在 100 条示范、约 35 k 步的预算下，DP3 与 Adapt3R-xyz 都触底（1/100、0/100），失败集中在抓取前；采样器对比推迟到能把基线训起来之后（1000 条示范或更长训练，倾向 CHTC）。 | E11。 | experiments/README、RESULTS；需 RW 决定算力来源。 |
