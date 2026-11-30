# idea_exploration：idea 是怎么形成的

**类型：现状** · 最后更新：2026-11-02

## 当前状态

根本目标是"如何获得对精细操作更有效的信息与表示"，不绑定点云或重建。

- **已知：** 默认 DP3 / Adapt3R 管线在采样前后丢掉大部分关键几何（E02、E10）；在 Threading D1、100 条 MimicGen 示范下，点云策略的失败一半来自感知、一半来自数据（E11、E12）；MimicGen 示范不示范接触前精度，直接插入的容差约等于 3 mm 间隙（E09、E13）。
- **主推方向：** [CANDIDATES C1](CANDIDATES.md)：按任务阶段、按部件，由 VLM 或学习的注意力模型决定点预算分配，可加 2D zoom-in；对外的版本是 [2026-10 proposal slides](../presentations/2026-10_proposal/README.md)，其中的假设 H1–H3 是下一步要验证的。
- **测试环境：** 自己构造（高分辨率渲染、缩孔、脚本专家示范），不受 MimicGen 默认条件限制。

宽泛方向 G1–G6 仍保留在 [GAPS](GAPS.md)。详见 [IDEAS 开头](IDEAS.md)。

## 文件

| 文件 | 类型 | 内容 |
|---|---|---|
| [IDEAS.md](IDEAS.md) | 现状 | 目标与立场、思路演变、研究空间、已有实验能说明什么、课程与资源约束 |
| [GAPS.md](GAPS.md) | 现状 | G1–G6 候选方向、各自的前作/反证/所需资源、评估约定 |
| [CANDIDATES.md](CANDIDATES.md) | 现状 | 具体到能设计实验的候选 idea（C1 主推：按阶段、按部件的语义点云预算分配）及第一步；讨论过、暂不做的方向和理由 |
| [RELATED_WORK.md](RELATED_WORK.md) | 现状 | 相关工作地图：每篇做了什么、边界、核实程度 |
| [DECISIONS.md](DECISIONS.md) | 日志 | 决策和判断变化，只追加 |
| [reviews/](reviews/README.md) | 冻结 | 每次评审的原文、判断和处置表 |
| [history/ANALYSIS.md](history/ANALYSIS.md) | 冻结 | 2026-10-15 的最终分析报告（课程定位、路线 A/B、E0–E5 计划） |
| [history/LITERATURE.md](history/LITERATURE.md) | 冻结 | 2026-10-15 的文献检索与核实表 |
| [history/LIT_REVIEW.md](history/LIT_REVIEW.md) | 冻结 | 2026-10-15 的第二轮综述（五个分支的结论、建议复现的结果） |
| [2026-11-09_2d3d_research_idea_evolution.md](2026-11-09_2d3d_research_idea_evolution.md) | 冻结 | 写给没参与讨论的读者：idea 从"局部几何信息损失"到"维护并按需使用几何状态"的演变（11-09 初稿，11-11 更新） |

history/ 里的文件保留原文，其中仍有效的结论已并入上面的现状文档；带"没人做过"之类的判断以现状文档为准。
