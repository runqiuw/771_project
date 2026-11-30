# midterm_report：期中报告

**类型：冻结** · 2026-11-29 整理

| 文件 | 内容 |
|---|---|
| `CS771_midterm_report.pdf` | 提交版 "Task- and Stage-Aware Level of Detail for Precision Manipulation"（3 页），2026-11-29 从 Overleaf 导出。最终版的 LaTeX 源文件只在 Overleaf，不在这里 |
| `latex/` | 第一版草稿的源文件（旧标题 "Level-of-Detail Point Sampling for 3D Manipulation Policies"） |
| `teammate_rev/` | 队友修改版的源文件和 PDF（新标题，4 页，比提交版多一页） |
| `build_coarsening_fig.py` → `fig_local_coarsening.{pdf,png}` | 报告里的 E15 定性图，读取 `runs/E15_sam2act_local_coarsening/web/` 下的点云和视频 |
| `midterm_team_brief_zh.md` | 给队友的交付说明。里面按 Threading 写的三模块分工已经过时 |

## 期末报告要改的两处

- "covered less than half of the critical geometry even with 4,096 points"：E10 的数字是 Threading 0.41–0.44、Square 0.49–0.53，应写成"最多约一半"。见 [E10 REPORT](../../experiments/E10_baseline_survival/REPORT.md) 第 1 条。
- "In a separate 3D diffusion benchmark [4], quadrupling the point budget increased training-batch time by about 73%"：这是我们自己在 Adapt3R（[4]）的代码上测的（E03，N 512→2048，0.179→0.310 s/batch），不是 [4] 论文里的结果。应写成"在 [4] 的代码上实测"。见 [E03 REPORT §3.2](../../experiments/E03_train_cost/REPORT.md)。

另：报告里的 "FPS at 512 points achieved 0.08–0.14" 没有错，对应 E10 表中 "DP3 default 512" 一列（Threading，含 reach 阶段）。
