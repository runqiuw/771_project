# docs：文档地图与维护规则

## 目录

| 位置 | 内容 | 从哪读起 |
|---|---|---|
| [Initial_document/](Initial_document/) | 最初的材料：HANDOFF、课程 proposal、team brief、robotics-direction。**不入 git**（含第三方 PDF），只在本机 | `HANDOFF.md` |
| [idea_exploration/](idea_exploration/README.md) | idea 怎么形成的：当前思路、gap、相关工作地图、决策日志、评审、旧分析 | `README.md` → `IDEAS.md` |
| [experiments/](experiments/README.md) | 实验管理：实验索引、结果汇总、实验计划。实验代码和 REPORT 在顶层 [../experiments/](../experiments/) | `README.md` → `RESULTS.md` |
| [lit/](lit/README.md) | 需要专门精读的核心文献笔记（按分支） | `README.md` |
| [presentations/](presentations/) | 汇报用 slides 的源文件（每次汇报一个文件夹） | 各文件夹的 `README.md` |
| [midterm_report/](midterm_report/README.md) | 期中报告：提交版 PDF、LaTeX 草稿、作图脚本、给队友的交付说明、期末要改的地方 | `README.md` |
| [team_experiment_atlas/](team_experiment_atlas/bundle/EXPERIMENT_ATLAS_ZH.md) | 给队友看的 E01–E15 实验图鉴（中文汇总 + 离线网页，含图和视频）；`build_atlas_*.py` 重新生成 `bundle/` | `bundle/index.html` |

推荐阅读顺序：`idea_exploration/IDEAS.md`（开头"当前结论"）→ `GAPS.md` → `experiments/RESULTS.md` → 需要细节时再看 `RELATED_WORK.md` 和 `lit/`。

## 维护规则

1. **每个文件只属于一类，并在文件头标注：**
   - **现状**：随时覆盖，只写当前判断（IDEAS、GAPS、RELATED_WORK、各 README）；
   - **日志**：只追加不改写（`idea_exploration/DECISIONS.md`、`experiments/RESULTS.md`）；
   - **冻结**：写完不再改（`idea_exploration/reviews/`、`idea_exploration/history/`、`experiments/PRELIM_PLAN.md`、各实验 REPORT）。

   "现在怎么看"去现状文档，"为什么变了"去日志，"当时怎么想"去冻结文件。
2. **一个事实只放一个地方，其他地方放链接。** 论文数字放 `lit/` 或 RELATED_WORK 的卡片；实验数字放 REPORT / RESULTS；判断放 IDEAS / GAPS。转抄数字容易出错。
3. **现状文档开头先写 3–5 行"当前结论"，再写正文。** 单个文件超过约 300 行就拆分。
4. **一次修改走完一个闭环。** 改了判断，就在 DECISIONS 追加一行（日期、变化、原因、证据链接）。来自评审的修改，同时在那份评审的处置表里标明去向（流程见 [reviews/README](idea_exploration/reviews/README.md)）。
5. **用 git 管理历史。** 移动文件一律 `git mv`；重组和内容修改分开 commit。被取代的文档整篇移入 `history/`，文件头写明日期和"当前结论见 X"，正文不改。

语言：idea 相关文档用中文；RESULTS 和实验 REPORT 沿用英文/中文现状；课程报告需要时再整理成英文。
