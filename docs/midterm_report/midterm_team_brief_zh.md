# CS771 Midterm Report 交付说明与队友协同简报

> [!IMPORTANT]
> **提交死线与个人必做动作**
> - **Canvas 截止时间**：**2026 年 11 月 13 日（周五）23:59**
> - **每人必须单独提交**：课程明确要求 *"Everyone in the team must submit the document on Canvas"*，请 **Yunhao Li、Runqiu Wang、Mingkai Wang** 三位同学各自登录 Canvas 上传同一份最终版 `CS771_midterm_report.pdf`。

---

## 1. 本地与 Overleaf 交付物清单

所有文件均位于 `D:\scripts\771 project\docs\midterm_report\`：

| 文件 / 目录 | 用途说明 |
|---|---|
| `CS771_midterm_report.pdf` | 预编译好的 CVPR 2026 camera-ready PDF（共 3 页：第 1 页全文双栏含标题与三人署名，第 2 页含 Figure 1 占约 75% 版面，第 3 页仅参考文献，可直接用于审阅或提交）。 |
| `CS771_midterm_overleaf.zip` | 一键导入 Overleaf 的源码压缩包（含未修改的官方 `cvpr.sty`、`ieeenat_fullname.bst`、`preamble.tex`、`main.tex`、`main.bib` 及高清矢量图 `fig/midterm_diagnostics.pdf`）。 |
| `latex/` | 本地未压缩的 LaTeX 源码与图表目录，后续修改或合并 Final Report 时可直接在此迭代。 |
| `midterm_team_brief_zh.md` | 本文档：汇报逻辑梳理、关键实验数据速查、至 12 月 11 日分工及群消息模板。 |

**Overleaf 在线项目地址**：https://www.overleaf.com/project/6af68fd6df1bc0adc4b3010d（点击 `Share` 邀请另外两位队友即可协同微调并直接导出最终提交版 PDF；原有 Proposal 项目 `CS771` 保持未改动）。

---

## 2. Midterm Report 核心脉络与重点数据速查

报告严格按 Canvas 四项要求组织为四个章节（正文共 1.75 页，留有充足排版余量以免 Overleaf `pdflatex` 换行溢出到第 3 页）：

### §1 Current Status & Scope Evolution（当前状态与范围演进）
- **已完成工作量**：已完成 `E02`–`E15` 共 12 组受控诊断、物理/传感器与策略实验，涵盖合成点云、MimicGen（*Threading*, *Square*）、SAPIEN 双目深度仿真与 RLBench（`SAM2Act`），并沉淀了可复用的 `lodsampling` 模块。
- **两处基于实验证据的范围演进**（核心 LoD 思想不变，但机制更严谨）：
  1. **从静态启发式加权转向「阶段与交互部件感知的预算分配」**：原 proposal 使用 $w(p)=\max\{w_{\rm ee}, w_{\rm thin}, w_{\rm task}\}$。实验表明：(a) *Threading* 对齐阶段夹爪中心距针尖和环口约 `13 cm`，$w_{\rm ee}$ 会漏掉交互端；(b) 保留物体点后，局部 PCA 细薄度 $w_{\rm thin}$ 带来 $\Delta\approx 0.000$ 增益（且在 *Square* $40\%$ 配额下下降 `-0.04`）；(c) 静态整物体配额（如 Ren et al.）仍把点浪费在非交互部位（针柄、三脚架底座）。因此新方案结合 **无掩码 `tool-tip + goal` 锚点** 与 **`SAM 2` 追踪的交互部件配额**。
  2. **从直接用 MimicGen 人类演示训练，升级为「特权脚本专家基准 + `SAM2Act` 零样本局部粗化探针」**：对 `1,000` 条 MimicGen *Threading* D1 演示的审计（`E09`）显示，人类遥操作在入口平面的中位偏差达 `12.2 mm`（仅 `3.6%` 落在 `3 mm` 孔隙内），主要靠碰环后顺应滑入而非视觉对齐。为此我们构建了特权专家（`291/300 = 97.0%` 严格穿孔成功，入口中位误差 `0.71 mm`）用于分离精度与视觉因素，同时在开源强基线 `SAM2Act`（RLBench-18）上直接验证局部几何密度对抓取/插孔的因果影响。

### §2 Response to Proposal Review Comments（对审稿意见的四点定量回应 + Table 1）
针对审稿人提出的 *"retain a large number of points and let the learned policy determine which information is relevant"*：
1. **全局保留 $8\times$ 点数仍喂不饱关键小部件（Table 1）**：无裁剪 `iDP3`（$N=4096$）在 *Threading* 上关键部件覆盖率仅 `0.41–0.44`（针尖仅 `0.5–1.0` 点、环口 `6–8` 点），在 *Square* 上为 `0.49–0.53`，且有 `13%` 点溢出工作空间；相反，定向 LoD 在 **$N=512$（少 $8\times$ 点）** 时无掩码 `tool-tip+goal` 即可达 `0.92–0.98`，掩码配额可达 `1.00`。
2. **上游裁剪与特征坍缩不可逆**：默认 `DP3/Adapt3R`（$N=1024$）把针尖降到 `0.3–0.4` 点；且在无 RGB（`xyz`-only）条件下 `Adapt3R` 的学习型 feature-FPS 注意力机制直接坍缩。
3. **计算代价随点数增长，且传感器与采样极限分离**：RTX 4060 上 $N$ 从 `512` 增至 `2048`，单 batch 训练耗时增加 $1.73\times$（`0.179 -> 0.310 s`，显存 `2.3 -> 3.1 GB`，全量实验约 `67 GPU-h`）。另一方面，SAPIEN 主动双目仿真表明 $\le 4.5\text{ px}$ 的超细杆在传感器端直接消失并被填充背景深度，而 RealSense D415 像素间距下 `12–15 px` 的任务部件仍保有 `0.82–0.92` LoD 覆盖率。
4. **强 3D 策略对局部部件分辨率具有因果依赖（`E15`）**：在 `SAM2Act` `insert_peg` 上仅将关键区域从 `2 mm` 粗化至 `20 mm`，成功率从 `92.0%`（`69/75`）单调跌至 `68.0%`（`10 mm`）和 `38.7%`（`20 mm`）；而同等体积的旁路对照区域在 `10 mm` 下仍维持 `93.3%`（`70/75`，双侧检验 $p=0.0001$）。

### §3 Completed Work, Results & Difficulties（进展、Figure 1 与踩坑排查）
- **锚点与工程基建（`E03/E07/E08/E10`）**：`tool-tip + goal` 在 *Threading* 搬运/对齐/插入阶段覆盖率分别达 `0.98 / 0.92 / 0.94`（当前夹爪球仅 `0.18–0.22`），对 `20 mm / 10°` 夹持误差鲁棒（$r=8\text{ cm}$ 时损失 $\le 0.06$）；但在 *Square* 松开螺母后覆盖率会从真值姿态的 `0.84` 跌至 `0.43`，直接证明需要释放检测触发阶段切换。此外，`12` 进程并行 HDF5 分片将 `1000` 条演示深度提取从 `18 h` 缩减至 `3.2 h`。
- **训练踩坑、数据排查与 BC 瓶颈（`E09, E11–E14`）**：最初在 `100` 条 D1 演示上训练 `DP3 / Adapt3R (xyz-only, N=1024)` 全部贴地（`0/100` strict，`87%` 抓前失败），期间定位并修复了 `Adapt3R` `evaluate.py` 未加载 EMA 权重的 bug。换用真值物体位姿后，未抓取失败降至 `16%`、strict 升至 `18/100`，但 `50%` 仍在 `11.6 mm` 中位误差处撞环（与 D1 演示 `12.2 mm` 偏移和 `8.8 mm` 离地滑移吻合）。`E13` 脚本专家揭示精确的 `3 mm` 物理悬崖（Figure 1a：`2.5 mm` 偏移仍有 `97%`，`5 mm` 跌至 `4%`；孔隙缩窄至 `1.0 / 0.5 / 0.1 mm` 时专家成功率分别为 `98% / 92% / 49%`）。在 `100` 条专家演示上训练 GT-state BC 出现严重过拟合（训练初态 `43/48 = 90%`，测试初态 `22/100`，且 `87%` 撞环无恢复动作）。
- **SAM2Act 机理归因（`E15`，Figure 1b）**：教师强制模式下动作位置仅漂移 $\le 2\text{--}4\text{ mm}$ ($p_{90}$)，真正导致失败的是第 `0` 关键帧抓取偏航角在 `10 mm` 粗化下有 `64%` 回合偏移超过 `5°`（对照仅 `0–4%`）；仅粗化圆环成功率暴跌至 `11/25 (44%)`，而仅粗化柱顶仍有 `21/25 (84%)`，锁定圆环截面朝向解析对精细点云密度的刚性需求。

### §4 Next Steps（11 月 14 日 – 12 月 11 日冲刺路线）
1. **Nov 14–20**：跨任务（*Threading*, *Square*, *Three Piece Assembly*）、多预算（$N \in \{64\text{--}1024\}$）、多相机分辨率（`128–512 px`）的阶段-部件覆盖率全量基准。
2. **Nov 21–27**：用 `SAM 2` 掩码传播 + 夹爪开合阶段切换替换仿真真值掩码，并在 SAPIEN 主动双目深度退化下评估。
3. **Nov 24–Dec 5**：向脚本专家加入带扰动逼近恢复轨迹以消除 BC 记忆化，在 `3 mm` 和 `1 mm` 孔隙下完成 $N \in \{256, 512, 1024\}$ 闭环 LoD vs. FPS 训练对比，并在 `SAM2Act` `insert_peg` 上补充固定点预算 LoD 推理对比（`3 seeds`）。
4. **Dec 6–11**：补齐端到端推理延迟/显存分析、失败阶段分布迁移及 Final Report 定稿。

---

## 3. 建议三人并行分工（互相解耦、互不阻塞）

| 负责人（建议） | 负责模块 | 具体交付目标与验证标准 | 时间窗口 |
|---|---|---|---|
| **模块 A** | Stage/Part 离线覆盖率基准（CPU） | 扩展 `src/lodsampling` 对比 FPS、`iDP3`、静态物体配额与 stage-part 配额在三任务上的覆盖曲线与清晰表格 | Nov 14–20 |
| **模块 B** | `SAM 2` 非特权接地 + 深度退化 | 在无 GT 掩码条件下接入 `SAM 2` 时序追踪与松手阶段切换，报告对 GT 掩码的 IoU 及 SAPIEN 退化后保留率 | Nov 21–27 |
| **模块 C** | 纠偏专家闭环训练 + `SAM2Act` 救援 | 生成带接触恢复的 `3 mm / 1 mm` 专家集并完成 LoD vs. FPS 多预算策略对比，补充 `SAM2Act` 定点预算 `insert_peg`（`3 seeds`） | Nov 24–Dec 5 |
| **全员合拢** | 延迟统计 + Final Report 撰写 | 统计采样/前向总延迟与 VRAM、绘制成功/失败归因图，按 CVPR 模板合成终稿 | Dec 6–11 |

---

## 4. 可直接复制发送给队友的消息模板

> 大家好，CS771 Midterm Report 的初稿和源码包已经整理好并传上 Overleaf 了：
> 1. Overleaf 项目链接：https://www.overleaf.com/project/6af68fd6df1bc0adc4b3010d （本地仓库路径：`docs/midterm_report/CS771_midterm_report.pdf`，共 3 页：正文约 1.75 页 + 第 3 页仅 References，严格符合 1–2 页要求）。
> 2. **重要提醒**：Canvas 截止时间是 **明天周五（11/13）23:59**，且课程要求 **团队三个人每人都要在 Canvas 单独提交一次最终 PDF**。
> 3. 报告重点梳理了我们在 `E02–E15` 的发现，并用 Table 1 + Figure 1（专家 `3 mm` 精度悬崖 & `SAM2Act` 局部粗化掉点归因）正面回应了 proposal 审稿人“为什么不直接保留 $N=4096$ 点让策略自己学”的质疑。
> 4. 下一步到 12/11 终稿的三条并行路线（离线多任务扫描 / `SAM 2` 非特权追踪 / 纠偏恢复演示与闭环训练）写在 `docs/midterm_report/midterm_team_brief_zh.md`，大家明早看完 PDF 没问题后我们就可以确认各自认领的模块并最终提交！
