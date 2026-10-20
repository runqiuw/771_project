# 本地交互式结果查看器（E01–E06）

本地站点，不发布。展示 `experiments/E01…E06` 的结果：每页上半部分是**结论图**（每张图旁有中文说明，数字与各 REPORT 一致），下半部分是**原始数据查看器**（3D 点云 / 深度对比器 / 逐图散点）。

```
viz/
  build_data.py      # 入口：csv/npz -> viz/site/data/
  build/             # e01..e06.py（各实验的转换）、common.py（json / zlib 二进制容器）、e05_cases.py（E05 案例图，用 envs/robo3r）
  site/              # 静态站点（index.html + js/ + css/），不用构建工具和框架
    data/            # 生成物（已 gitignore，约 28 MB）
```

## 重新生成数据

在项目根目录（需要 `runs/`、`data/` 里的大文件，所以必须在这个 checkout 里）：

```bash
PYTHONPATH=src envs/win-p1/venv/Scripts/python.exe viz/build_data.py            # 全部，约 6–8 分钟（E01 采样最慢，约 5 分钟）
PYTHONPATH=src envs/win-p1/venv/Scripts/python.exe viz/build_data.py --only e04,e06
PYTHONPATH=src envs/win-p1/venv/Scripts/python.exe viz/build_data.py --charts-only   # 只出图表 JSON，几秒
```

- `PYTHONPATH=src` 只有 E01 需要（`lodsampling.sample` 预先算好每个场景 × 采样器 × N 的采样索引，网页里不重写采样器）。
- E05 的案例图（RGB / GT / 预测 / 细像素）由子进程 `envs/robo3r/Scripts/python.exe viz/build/e05_cases.py` 导出，用 Robo3R 自己的数据集类在 CPU 上读 GT（不跑 GPU 推理）。该环境不存在时会跳过案例导出。
- 不会改 `experiments/`、`src/`、`runs/`、`data/` 下的任何文件，也不跑任何推理或训练。

数据格式：图表是 JSON；点云 / 深度图是 zlib 压缩的二进制 “pack”（头部 JSON + 类型数组，见 `build/common.py`），网页用 `DecompressionStream` 解压并按需懒加载。点云坐标量化为 uint16（每个云自己的包围盒，误差 < 0.05 mm 量级），part 为 uint8，深度为 uint16 mm（0 = 无效）。

## 起服务

`.claude/launch.json` 里已有一个名为 `viz` 的配置（端口 8771）。手动起：

```bash
envs/win-p1/venv/Scripts/python.exe -m http.server 8771 --bind 127.0.0.1 --directory viz/site
```

然后打开 <http://localhost:8771/>。页签用 URL hash 切换（`#e01` … `#e06`）。前端库只用 CDN（jsDelivr，写死版本：plotly.js-dist-min 2.35.2、three 0.160.0），所以需要联网；没有联网时图表和 3D 都不会显示。

## 各页内容

| 页 | 结论图 | 原始数据查看器 |
|---|---|---|
| 总览 | E04 双目 × E05 Robo3R × E06 各方法的“正确率 vs 像素宽度”同一张图；损失漏斗（传感 E04 → 管线裁剪 E02 → 采样 E01） | – |
| E01 | on_target_count / cov_vis / cov_gt（带传感上限色带）vs N，可切直径；ε 扫描的预算堆叠条形图 + w² 预测；w²/w 拟合指数散点（参考线 2、1）；原始关键点数 vs 分辨率 | 3D 点云：直径 × seed + 采样器 + N，灰色全部点，被采到的点放大着色，关键点高亮 |
| E02 | 各阶段关键部件点数漏斗（可切任务 / 阶段 / 相机 / 分辨率）；分辨率 × 部件热力图 | 3D 点云：任务 × 示范 × 阶段，r84 / r128 / r256 / Adapt3R 输入四视角联动，part_id 着色，ee_pos 白球 |
| E03 | loss、逐 batch 吞吐、GPU 利用率 / 显存时间序列、N 对 s/batch 柱状图 | 成本计算器（demo、epoch、N、rollout 次数 → GPU 小时，24 h 门槛线） |
| E04 | 保留率、掩码正确率 vs 像素宽度（悬停看距离和直径） | 深度对比器：红外 / 理想 / 双目 / 误差，同步缩放平移，悬停读 mm，理想 ⇄ 双目滑块 |
| E05 | 测试集统计；分层指标（模型 × 指标 × 全部/free × 桌上/桌外）；连续曲线；bg_t 直方图 | 逐图散点（点击红 / 蓝菱形）+ RGB / GT / 预测 / 误差图 + 细像素轮廓（40 张） |
| E06 | S 曲线浏览器（多选方法、指标、logistic 拟合叠加）；方法 ×（距离, 直径）热力图（correct / bg-filled） | 深度对比器（理想 / 背景 / SGM 7×7 / 5×5 / 3×3 / 误差 / 混合，与 E04 同一组件 `js/depthcmp.js`）；学习模型只有静态 crop 图 |

## 已知问题 / 没做成的地方

- **E06 学习模型（FoundationStereo / CDM / SwinDRNet）不能交互**：逐帧输出 `preds/` 已被删除，这次没有重跑推理，页面上用 `experiments/E06_depth_restore/figs/crop_*.png`（转成 JPEG）代替，并标注了“preds 已删除，需要重跑推理才能交互”。深度对比器里只有理想 / 背景 / 各 SGM 窗口。
- **E05 的案例只有 40 张**（20 张“最差”+ 20 张随机），其余散点灰色不可点。“最差”的排序照 `viz_cases.py --mode worst --on_table`（on-table free 细像素的 NN@5 mm 漏检率，再按 e3 中位数），但这里只在“有预测深度文件且 on-table free 细像素 ≥ 40”的 705 张里选；预测深度只存了有细像素的图。导出的 RGB 本身很多接近过曝的白色（原始数据如此，`figs/random_thin_*.png` 里也一样）。案例里的“细像素”是 GT 局部宽度 ≤ 4 px 的物体像素，没有区分遮挡碎边（free/occl 标记在逐像素记录里，没带进案例图）。
- **E05 分层指标的“桌上/桌外”和“全部场景”来自两套表，可选指标不同**（`table_offtable_split*.csv` 只有 e3 中位数、|dz|<5 mm、|dz|/z<1%、rec@5/10、扣偏移后两项；`table_*_px*.csv` 才有 L1、Chamfer、objmask%、bgfill% 等），所以切换范围时指标下拉会变。另外 offtable 表里 `>16` 是每张图抽 3000 像素的样本（REPORT §5.3 脚注）。
- **总览的“损失漏斗”是示意**：三个阶段来自不同实验的不同场景（SAPIEN 圆柱 / MimicGen 针和环 / 合成圆柱），保留率相乘不是同一条管线的实测。管线裁剪阶段 = E02 的 `adapt3r_grid32` 的 `n_crop` / 128×128 原始点数（agentview），这个比值同时包含了“降到 32×32 网格”和“手坐标系裁剪”两步；传感阶段 retention > 1（被动配置加粗）时被截到 1。
- **总览图 ① 的 y 轴口径不完全一致**：E04/E06 = 圆柱掩码内 |err| < 5 mm 的像素比例；E05 = 物体像素 |dz| < 5 mm 的比例（`raw/*_thinpix.npz` 按整数宽度重算，与 REPORT §5.4 左图同口径，1 px 13%、>16 px 28%）。E05 相机距离 1.1 m，E04/E06 为 0.3–0.6 m，只能比形状。
- **E03 的 loss 只有每个 epoch 一个点**（日志里本来就只有 2 个 epoch，没有逐步 loss）。成本计算器的 s/batch 只用 REPORT §3.2 的三个实测点（N=128/512/2048），中间的 N 线性插值，是未实测的外推；每次 rollout 取 50 s（失败的实测 62 s），1000 demo = 223,115 样本、100 demo 实际是 22,046 样本（0.1% 以内的差别，按 223.115 样本/demo 统一），所以预设“缩减 A”算出来是约 2.3 h（REPORT 1.5 + 0.8 h），“完整”约 67.7 h（REPORT 约 67 h）。
- E02 点云的非关键点被随机降采样到 ≤ 24000（关键点全部保留），r256 因此不是完整点云；表格和漏斗用的是 csv 里的完整计数，不受影响。
- 页面本身没有发现与 REPORT 对不上的数字；已核对 E01 §2.2/2.3 表、E02 §3.2、E04 §4.1、E05 §3 的普查占比和 bg_t 占比（6.2% / 9.2% / 61% / π3 31%）、E06 的 scurve_fit。
- **E02 标注问题（已修正）**：细部件轮廓上少量像素（推测原因：深度图有 MSAA、分割图没有）标签是物体、深度却是后面的桌面，反投影后成了落在桌面上的“针”点。`experiments/E02_mimicgen_audit/audit.py` 的 `clean_edge_labels` 现在把这些像素改标为背景，`data/p2_clouds/` 和 counts csv 都已重跑；核查过程见 `tmp/e02_label_check/REPORT.md`（本地，未纳入 git）。
