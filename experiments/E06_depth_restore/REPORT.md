# R4：深度修复 / learned stereo 能否救回主动双目丢掉的细结构

2026-10-15 · 执行会话 r4 · 依据：[LIT_REVIEW.md](../../docs/idea_exploration/history/LIT_REVIEW.md) §3 #4，[lit/A2_geometry_depth.md](../../docs/lit/A2_geometry_depth.md)，探针 [experiments/E04_stereo_depth_probe/REPORT.md](../E04_stereo_depth_probe/REPORT.md)

## 0. 结论（≤5 行）

1. **没有任何模型稳定地救回 < 6 px 的细结构。** 在有源（D415 散斑）配置下，< 6 px 圆柱的正确率（|err| < 5 mm）：原始 SGM 0.05，FoundationStereo 0.02，CDM 0.06，SwinDRNet 0.02–0.04，hole filling 0.05。所有方法的 S 曲线中点 w50 都 ≥ 原始 SGM 的 5.9 px，没有一个向左移。唯一的局部例外是 D405 + 散斑配置下的 FS ViT-L 1/2（个别 2–4.5 px 的格子达到 0.2–0.5，见 §3.1）。
2. **背景填平没有被修好，反而更彻底了。** 原始 SGM 在 < 6 px 处的 bg-filled 是 0.88，其余有一部分是空洞；FoundationStereo、SwinDRNet 和 hole filling 把这些空洞也填成了背景（0.94–1.00）。FS ViT-L 全分辨率甚至把 5 mm 圆柱整根抹平（0.3/0.45/0.6 m 的 bg-filled 都是 1.00）。
3. **CDM 是个例外：它不把细物体填成背景，但给出的深度有 20–45 mm 偏差**（偏向相机，≥ 8 px 时 ±5 mm 正确率只有 0.14–0.28）。把**理想深度**当 prompt 喂给 CDM 时，≥ 8 px 的正确率也只有 0.21，说明偏差是模型在我们的渲染图上自己产生的。
4. **关掉投射器（被动）是个强对照：** 同样的 D415 几何下，原始 SGM 在 0.3 m 就能保住 1 mm（3 px，正确率 0.99），但物体会加粗约 2 倍。FoundationStereo 在被动图上去掉了加粗（retention ≈ 1.0，near ≈ 0）。2 mm 以上的圆柱都保住了；1 mm 在 0.3 m 保住，在 0.45–0.6 m 只保住约一半（正确率 0.49–0.51）。所以在这个模拟器里，**丢失主要来自散斑图案和匹配窗口，而不是缺少学习先验**。这一点依赖我们的高对比度纹理和光照（见 §6）。

## 1. 做了什么

1. **重新生成 S3 的细圆柱场景**（[gen_scenes.py](../E06_depth_restore/gen_scenes.py)，从 `experiments/E04_stereo_depth_probe/probe.py` 复制并扩展，原目录没有改动）：
   - 场景、相机、SGM 参数与探针完全相同（纹理桌面、俯视 30°、census/block 7×7、max_disp 256、关闭 depth dilation）。
   - 每个距离拍两组圆柱：A 组 1/2/5 mm（和探针相同），B 组 0.5/3/8 mm。6 种直径覆盖 0.8–40 px。
   - 配置：
     - D415 式（有源，0.3/0.45/0.6 m）；
     - D405 几何 + D415 散斑（有源，0.1/0.2/0.3/0.6 m）；
     - D405 被动（同样四个距离）；
     - **新增对照：D415 几何、关闭投射器（被动）**，用来区分"模型不行"和"散斑把细物体淹没了"。
   - 每帧保存：左/右红外图（uint8）、RGB 图（传感器的 RGB 相机，位姿就是左红外相机，`trans_pose_l = 0`）、原始 SGM 深度、理想深度、分割、内参/基线，以及**背景深度**（把圆柱从场景中移除后重新渲染的理想深度）。同一对红外图上还跑了 SAPIEN SGM 的 5×5、3×3 窗口版本作参照。
   - 共 4 组配置 × 3–4 个距离 × 2 组圆柱 × 3 帧 = **84 帧**（`data/`，333 MB）。
   - **复现检查：** D415 0.3 m 的原始 SGM 和探针一致（1 mm 0.02 vs 0.02，2 mm 0.51 vs 0.50，5 mm 0.94 vs 0.94）。
2. **模型**：只做推理，权重都在 `third_party/` 里。逐项见 §2。
3. **指标**（[metrics.py](../E06_depth_restore/metrics.py)，定义与探针一致，并增加了几项）：每根圆柱、每帧计算，3 帧取平均。
   - `correct`：分割掩码内 |深度 − 理想| < 5 mm 的像素比例（即探针的 mask-correct）；
   - `±20mm`：|误差| < 20 mm 的比例（宽松版，用来区分"有偏差但还在"和"不在了"）；
   - `bg-filled`：掩码内深度更接近背景、而不是更接近圆柱的像素比例，即 D > (理想 + 背景)/2；
   - `present`：有效且没被背景填平的像素比例；
   - 中位误差；retention；near（离轴 r+1 到 r+5 mm 的加粗点）；halo（r+5 到 r+20 mm 的飞点）。near 和 halo 都除以理想深度落在圆柱上的点数。
   - S 曲线用 logistic 拟合 `correct` 对像素宽度，报告 w50（正确率达到平台值一半时的宽度）。
   - 注意：任何方法在 1 px 时都还有约 0.02 的"正确率"。这是圆柱底部贴着桌面的那几毫米，背景深度和理想深度本来就几乎相同。
   - 3D 统计只在圆柱周围的图像窗口里做（离轴 2 cm 以内的点在图像上最多偏 135 px，窗口留了 200 px 余量）。与全图计算的结果逐位一致，但快约 10 倍。

## 2. 各模型的设置、版本和运行情况

环境：Windows 原生 venv `envs/r4_torch`。Python 3.13.14，torch 2.7.1+cu126，timm 1.0.30，opencv 5.0，numpy 2.5.2，yacs。所有模型共用这一个环境，没有用 WSL。

| 模型 | 代码版本 | 权重 | 输入 | 运行方式 | 状态 |
|---|---|---|---|---|---|
| FoundationStereo | NVlabs/FoundationStereo @6e88068（2025-12-18） | `11-33-40`（ViT-S，788 MB）、`23-51-11`（ViT-L，3.3 GB），Google Drive，gdown | 左右红外图（灰度复制成 3 通道） | ViT-S：全分辨率和 1/2；ViT-L：1/2 和全分辨率（只跑了 D415 有源和 D405 0.1/0.2 m）；valid_iters 32，fp16 autocast | ✅ |
| SwinDRNet（DREDS） | PKU-EPIC/DREDS @1b0ac30 | `models/model.pth`（1.9 GB，PKU 镜像） | RGB + 原始深度（米） | ① 官方协议：整帧最近邻缩放到 224×224；② 补充：224×224 原分辨率切块（6×4 块，重叠处取平均） | ✅ |
| CDM | ByteDance-Seed/manip-as-in-sim-suite @757b2ea | HF `depth-anything/camera-depth-model-d435` 和 `-d405`（各 5.5 GB，Lightning 训练状态） | RGB + 原始深度的倒数 | D415 场景用 D435 版（没有发布 D415 版；两者都是带投射器的 RealSense，基线 50 vs 55 mm），D405 场景用 D405 版；input_size 518（默认）和 728 | ✅ |
| 非学习参照 | 自己写的（[baselines.py](../E06_depth_restore/baselines.py)） | — | 原始深度（+ RGB） | hole filling（librealsense "farthest from around" 思路，迭代 4 邻域）；hole filling 后接 guided filter（r 4，eps 1e-4，灰度 RGB 作引导）；SGM 5×5 和 3×3 | ✅ |

**三个模型都跑通了，没有需要放弃的。** 搭环境和下载合计约 25 分钟。

### 2.1 读代码确认的行为（R9）

- **FoundationStereo**（路径相对于 `third_party/FoundationStereo/`）
  - 代价体在 1/4 分辨率上建（`core/foundation_stereo.py:209-226`，`build_gwc_volume(..., max_disp//4)`）。
  - GRU 迭代也在 1/4 分辨率上做（`:238-242`）。
  - 最后由 `upsample_disp` 用 context 加权上采样回原尺寸（`:189-195`，`context_upsample(disp*4., spx_pred)`）。
  - 所以一个 3 px 宽的圆柱在代价体里还不到 1 个格子，这是结构上的限制。
  - `cfg.yaml` 中 max_disp 是 416，覆盖我们最大约 169 px 的视差。
  - 预处理和后处理照搬 `scripts/run_demo.py`（cv2.resize 按 scale 缩放，InputPadder divis_by=32，remove_invisible）。
  - 低分辨率输出用最近邻放大回 1280×720 再评估。
  - `Utils.py` 依赖 open3d/pandas/trimesh，我没有安装这些库，而是在 [run_fs.py](../E06_depth_restore/run_fs.py) 里注入一个只含两个函数原样拷贝的 stub 模块，第三方代码没有改。
- **SwinDRNet**（路径相对于 `third_party/DREDS/SwinDRNet/`）
  - 测试时 RGB 和深度都用最近邻缩放到 224×224（`datasets/datasets.py:129-134`）。
  - 深度单位是米，≤ 0 的值置 0（`:309`）。
  - **输出是"原始深度"和"网络预测"按置信度加权的混合**（`networks/SwinDRNet.py:100,121`：`pred = conf_depth * shortcut + conf_initial * pred_initial`，其中 shortcut 就是输入深度）。所以只要原始深度看起来平滑合理，网络就倾向于保留它，被背景填平的像素正好属于这种情况。
  - 作者自己在 STD 真实数据上就是用 1280×720、fx 918 的 D415 帧缩放到 224 来跑的（`trainer.py:79-85, 832`），和我们的 D415 内参（fx 920）几乎一样。
  - 权重严格加载："All keys matched"。
- **CDM**（路径相对于 `third_party/manip-as-in-sim-suite/cdm/`）
  - 输入是"RGB + 原始深度的倒数"（`infer.py:281-282`），输出也是倒数深度，需要取 1/x（`infer.py:393`）。
  - 缩放规则：短边对齐 input_size、尺寸取 14 的倍数（`rgbddepth/dpt.py:290-298`）。DINOv2 的 patch 是 14 px（`:249`），所以 518 设置下一个 token 对应原图约 19 px。
  - **官方 `infer.py` 的颜色通道交换了两次：** `infer.py:266` 先把 BGR 转成 RGB，`dpt.py:306` 又做了一次 `COLOR_BGR2RGB`，所以网络实际收到的是 BGR。我们按官方行为复现，同时另跑了一个"颜色顺序修正"的版本。结果差别很小（≥ 8 px 正确率 0.24 → 0.29）。
  - 我们照搬了 `infer.py:226-243` 的加载方式：去掉 `pipeline.` 前缀（k[9:]），strict=False。检查结果：missing 0 个，unexpected 只有 `_mean`/`_std` 两个（就是 ImageNet 的均值和方差，`NormalizeImage` 里已经用了）。

## 3. 结果

完整数字：[summary_table.md](summary_table.md)（每种配置 × 每项指标一张表）、[summary.csv](summary.csv)、[per_frame.csv](per_frame.csv)、[scurve_fit.csv](scurve_fit.csv)。

### 3.1 S 曲线摘要（< 6 px 为所有 < 6 px 圆柱的平均）

**D415 式有源（主结果）：**

| 方法 | w50 (px) | 正确 <6px | ±20mm <6px | bg-filled <6px | 正确 ≥8px | ±20mm ≥8px |
|---|---|---|---|---|---|---|
| 原始 SGM 7×7 | 5.9 | 0.05 | 0.10 | 0.88 | 0.91 | 0.92 |
| SGM 5×5 | 6.8 | 0.05 | 0.09 | 0.78 | 0.83 | 0.84 |
| SGM 3×3 | 11.1 | 0.03 | 0.07 | 0.68 | 0.28 | 0.29 |
| hole filling | 5.6 | 0.05 | 0.10 | 0.97 | 0.94 | 0.95 |
| filling + guided filter | 7.9 | 0.03 | 0.09 | 0.97 | 0.72 | 0.87 |
| FoundationStereo ViT-S，全分辨率 | 6.4 | 0.02 | 0.08 | 0.99 | 0.87 | 0.90 |
| FoundationStereo ViT-S，1/2 | 7.8 | 0.02 | 0.08 | 1.00 | 0.85 | 0.91 |
| FoundationStereo ViT-L，1/2 | 8.0 | 0.03 | 0.09 | 0.98 | 0.61 | 0.68 |
| FoundationStereo ViT-L，全分辨率 | 10.5 | 0.02 | 0.08 | 1.00 | 0.23 | 0.28 |
| CDM（518） | — * | 0.06 | 0.23 | 0.77 | 0.24 | 0.60 |
| CDM（728） | — * | 0.04 | 0.14 | 0.84 | 0.14 | 0.50 |
| CDM 518，颜色顺序修正（诊断） | — * | 0.09 | 0.18 | 0.77 | 0.29 | 0.68 |
| CDM 518，**理想深度作 prompt**（诊断） | — * | 0.03 | 0.16 | 0.76 | 0.21 | 0.60 |
| SwinDRNet，整帧 → 224（官方） | — * | 0.02 | 0.07 | 0.99 | 0.11 | 0.22 |
| SwinDRNet，224 切块 1:1 | 7.0 | 0.04 | 0.10 | 0.94 | 0.81 | 0.85 |

\* 正确率始终达不到平台值的一半，或平台值 < 0.4，logistic 拟合没有意义。

**被动对照（D415 几何、关投射器）与 D405 被动：**

| 方法 | D415 被动：正确 <6px | bg <6px | 正确 ≥8px | D405 被动：正确 <6px | bg <6px | 正确 ≥8px |
|---|---|---|---|---|---|---|
| 原始 SGM | 0.64 | 0.13 | 0.87 | 0.62 | 0.12 | 0.73 |
| hole filling | 0.70 | 0.29 | 0.97 | 0.64 | 0.21 | 0.90 |
| FoundationStereo ViT-S，全分辨率 | 0.69 | 0.24 | 0.99 | 0.61 | 0.23 | 0.98 |
| FoundationStereo ViT-L，1/2 | 0.56 | 0.32 | 0.92 | 0.42 | 0.36 | 0.94 |
| CDM（518） | 0.03 | 0.66 | 0.06 | 0.06 | 0.54 | 0.04 |
| SwinDRNet 切块 | 0.45 | 0.44 | 0.85 | 0.40 | 0.42 | 0.39 |

D405 几何 + 散斑（有源）的规律和 D415 有源基本一样：< 6 px 的平均正确率都 ≤ 0.12。**唯一部分有用的是 FS ViT-L 1/2**，在个别格子上明显高于原始 SGM：
- 0.3 m 的 2 mm（4.5 px）：0.50，原始 SGM 0.10；
- 0.2 m 的 1 mm（3.3 px）：0.31，原始 SGM 约 0；
- 0.3 m 的 1 mm（2.2 px）：0.22。

但 FS ViT-L 1/2 在宽圆柱上更差（≥ 8 px 正确率 0.50，原始 SGM 0.84），而且同一模型在 D415 有源上没有这种效果。所以这只能算"在近距离、小基线时偶尔能救回一部分"，不是稳定的右移。数字见 [scurve_fit.csv](scurve_fit.csv) 和 [summary.csv](summary.csv)。

### 3.2 D415 有源逐格（正确率 / bg-filled）

| 距离 | 直径 | 宽度 px | 原始 | hole fill | FS-S 全 | FS-L 1/2 | FS-L 全 | CDM 518 | SwinDR 整帧 | SwinDR 切块 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 1 | 3.0 | 0.02 / 0.95 | 0.02 / 1.00 | 0.02 / 1.00 | 0.02 / 1.00 | 0.02 / 1.00 | 0.02 / 1.00 | 0.02 / 1.00 | 0.02 / 1.00 |
| 0.3 | 2 | 6.1 | 0.51 / 0.14 | 0.62 / 0.39 | 0.38 / 0.60 | 0.02 / 1.00 | 0.02 / 1.00 | 0.04 / 0.26 | 0.03 / 0.99 | 0.21 / 0.68 |
| 0.3 | 3 | 9.2 | 0.87 / 0.06 | 0.90 / 0.10 | 0.76 / 0.24 | 0.02 / 0.99 | 0.02 / 1.00 | 0.05 / 0.15 | 0.02 / 0.96 | 0.61 / 0.18 |
| 0.3 | 5 | 15.0 | 0.94 / 0.02 | 0.97 / 0.03 | 0.82 / 0.18 | 0.18 / 0.83 | 0.02 / 1.00 | 0.08 / 0.06 | 0.07 / 0.81 | 0.84 / 0.06 |
| 0.45 | 2 | 4.1 | 0.07 / 0.54 | 0.08 / 0.92 | 0.02 / 1.00 | 0.02 / 1.00 | 0.02 / 1.00 | 0.28 / 0.27 | 0.03 / 0.98 | 0.06 / 0.90 |
| 0.45 | 3 | 6.1 | 0.57 / 0.11 | 0.69 / 0.29 | 0.39 / 0.56 | 0.37 / 0.45 | 0.02 / 1.00 | 0.24 / 0.29 | 0.04 / 0.97 | 0.28 / 0.26 |
| 0.45 | 5 | 10.1 | 0.86 / 0.06 | 0.90 / 0.10 | 0.90 / 0.10 | 0.84 / 0.13 | 0.02 / 1.00 | 0.34 / 0.14 | 0.11 / 0.67 | 0.74 / 0.07 |
| 0.6 | 3 | 4.6 | 0.19 / 0.53 | 0.21 / 0.77 | 0.04 / 0.93 | 0.09 / 0.85 | 0.02 / 1.00 | 0.17 / 0.26 | 0.04 / 0.97 | 0.08 / 0.64 |
| 0.6 | 5 | 7.6 | 0.77 / 0.12 | 0.80 / 0.18 | 0.74 / 0.20 | 0.46 / 0.30 | 0.02 / 1.00 | 0.07 / 0.25 | 0.07 / 0.65 | 0.70 / 0.04 |
| 0.6 | 8 | 12.2 | 0.91 / 0.03 | 0.92 / 0.04 | 0.95 / 0.06 | 0.93 / 0.06 | 0.91 / 0.08 | 0.09 / 0.12 | 0.11 / 0.42 | 0.87 / 0.03 |

0.5 mm 和 1 mm（0.8–3 px）在所有方法、所有距离下的正确率都是 0.01–0.03，bg-filled 0.95–1.00，表里省略。完整的表见 [summary_table.md](summary_table.md)。

**加粗和飞点**（摘自 summary.csv）：
- 有源下原始 SGM 几乎不加粗（near ≤ 0.07）。FS 一样干净（near ≤ 0.14）。
- CDM 在保留下来的圆柱周围产生大量飞点：halo 0.14–0.65；被动场景里高达 1–5.6，即飞点数比真实圆柱点数还多。
- 被动原始 SGM 加粗明显（retention 1.5–2.6，near 0.5–2.1），和探针看到的"约 2 倍"一致。FS 在被动图上把它压回 retention ≈ 1.0、near ≈ 0（0.6 m 的 2 mm 圆柱除外，near 0.52）。代价是 0.45–0.6 m 处的 1 mm 只剩 retention 0.4（原始 SGM 是 1.5 和 0.47）。SwinDRNet 切块的加粗反而更严重（halo 0.6–3.9）。

### 3.3 图

- S 曲线（左：双目匹配类；右：深度修复类；灰色区域为 < 6 px）：
  - [figs/scurve_D415.png](figs/scurve_D415.png)（主图）、[scurve_D415_passive.png](figs/scurve_D415_passive.png)、[scurve_D405_active.png](figs/scurve_D405_active.png)、[scurve_D405_passive.png](figs/scurve_D405_passive.png)
  - 同样版式的"present"曲线和 bg-filled 曲线：`figs/present_*.png`、`figs/bgfill_*.png`
- 示例 crop（每行一种方法；左列深度，黑色表示无效；右列误差，蓝 −50 到红 +50 mm，黑线是圆柱轮廓）：
  - [crop_D415_0.3_A_f0.png](figs/crop_D415_0.3_A_f0.png)：1 mm 圆柱在左红外图里几乎没落到散斑点，所有方法都把它填成桌面；
  - [crop_D415_0.6_A_f0.png](figs/crop_D415_0.6_A_f0.png)：FS ViT-L 全分辨率把 5 mm 圆柱整根抹平，CDM 圆柱完整但整体偏近；
  - [crop_D415_0.45_B_f0.png](figs/crop_D415_0.45_B_f0.png)：CDM 把 3 mm（6 px）完整画出来，但有偏差；SwinDRNet 整帧连 8 mm 也糊掉了；
  - [crop_D405_active_0.2_A_f0.png](figs/crop_D405_active_0.2_A_f0.png)、[crop_D405_passive_0.2_A_f0.png](figs/crop_D405_passive_0.2_A_f0.png)。

### 3.4 怎么解读

- **FoundationStereo：**
  - 有源下，它的代价体和 GRU 都在 1/4 分辨率上（§2.1），< 6 px 的物体在那一层只有 1 格左右。它的先验是"表面连续"，所以干脆用背景补齐，连原始 SGM 留下的空洞也补上了，bg-filled 从 0.88 升到 0.99。
  - 模型越大、分辨率越低，越倾向于平滑，ViT-L 比 ViT-S 更差。这与 StereoPolicy 报告的 FS 深度让 ToolHang 从 84% 掉到 28% 方向一致（lit/A2 C-1）。
  - 被动图上它表现最好：保住细结构，还去掉了 SGM 的加粗。
- **SwinDRNet：**
  - 官方协议把 1280 宽压到 224（5.7 倍）。6 px 的圆柱在输入里只剩约 1 px，所以连 ≥ 8 px 的正确率都只有 0.11。
  - 切块后基本退化成"复制原始深度"（结构上就是置信度加权跟随输入，§2.1），所以只能跟原始 SGM 一样好，救不回已经被背景填平的像素。
- **CDM：**
  - 唯一一个经常**不**把细物体填成背景的模型（bg-filled 0.77，而不是 0.95 以上；present 0.23）：它从 RGB 里"看见"了圆柱。这和论文里叉子被"部分恢复"一致（lit/A2 B-4）。
  - 但它给出的深度对精密操作没法用：圆柱有 −20 到 −45 mm 的偏差，周围有大量飞点。
  - 给它理想深度，结果也一样差（≥ 8 px 正确率 0.21）。所以问题不在原始深度的 prompt，而在 RGB 分支对我们这种渲染图的理解：灰色、无纹理、光栅化的圆柱，与它训练用的 HyperSim/DREDS 等真实感渲染差别很大。**这个结论只适用于我们的渲染域，不能直接推到真机上。**
- **非学习方法：**
  - hole filling 在 6–10 px 区间小幅提高正确率（0.3 m 的 2 mm：0.51 → 0.62），代价是把剩下的空洞也变成背景。
  - guided filter 在边缘处把圆柱和桌面混在一起，更差。
  - 缩小 SGM 窗口没有用：5×5 和 3×3 让每个窗口里的散斑点更少，空洞更多，S 曲线反而向右移（w50 从 5.9 到 6.8 和 11.1 px）。这说明这里的瓶颈不只是"窗口太大"，散斑点的密度同样限制着能分辨的宽度。

### 3.5 域差（解读时要记住）

- **红外图：** SAPIEN 的散斑是光栅化渲染的投射纹理。真实 D415 的散斑更密、亮度和模糊都不同。FS 训练用的是 FSD 合成 RGB 双目对，**没有**散斑红外图，所以有源下 FS 的表现本身就带有域差。被动对照（灰度场景光照图）更接近 FS 的训练域，它在那里表现好，也符合这个解释。另外，FS 拿到的是渲染出的干净红外图，simsense 内部加的散斑和热噪声它看不到；探针已经确认噪声对结果影响很小。
- **RGB 图：** 光栅化、没有阴影的灰色圆柱和程序生成的桌面纹理，与 DREDS（Blender 光追，真实材质）、CDM（HyperSim/DREDS/HISS/IRS 加真实噪声模型）的训练数据都有明显差别。
- **相机：** D415 没有 CDM 版本，用了 D435 版；"D405 + 散斑"不是真实相机（探针已说明）。
- **原始深度的"样子"：** 我们模拟的是 SAPIEN 的 SGM，不是 RealSense 固件，没有它的后处理。CDM 学到的噪声模型是真实 D435 的，两者的空洞和填平方式可能不同。

## 4. 时间和显存（RTX 4060 Laptop 8 GB，1280×720，每帧中位数）

| 方法 | 每帧时间 | 峰值显存 |
|---|---|---|
| FS ViT-S 全分辨率 | 4.4 s | 4.3 GB |
| FS ViT-S 1/2 | 1.3 s | 1.3 GB |
| FS ViT-L 1/2 | 1.5 s | 2.5 GB |
| FS ViT-L 全分辨率 | 约 4.8 s（稳定时） | 5.5 GB |
| CDM 518 / 728 | 1.0 s / 2.8 s | 3.3 GB / 5.5 GB |
| SwinDRNet 整帧 / 切块 | 0.14 s / 0.62 s | < 1 GB |
| hole filling / guided（CPU） | 0.5 s / 0.03 s | — |
| 场景生成（SAPIEN） | 约 3–7 s/帧（GPU 和另一会话共享） | 小 |

**遇到的问题：**
- **显存冲突：** r3 会话（Robo3R）同时在用 GPU，8 GB 被占满后 WDDM 会溢出到系统内存。第一次 FS 测试单帧用了 385 s。解决办法：在共享笔记目录里和 r3 约定锁文件 `tmp/GPU_LOCK_r3/r4`。我这边的 [gpu_job.sh](../E06_depth_restore/gpu_job.sh) 会等到对方的锁不存在、并且显存占用 < 3 GB 时才开始。此后没有再冲突。
- **FS ViT-L 全分辨率**第 1 帧 12 s，后面每帧 76–80 s：PyTorch 缓存加上碎片让显存溢出。每帧之后加 `torch.cuda.empty_cache()` 后降到约 4.8 s。前 4 帧是在溢出状态下跑的，只有计时受影响，结果不受影响。
- **场景生成**在一个进程里连续建 20 多个场景时内存涨到 6.9 GB，并且卡住了（场景没有被释放）。改成每个（配置, 距离）组合单独起一个进程，并且可以续跑。
- **评估**：并行版本在系统内存紧张时报 MemoryError，还留下了 5 个孤儿 worker（我自己的，已清理）。改成单进程加 ROI 裁剪后，84 帧 × 16 种方法约 2 分钟跑完。
- 一次 torch.hub 从 GitHub 拉 dinov2 代码时遇到 504，重试成功（代码缓存在 `.cache/torch/hub`）。
- CDM 第一次运行因为 `autocast(enabled=int)` 报 TypeError，已修。

**总墙钟时间：** 约 2 小时 10 分（10:40–12:50），其中约 40 分钟在排队等 GPU。远低于 1.5 天的时间预算。

## 5. 磁盘和 R8 检查

**磁盘占用（都在项目内）：**

| 位置 | 大小 | 说明 |
|---|---|---|
| `third_party/manip-as-in-sim-suite/` | 11 GB | 两个 CDM 检查点各 5.5 GB（包含优化器状态）。只需推理的话，可以把 `state_dict` 抽出来另存，约 2.6 GB |
| `envs/r4_torch/` | 5.3 GB | |
| `third_party/FoundationStereo/` | 3.9 GB | ViT-L 3.3 GB，ViT-S 0.8 GB；作者文件夹里附带的 onnx（750 MB）已删除 |
| `third_party/DREDS/` | 1.9 GB | |
| `experiments/E06_depth_restore/` | 约 2.0 GB | `preds/` 1.6 GB（每种方法每帧的深度，npz 压缩），`data/` 333 MB，`figs/` 16 MB |
| `.cache/` 新增 | 约 30 MB | torch hub 里的 dinov2 代码、timm edgenext 权重、gdown cookie（`.cache/r4_userprofile`） |

可删的：`preds/` 可以由脚本重新生成（约 15 分钟 GPU）；CDM 检查点可以按上面的办法瘦身。

**R8：项目外没有任何写入。**
- 所有 pip、HF、torch、matplotlib 的缓存和临时目录都通过 [win_env.sh](../E06_depth_restore/win_env.sh) 指到项目里。
- gdown 运行时把 `USERPROFILE`/`HOME` 临时指向 `.cache/r4_userprofile`，因为它默认把 cookie 写到 `~/.cache/gdown`。
- 没有用 WSL，也没有执行 apt。

| 位置 | 之前（10:44，[r8_baseline.txt](r8_baseline.txt)） | 之后（12:39，[r8_after.txt](r8_after.txt)） |
|---|---|---|
| Windows `%LOCALAPPDATA%\pip` | 8738765 | 8738765 |
| Windows `%USERPROFILE%\.cache` | 2140121597 | 2140121597 |
| 其中 `huggingface` / `torch` | 27771 / 260489449 | 27771 / 260489449 |
| WSL `~/.cache` | 1735761387 | 1735761387 |
| WSL `~/.local` | 762689332 | 762689332 |

另外，`find -newermt 10:44` 在 `%USERPROFILE%\.cache` 和 `%LOCALAPPDATA%\pip` 下没找到新文件；`~/.gdown`、`~/.cache/gdown`、`~/.huggingface` 都不存在。项目外唯一写过的是会话框架的共享笔记目录（GPU 协调笔记），不属于 R1 的范围。

## 6. 局限

1. 全部是模拟数据，没有和真实 D415/D435 对照。被动结果依赖我们的高对比度纹理和光照：白色圆柱贴在暗色纹理桌面上（探针 §5 已提醒）。真实世界里关掉投射器后，弱纹理区域会大面积失效。
2. 每个格子只有 3 帧（噪声随帧变化，场景本身不变），没有误差条。逐帧数据在 per_frame.csv 里。同一格 3 帧之间正确率的极差：中位数 0.003，90% 分位 0.07，最大 0.40（都出现在 S 曲线的陡峭段）。
3. 只测了竖直圆柱、单一视角和单一背景。
4. 学习方法都没有在我们的域上微调（任务要求只做推理）。CDM 和 SwinDRNet 的差结果有相当一部分可能来自 RGB 域差。
5. FS ViT-L 全分辨率只跑了 D415 有源和 D405 有源 0.1/0.2 m（30 帧），因为它最慢，而且已经明显最差。

## 7. 对项目的含义

- 对 DECISIONS.md 里的问题"能不能靠深度修复把测量阶段的丢失补回来"，在这个模拟器里的回答是**不能**。至少现成的、只做推理的 SOTA 都不行：< 6 px 的部分仍然丢失，或被填成背景，或像 CDM 那样出现几厘米的偏差。所以"测量丢失"应该作为一个独立的、修复模型解决不了的损失项保留在实验设计里。
- 如果要在仿真里做"感知更好"这一档，**被动双目 + FoundationStereo** 是最有希望的组合：细结构保得住、不加粗。下一步值得在真机上验证：在 D415/D405 上关掉投射器，再跑 FS。
- S 曲线退化模型（探针 §6 A 方案）可以直接用原始 SGM 的曲线。本实验说明换成 FS 或修复模型后的曲线不会更好，有源下反而更陡（更彻底地填成背景）。

## 8. 文件清单和复现

- `experiments/E06_depth_restore/`：
  - `gen_scenes.py`（场景和输入）、`simsense_shim.py`、`table_texture.png`（从探针复制）
  - `run_fs.py`、`run_swindr.py`、`run_cdm.py`、`baselines.py`
  - `metrics.py`、`evaluate.py`、`make_crops.py`、`common.py`
  - `gpu_job.sh`（GPU 锁）、`queue*.sh`、`win_env.sh`
- `experiments/E06_depth_restore/`：本报告、`summary_table.md`、`summary.csv`、`per_frame.csv`、`scurve_fit.csv`、`figs/`、`logs/`、`data/`、`preds/`、`gen_scenes.log`、`r8_baseline.txt`、`r8_after.txt`

```bash
source experiments/E06_depth_restore/win_env.sh
envs/sapien/Scripts/python experiments/E06_depth_restore/gen_scenes.py --frames 3 --configs D415 --dists 0.3   # 每个 (配置, 距离) 一个进程
envs/r4_torch/Scripts/python experiments/E06_depth_restore/baselines.py
bash experiments/E06_depth_restore/gpu_job.sh experiments/E06_depth_restore/logs/x.log run_fs.py --ckpt 11-33-40 --scale 1.0 --name fs_vits_full
#   同样方式运行：run_swindr.py --mode full|tile；run_cdm.py --input_size 518|728 [--prompt ideal] [--true_rgb 1]
envs/r4_torch/Scripts/python experiments/E06_depth_restore/evaluate.py
envs/r4_torch/Scripts/python experiments/E06_depth_restore/make_crops.py
```
