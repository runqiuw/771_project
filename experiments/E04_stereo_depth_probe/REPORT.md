# S3 / 探针 D：真实感双目深度模拟（SAPIEN `StereoDepthSensor`）

2026-10-15 · 执行会话 S3 · 计划：[PRELIM_PLAN.md](../../docs/experiments/PRELIM_PLAN.md) §5 S3

## 0. 结论

**本机可以跑真实感双目深度。** 用 Windows 原生 Python 3.13 + SAPIEN 3.0.3（PyPI 的 win_amd64 wheel）就能在 RTX 4060 Laptop（compute capability 8.9）上运行 `StereoDepthSensor`，GPU 上做 SGM，不需要 WSL、不需要 apt。要绕开两个 SAPIEN 的 bug（见 §2），绕法都在我们自己的代码里，没有改安装包。1280×720 下每帧约 75–100 ms（约 10–13 fps），显存占用很小。

**细结构在模拟双目深度里大量丢失，丢失量主要由"物体在深度图里有几个像素宽"决定：**

| 圆柱在深度图中的宽度 | 有源（D415 散斑）双目：圆柱像素中深度误差 < 5 mm 的比例 |
|---|---|
| ≤ 4.5 px | 0–10%（基本全丢） |
| 6–7 px | 约 50% |
| ≥ 7.6 px | 76–94% |

- 1 mm 圆柱在 D415 配置下 0.3/0.45/0.6 m **全部丢失**；2 mm 只有 0.3 m 保住一半；5 mm 在各距离保留 76–94%。
- **失败方式不是"空洞"，而是"被背景填平"**：细圆柱的像素拿到的是它后面桌面的深度（中位误差 +87 到 +160 mm），所以点云里不会留下缺口，这些点直接"搬"到了桌面上。另外，物体边缘有投射器阴影和遮挡造成的无效区。
- 关掉红外噪声以后结果几乎一样，所以丢失来自匹配窗口（7×7 census / 7×7 block）和物体宽度之间的几何关系，而不是噪声。
- 被动双目（D405 式几何，不打散斑）结果完全不同：高对比度的细圆柱几乎都保住了，但会被"加粗"约 2 倍。这个结果强烈依赖我随手做的桌面纹理和光照，**不要当成定量结论**（见 §5）。

**对 DECISIONS.md 里那条审稿意见的含义：** "理想深度下细结构只在采样阶段丢失"这个前提在模拟的真实传感器里不成立：在 D415 典型工作距离上，1–2 mm 的结构在测量阶段就已经消失了，然后才轮到采样预算。这和 Robo3R 里原始 D455 深度在细物体附近运动规划只成功 2/5 是一致的（定性一致，我们没有做真实传感器的标定）。

## 1. 环境和版本

| 项 | 值 |
|---|---|
| 平台 | Windows 11，原生（没有用 WSL） |
| Python | 3.13.14，venv 位于 `envs/sapien/` |
| SAPIEN | 3.0.3（`sapien-3.0.3-cp313-cp313-win_amd64.whl`，44.6 MB，下载到 `tmp/s3_wheels/`） |
| 其他包 | numpy 2.5.4，opencv-python 5.0.0.93，transforms3d 0.4.2，matplotlib 3.11.2 |
| GPU | RTX 4060 Laptop，CC 8.9，驱动 591.86；渲染走 Vulkan，SGM 走 CUDA（`simsense.dll`） |

**为什么选 SAPIEN 3 而不是 2.2：**
- PyPI 上 SAPIEN 2.2.x 只有 Linux 的 wheel（cp37–cp311，manylinux2014），没有 Windows 版。在 WSL 里用它要满足两件事：一是另装 Python 3.11（WSL 里只有 3.12）；二是要有能用的 Vulkan。WSL 的 `/usr/share/vulkan/icd.d/` 里只有 Mesa 的 ICD（lvp/intel/radeon/nouveau 等），没有 NVIDIA 或 dzn 的 Vulkan 驱动，补上需要 apt，按 R4 得先问 RW。SAPIEN 3 在 Windows 上直接能用，所以没有走这条路。
- SAPIEN 3.0.3 的 wheel 自带 `sapien/simsense.dll` 和 `sapien/sensor/stereodepth.py`，也就是 2.2 文档里的同一个传感器（`StereoDepthSensor`，出自 arXiv 2201.11924）。
- 2.2 文档写的 "CC 6.0–8.6" 在 3.0.3 上不构成限制：8.9 能正常跑。
- ManiSkill3 依赖 SAPIEN 3.x，它的双目深度相机封装的就是这个传感器。**ManiSkill3 我没有装，也没有核实它的代码**，这一点未经验证。

## 2. 遇到的问题和绕法（R9：文件和行号）

以下路径都相对于 `envs/sapien/Lib/site-packages/sapien/`。

1. **构造函数类型不匹配（TypeError）。** 报错位置是 `sensor/simsense_component.py:217`，`DepthSensorEngine(...)` 收到了 float64 数组（配准矩阵 a1–a3）和 1 元素数组（`b[0..2]`），而 binding 只接受 float32 数组和 Python float（签名见 `pysapien/simsense.pyi`）。原始报错存在 [smoke_test.log](smoke_test.log)。
   绕法：[experiments/E04_stereo_depth_probe/simsense_shim.py](../E04_stereo_depth_probe/simsense_shim.py) 在模块命名空间里包了一层构造函数，先做类型转换再调用。
2. **Vulkan→CUDA 互操作在 Windows 上段错误。** `sensor/stereodepth.py:295`（`compute_depth` 里调用的 `get_picture_cuda("Color")`）报 `Windows fatal exception: access violation`。普通相机的 `get_picture_cuda` 也一样会崩（[cuda_interop_test.py](../E04_stereo_depth_probe/cuda_interop_test.py)），所以这是 Windows 版的互操作问题，和双目传感器本身无关。
   绕法：`DepthSensorEngine.compute` 有一个接受 uint8 numpy 数组的重载（`pysapien/simsense.pyi`）。我先用 `get_picture("Color")` 把红外图读回 CPU，转成 uint8 再喂进去。SGM 仍然在 GPU 上算，代价是多一次读回（约 20 ms）。
3. **`StereoDepthSensor` 的 `take_picture()`**（`sensor/stereodepth.py:275-292`）拍完红外图之后又调用了一次 `update_render()`，再去读图就会触发 "getting picture without taking picture" 警告。我在 `probe.py` 的 `capture()` 里自己按"打开投射器 → 渲染 → 拍照 → 立刻读图 → 关闭投射器"的顺序来做。
4. **被动模式：** SAPIEN 3 的 `_create_light()`（`sensor/stereodepth.py:530`）要求一定要有图案纹理，传 `light_pattern=None` 会报错。绕法是照样加载纹理，但把 `_ir_mode` 换成空操作，让投射器一直不亮。
5. **CPU 版 `ActiveLightSensor` 在 SAPIEN 3 里不能用：** `sensor/__init__.py:17` 把它注释掉了；直接 import `sensor/activelight.py` 会报 `ImportError: cannot import name 'Renderer' from 'sapien.core'`，因为第 17 行用的还是 SAPIEN 2 的 API。既然 GPU 版能跑，就没有再去测 CPU 版的速度。

## 3. 实验设置

脚本：[experiments/E04_stereo_depth_probe/probe.py](../E04_stereo_depth_probe/probe.py)；作图：[make_figs.py](../E04_stereo_depth_probe/make_figs.py)

- **场景：** 带纹理的桌面（多尺度噪声纹理，[table_texture.png](../E04_stereo_depth_probe/table_texture.png)），一个 4 cm 的方块，三根竖直圆柱（直径 1/2/5 mm，长 12 cm，浅灰色漫反射）并排立在桌上。相机俯视 30°，对准圆柱中点，斜距记为 `dist`。圆柱横向间距为 `clip(0.25·dist, 2.5 cm, 6 cm)`，方块离每根圆柱的轴都超过 2 cm。渲染器是默认的光栅化，没有用光线追踪，所以也没有镜面或透明材质效应。
- **配置：** 深度都表示在左红外相机坐标系下（和 RealSense 的深度流一样），分辨率 1280×720，关闭 depth dilation。每个场景拍 5 帧，噪声按帧变化。

| 配置 | fx (px) | 基线 | 投射器 | max_disp | 距离 (m) |
|---|---|---|---|---|---|
| D415_disp128 | 920（SAPIEN 的 D415 预设） | 55 mm | D415 散斑 | 128（SAPIEN 默认值） | 0.3 / 0.45 / 0.6 |
| D415_disp256 | 920 | 55 mm | D415 散斑 | 256 | 同上 |
| D415_disp256_nonoise | 920 | 55 mm | D415 散斑，关闭红外噪声 | 256 | 同上 |
| D405_active | 674（HFOV 87°） | 18 mm | **借用 D415 散斑**（真实的 D405 没有投射器，所以这一项偏乐观） | 256 | 0.1 / 0.2 / 0.3 / 0.6 |
| D405_passive | 674 | 18 mm | 无（被动） | 256 | 同上 |

- SGM 参数全部用 SAPIEN 默认值：census 7×7，block 7×7，P1/P2 = 8/32，uniqueness 15，左右一致性检查 1，中值滤波 3。这些参数**没有对照真实的 D415 调过**。
- **理想深度**取光栅化的 Position buffer，分割取 entity id。理想深度和双目深度在同一个相机、同一组像素上比较。
- **指标**（每根圆柱，5 帧取平均）：
  - `width_px`：直径 × fx / 距离；
  - `ideal pts`：理想深度反投影后，落在圆柱表面附近（离轴 ≤ r + 1 mm，高度在圆柱范围内）的点数；
  - `stereo pts on cyl`：双目深度反投影后，满足同样条件的点数；
  - `retention` = stereo / ideal，大于 1 表示物体被"加粗"；
  - `mask correct`：圆柱分割掩码里双目深度有效、并且和理想深度相差 < 5 mm 的像素比例；
  - `median err`：掩码里有效像素的深度误差中位数；
  - `near` / `halo`：离轴 r+1 到 r+5 mm（加粗）和 r+5 到 r+20 mm（飞点）的双目点数。
  - 理想深度用同一套反投影算出来的点，约 94% 落在圆柱上，剩下的约 6% 是桌面附近的 5 mm 和顶端被裁掉的部分。这说明反投影和坐标系是对的。

## 4. 结果

完整表格：[summary_table.md](summary_table.md)（逐帧数据在 [per_frame.csv](per_frame.csv)，汇总在 [summary.csv](summary.csv)，控制台输出在 [probe_stdout.txt](probe_stdout.txt)）。

### 4.1 D415 式（有源，max_disp 256）

| 距离 | 直径 | 宽度 (px) | 理想点数 | 双目点数 | 保留率 | 掩码正确率 | 中位误差 |
|---|---|---|---|---|---|---|---|
| 0.30 | 1 mm | 3.0 | 969 | 0 | 0.00 | 0.02 | +137 mm（变成背景） |
| 0.30 | 2 mm | 6.1 | 1828 | 1018 | 0.56 | 0.50 | +0.8 mm |
| 0.30 | 5 mm | 15.0 | 4853 | 4754 | 0.98 | 0.94 | +0.4 mm |
| 0.45 | 1 mm | 2.0 | 418 | 0 | 0.00 | 0.03 | +135 mm |
| 0.45 | 2 mm | 4.1 | 806 | 24 | 0.03 | 0.07 | +88 mm |
| 0.45 | 5 mm | 10.1 | 2099 | 1925 | 0.92 | 0.86 | +0.8 mm |
| 0.60 | 1 mm | 1.5 | 232 | 0 | 0.00 | 0.02 | +124 mm |
| 0.60 | 2 mm | 3.1 | 534 | 0 | 0.00 | 0.02 | +160 mm |
| 0.60 | 5 mm | 7.6 | 1164 | 1027 | 0.88 | 0.77 | +2.2 mm |

- **max_disp = 128（SAPIEN 默认）时，0.3 m 整个场景都失效：** 视差 920 × 0.055 / 0.3 ≈ 169 px，超过了搜索范围（最近可测距离约 920 × 0.055 / 128 ≈ 0.40 m）。这时不会返回空洞，而是匹配到错误的视差，5 mm 圆柱的误差有 +437 mm。0.45 m 和 0.6 m 的结果和 max_disp 256 基本一样。所以场景相机如果放在 0.3 m 左右，必须扩大视差搜索范围（对应真实 D415 的 disparity shift 或降低分辨率）。
- **关掉噪声**（D415_disp256_nonoise）之后各项指标的变化都在 ±0.04 以内，噪声不是主因。

### 4.2 D405 式（近距离腕部相机）

- **有源（借用散斑，偏乐观）：** 1 mm 在 0.1 m（6.5 px）只保留 9%，0.2 m 以外基本为 0；2 mm 在 0.1 m 保留 0.88，0.2 m 保留 0.51，0.3 m 保留 0.05；5 mm 在 0.6 m（5.6 px）只剩 0.15。和 D415 一样，基本由像素宽度决定。在 0.1 m 处，散斑点本身就比 1 mm 的圆柱还粗（见 crop 图），投射器阴影也更宽。
- **被动：** 1–2 mm 圆柱在 0.1–0.3 m 的掩码正确率达到 0.94–1.00，但保留率有 1.6–2.6，说明物体被加粗，每侧多出约 2 px。到 0.6 m 时，掩码正确率降到 0.27–0.53，并且出现大量飞点。另外，5 mm 圆柱在 0.1 m 时掩码正确率只有 0.44，因为它表面均匀、没有纹理。桌面本身在被动模式下大部分无效。这一组结果高度依赖纹理和光照：白色圆柱贴在暗色纹理桌面上，对比度非常高。

### 4.3 图

- [figs/retention_vs_width.png](figs/retention_vs_width.png)：保留率和掩码正确率随像素宽度的变化，所有配置画在一起。有源配置都落在同一条 S 形曲线上，转折点在约 6–8 px，和 7×7 的匹配窗口相当。
- `figs/crop_<配置>_<距离>.png`：每张图依次是左红外图、理想深度、双目深度（黑色表示无效）、误差图（黑线是圆柱轮廓）。图里圆柱从左到右依次是 5、2、1 mm。值得先看的几张：
  - [crop_D415_disp256_0.3.png](figs/crop_D415_disp256_0.3.png)：1 mm 圆柱完全被背景填平；
  - [crop_D415_disp128_0.6.png](figs/crop_D415_disp128_0.6.png)：只剩 5 mm 圆柱，并且旁边有投射器阴影；
  - [crop_D405_active_0.1.png](figs/crop_D405_active_0.1.png)：近距离时散斑比细圆柱还粗；
  - [crop_D405_passive_0.2.png](figs/crop_D405_passive_0.2.png)：被动模式下细圆柱被加粗，桌面大部分无效。
- 第 0 帧的原始数组（理想深度、双目深度、左红外图、分割）存在 [frames_f0.npz](../../runs/E04_stereo_depth_probe/frames_f0.npz)（29 MB）。

### 4.4 速度（1280×720，去掉第一帧预热后取中位数）

| 步骤 | 时间 |
|---|---|
| 理想深度和分割（渲染 + 读回） | 约 21 ms |
| 两张红外图（渲染 + 读回） | 约 21 ms |
| SGM（GPU） | 31 ms（max_disp 128）/ 57 ms（max_disp 256） |
| 合计 | 约 75–100 ms/帧 |

第一帧约 280 ms（初始化）。整个探针跑 5 个配置、16 个场景、80 帧，总共不到 1 分钟。GPU 占用很轻。

## 5. 局限（写论文时要说清楚）

1. **没有和真实传感器对照。** SGM 参数是 SAPIEN 的默认值，没有用真实 D415 的数据标定。数字只能说明"在这个模拟器里会怎样"，不能当成 D415 的实测。
2. **只用了光栅化渲染：** 没有光线追踪，没有镜面、透明或金属材质，而这些情况在真实传感器上更糟。另外，RealSense 固件里的后处理（spatial/temporal/hole filling）也没有模拟。
3. **"D405_active" 是人为配置：** 真实的 D405 没有投射器。被动那一组结果强烈依赖我自己做的纹理和光照，只能看作"对比度很高时的乐观上界"。
4. 只测了竖直圆柱、单一视角（俯视 30°）和单一背景（纹理桌面）。圆柱横着放、背景更近或者背景杂乱时，结果可能不同。

## 6. 对管线的建议

我们的主管线是 MuJoCo（robosuite/MimicGen/Adapt3R），不是 SAPIEN，所以"本机能跑"并不等于"管线里能直接用"。可选的做法：

- **A. 在 MuJoCo 深度上加一个经过校准的退化模型（推荐先做，最便宜）。** 参数直接用本探针的曲线：
  - 对每个连通的细结构，用分割和深度估计它在深度图里的像素宽度 w；
  - 按 p_keep(w) 决定它的像素保不保留，p_keep 就是 retention_vs_width 里的 S 形曲线：w ≤ 4.5 px 时约 0–0.1，6–7 px 时约 0.5，w ≥ 8 px 时约 0.8–0.95；
  - **没保留的像素要换成背景深度**（沿视线方向取后面那个表面的深度，用对应背景的 Position 或者对邻域背景做插值），而不是设成空洞；
  - 在物体朝投射器阴影的一侧加一条无效带，宽度约为 视差 × 投射器偏移 / 基线；
  - 保留下来的像素加约 1–2 mm 的偏差和噪声。
  这样可以把 P1/P2 的"采样丢失"和"测量丢失"拆开来分析。
- **B. 用 simsense 处理 MuJoCo 渲染出来的双目图：** 由于 `DepthSensorEngine.compute` 有 uint8 numpy 的重载（§2 第 2 条），这个引擎可以吃任何经过校正的双目图。在 MuJoCo 里放两台相机就能得到"被动双目"深度。MuJoCo 的灯不能投射纹理，所以模拟不了散斑；如果要有源，只能在物体纹理上做文章。**这条路没有测试过。**
- **C. 拿 SAPIEN/ManiSkill3 当第二个 benchmark，直接用 `StereoDepthSensor`：** 本机每帧约 0.1 s，用于评估或者小规模训练都够。这也顺带满足 DECISIONS.md 里"不止一个 benchmark"的要求。代价是要在 Windows 原生环境下跑（WSL 缺 Vulkan），并且要带上 §2 的两个绕法。

## 7. 时间和磁盘

- **耗时：** 墙钟时间约 22 分钟（02:59 开始，03:21 结束），远低于 3 小时的上限。其中环境搭建约 5 分钟，排查两个 bug 约 5 分钟，探针和作图约 10 分钟，写报告约 5 分钟。
- **磁盘：** 见 [r8_after.txt](r8_after.txt) 末尾的"project dirs"一节。`envs/sapien` 380 MB，`experiments/E04_stereo_depth_probe` 34 MB（其中 npz 29 MB），`experiments/E04_stereo_depth_probe` 0.4 MB，`tmp/s3_wheels` 43 MB（可以删掉）。另外 `.cache/pip` 共 130 MB，是和其他会话共享的，其中 S3 的部分主要是 opencv、numpy、matplotlib 的 wheel。

## 8. R8 收尾检查（没有写到项目外）

- 所有 pip 操作都设置了 `PIP_CACHE_DIR=$PROJ/.cache/pip`、`TEMP/TMP=$PROJ/tmp`，作图时设置了 `MPLCONFIGDIR=$PROJ/.cache/matplotlib`。没有用 WSL 安装任何东西，也没有执行 apt。
- 前后对比（前：[r8_baseline.txt](r8_baseline.txt)，02:59；后：[r8_after.txt](r8_after.txt)，03:13 以后）：

| 位置 | 之前 (bytes) | 之后 (bytes) |
|---|---|---|
| WSL `/home/cooper/.cache` | 1735761387 | 1735761387 |
| WSL `/home/cooper/.local` | 762689332 | 762689332 |
| Windows `%LOCALAPPDATA%\pip` | 8738765 | 8738765 |
| Windows `%USERPROFILE%\.cache` | 2140121597 | 2140121597 |

**结论：项目外没有任何写入。** 四处大小一字节不差；`find -newermt 02:59` 在 Windows pip/.cache 下没找到新文件；WSL 完全没用到。项目外唯一的文件是会话间的交接笔记（`%APPDATA%\Claude\side-session-notes\...\s3_depth_probe.md`，这是会话框架自带的共享目录，不属于 R1 的范围）。主会话转达 RW 已批准 R4（apt、软链），但 S3 两样都没用到。

## 9. 文件清单

- `envs/sapien/`：Windows venv（SAPIEN 3.0.3）
- `experiments/E04_stereo_depth_probe/`：`smoke_test.py`（冒烟测试）、`cuda_interop_test.py`（复现互操作崩溃）、`simsense_shim.py`（类型转换绕法）、`probe.py`（主探针）、`make_figs.py`（作图和汇总表）、`table_texture.png`
- `experiments/E04_stereo_depth_probe/`：本报告、`summary_table.md`、`summary.csv`、`per_frame.csv`、`timing.csv`、`frames_f0.npz`、`figs/`、日志和两份 R8 记录

复现命令（PowerShell 或 Git Bash，在项目根目录下执行）：
```
envs/sapien/Scripts/python experiments/E04_stereo_depth_probe/probe.py --frames 5
envs/sapien/Scripts/python experiments/E04_stereo_depth_probe/make_figs.py
```
