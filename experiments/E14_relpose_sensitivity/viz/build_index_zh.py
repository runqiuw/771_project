"""Builds viz/index_zh.html: Chinese version of index.html (same numbers, terminology kept in English)."""
import html
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401
from build_index import CSS, REL_RUNS, extra_stats, example_rows  # noqa: E402

WHY_ZH = {
    200000: "最干净的 held-out 成功：没有 ring contact，entry offset (1.9, 2.5) mm，67 步完成（expert 84 步）。展示“正常工作”的样子（approach side +1）。",
    200048: "较难的 approach side（−1：needle 必须先绕过 ring 再回来穿过）上的 held-out 成功。Entry (−3.5, −0.6) mm，tilt 2.9°，短暂 ring contact（5 步）。",
    200092: "蹭了很久才成功：73 步 contact，147 步成功（expert 63 步）。说明 policy 有时能从 jam 里恢复。",
    200074: "最让人困惑的失败：入口平面处 entry offset (0.4, 3.0) mm、tilt 0.8°，几乎对准，却有 148 步 ring contact 且最终没成功。",
    200019: "入口平面处横向偏差很大（u 方向 +28.7 mm），side −1。代表 entry error 最大的那类失败。",
    200020: "入口平面处 tilt 很大（61.6°）：needle 是横着撞上 ring，而不是沿轴向接近。",
    200011: "中等 error 失败中蹭得最久的：125 步 contact，entry offset (−8.6, −5.2) mm，tilt 3.0°，side +1。典型的“一直蹭到 horizon”。",
    200026: "既不进入入口平面也从没碰到 ring：一直停在入口面前约 37 mm 处徘徊（side +1）。",
    200014: "没有 contact，但 tip 漂走了：最后停在 ring 平面之外约 185 mm、侧向 116 mm 处（side −1）。",
    100001: "训练 init 成功（该 seed 是 100 条训练 demo 之一），side +1：policy 几乎完全复现 expert 的路径（entry offset 0.1 mm）。",
    100009: "训练 init 成功，side −1（较难的一侧）：零 ring contact，entry (−1.0, −0.2) mm，tilt 0.3°。",
    100032: "训练 init 上 5/48 个失败之一（side −1）：entry offset (−6.9, −1.8) mm，55 步 contact。",
}
CAT_ZH = {"success": "成功", "contact": "contact 失败", "not_reached": "not_reached 失败",
          "train success": "训练 init 成功", "train failure": "训练 init 失败"}
SPLIT_ZH = {"test": "held-out test", "train": "训练"}


def main():
    X = extra_stats()
    ov = json.load(open(os.path.join(HERE, "overview_stats.json")))
    tr = json.load(open(os.path.join(HERE, "training_stats.json")))
    ex = example_rows()
    b, ring, nn, ini, f = ov["bias"], ov["ring"], ov["nn"], ov["init"], ov["funnel"]
    h = []
    A = h.append
    A(f"<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
      f"<title>E14 Step 0 失败可视化</title><style>{CSS}</style></head><body><main>")
    A("<h1>E14 Step 0：GT-state policy 到底在哪里出错？</h1>")
    A("<p class='sub'>3 mm clearance 的 policy（<code>pol_c3</code>，held-out test init 上 strict 22/100）与 E13 expert 在<b>同一初始状态</b>下的对比。"
      "本页全部内容都由已有数据重放或重画而来（保存的 start state + 已执行的 actions + 逐步 log），没有做任何新的训练或评估。"
      "生成于 2026-11-02，脚本在 <code>experiments/E14_relpose_sensitivity/viz/</code>（<code>render_examples.py</code>、<code>example_plots.py</code>、"
      "<code>overview.py</code>、<code>training.py</code>、<code>build_index.py</code>、<code>build_index_zh.py</code>）。"
      "图中的文字（标题、坐标轴）仍为英文。<a href='index.html'>English version</a></p>")

    A("<h2>1. 失败是什么样子（来自 log 的事实）</h2><div class='obs'><ol>")
    A(f"<li><b>Policy 接近 ring 的过程和 expert 差不多，但最后约 40 mm 没有 align。</b>"
      f"入口面前各个平面处 tip 的 worst-axis offset（p50，mm；<a href='figs/ov_funnel.png'>ov_funnel</a>）：100 mm 处 policy "
      f"{f['policy_w']['100'][0]:.0f} vs expert {f['expert_w']['100'][0]:.0f}；40 mm 处 {f['policy_w']['40'][0]:.0f} vs {f['expert_w']['40'][0]:.0f}；"
      f"15 mm 处 {f['policy_w']['15'][0]:.0f} vs {f['expert_w']['15'][0]:.1f}；0 处 {f['policy_w']['0'][0]:.0f} vs {f['expert_w']['0'][0]:.2f}。"
      f"Policy 的 error 从 25 mm 到 0 之间没有缩小；expert 则在 40 mm 到 15 mm 之间从 {f['expert_w']['40'][0]:.0f} 降到约 1 mm。"
      f"Needle tilt（p50）在 60 mm 处就已是 {f['policy_t']['60'][0]:.1f}°，到入口面仍是 {f['policy_t']['0'][0]:.1f}°（expert {f['expert_t']['60'][0]:.2f}° / {f['expert_t']['0'][0]:.2f}°）。</li>")
    A(f"<li><b>Policy 会碰 ring 并推动它；expert 几乎从不。</b>{X['pol_contact']}/100 个 policy rollout 有 ring contact（expert {X['exp_contact']}/100）。"
      f"Tripod 是自由体：policy rollout 中 ring 中心移动 &gt;1 mm 的有 {ring['moved_gt1_all']}/100，&gt;10 mm 的有 {ring['moved_gt10_all']}，&gt;100 mm 的有 {ring['moved_gt100_all']}"
      f"（expert：{X['expert_disp_gt1']}/100 移动过，seed {X['exp_disp_seed']}，最大 {X['expert_disp_max']:.0f} mm；其余 99 个 run 为 0.0 mm）。"
      f"22 个成功里有 {ring['moved_gt10_success']} 个在成功前就把 ring 推动了 &gt;10 mm（成功帧时仍偏移 &gt;10 mm 的有 {ring['moved_gt10_success_at_end']} 个）；"
      f"strict success 是按 ring 当时的位姿判定的。{X['n_fail']} 个失败中有 {X['fail_ring_moved_gt100_end']} 个最终把 ring 拖离起点 &gt;100 mm（沿桌面拖走或翻倒；见 200074、200011、200092）。</li>")
    A(f"<li><b>多数失败不是“差一点”。</b>ε = 0 处的 entry-plane offset（30 mm window 内）：policy p50 12.4 mm、p90 26 mm，expert 为 0.75 / 1.5 mm；policy 只有 12/100 的穿越落在 ±3 mm 内。"
      f"Offset 铺满了整个 ±30 mm window（<a href='figs/ov_entry.png'>ov_entry</a>）；离孔轴超过 30 mm 的穿越不计入，所以这个分布是被截断的。"
      f"但也有几乎对准却仍失败的情况（200074：entry (0.4, 3.0) mm，tilt 0.8°）：tip 从约第 65 步起一直停在远端面（约 −10 mm，离成功所需的 −20 mm 还差一截）直到 horizon，同时 ring 被拖走约 1 m（<a href='#s200074'>例子</a>）。</li>")
    A(f"<li><b>见过与没见过的 start state，差别是质的，不只是比率。</b>在自己的训练 init 上（成功 {tr['train_inits']['ok']}/{tr['train_inits']['n']}），policy 的 entry 为 p50 {tr['train_worst_mm_p50']:.2f} mm，"
      f"与 expert 相当，只有 {tr['train_contact_frac']*100:.0f} % 的 rollout 碰 ring；held-out init 上为 p50 {tr['test_worst_mm_p50']:.1f} mm，{tr['test_contact_frac']*100:.0f} % 碰 ring"
      f"（<a href='figs/tr_gap.png'>tr_gap</a>）。训练 loss 到 epoch 253 仍在下降（epoch 100 时 0.0121 → {tr['loss_c3']['253']:.4f}）；日志里没有 validation loss。</li>")
    A(f"<li><b>哪些 start state 容易失败。</b>Approach side −1（needle 必须先越过 ring 再回来）：{ini['side'][1]}，对比 side +1 的 {ini['side'][0]}；side 由 ring yaw 决定"
      f"（这批 init 中 +1：74–149°，−1：32–76°），所以 ring-yaw tercile 的效应（{ini['yaw'][0][2]}、{ini['yaw'][1][2]}、{ini['yaw'][2][2]}）与它是同一个因素。"
      f"In-hand 的轴向/垂直偏移看不出趋势；in-hand pitch 有轻微趋势（最低 tercile {ini['theta'][0][2]}）。"
      f"到最近训练 start state 的距离（全特征）与失败相关（Spearman {nn['all']['spearman']:+.2f}，p = {nn['all']['p']:.3f}；terciles {', '.join(nn['all']['terciles'])}），"
      f"但只用 ring pose 或只用 in-hand 参数的版本不相关（ρ = {nn['ring']['spearman']:+.2f} / {nn['hand']['spearman']:+.2f}）（<a href='figs/ov_init.png'>ov_init</a>、<a href='figs/ov_nn.png'>ov_nn</a>）。</li>")
    A(f"<li><b>du ≈ −3.3 mm 的 bias 很弱，不是系统性的。</b>du 均值 {b['du']['mean']:+.1f} mm（bootstrap 95 % CI [{b['du']['bootstrap_95_mean'][0]:+.1f}, {b['du']['bootstrap_95_mean'][1]:+.1f}]，"
      f"Wilcoxon p = {b['du']['wilcoxon_p']:.3f}，sign test p = {b['du']['sign_p']:.2f}，{b['du']['frac_neg']*100:.0f} % 的穿越为负），而散布约 ±15 mm；dv 均值 {b['dv']['mean']:+.1f} mm。"
      f"两个 approach side 上符号相同（side +1 {b['du_side+1']['mean']:+.1f}，side −1 {b['du_side-1']['mean']:+.1f}），"
      f"在 world frame 中 entry offset 均值为 ({b['world_mean_xyz'][0]:+.1f}, {b['world_mean_xyz'][1]:+.1f}, {b['world_mean_xyz'][2]:+.1f}) mm，std ({b['world_std_xyz'][0]:.0f}, {b['world_std_xyz'][1]:.0f}, {b['world_std_xyz'][2]:.0f}) mm。"
      f"Policy 成功的均值为 (−0.91, +1.06) mm（tables.md）。Expert 的 du 为 +0.63 mm（<a href='figs/ov_bias.png'>ov_bias</a>）。</li>")
    A(f"<li><b>不是 freeze，也不是掉 needle。</b>没有任何 rollout 丢掉 needle（grasp lost 0/100）。{X['n_fail']} 个失败中，"
      f"最后 50 步 tip 速度中位数 &lt;0.5 mm/step 的有 {X['fail_speed_lt05']} 个（所有失败的中位数 {X['fail_speed_med']:.1f} mm/step）；"
      f"结束时 tip 在 ring 中心 30 mm 以内的有 {X['fail_tip_within_30mm_of_ring_end']} 个。两个没有 contact 的 not_reached 情形不同：200026 在入口面前约 37–54 mm 处徘徊，并向侧面漂移约 25 mm；"
      f"200014 则漂到了 ring 平面之外 185 mm。</li>")
    A("</ol></div>")
    A("<h2>2. 假设（本页没有检验）</h2><div class='hyp'><ul>"
      "<li><b>对 100 条 demo 的记忆。</b>训练 init 上接近 expert，contact 比例从 19 % 升到 held-out 的 87 %，训练 loss 持续下降却没有 validation 信号：100 个 start state 的 8750 帧可能不足以让 policy 学到可泛化的 closed-loop 修正。检验方式：更多 demo，或加 held-out validation loss / early stopping。</li>"
      "<li><b>最后接近阶段没有 closed-loop 修正。</b>60 mm 处的 offset 和 tilt 与入口面处一样。Expert 的最终 align 是独立的脚本阶段（stage → align → insert），由 ring pose 驱动；chunk 16 + EMA 的 low-dim DP 可能复现了该阶段的平均形状，却没有让动作依赖 ring 相对误差。检查：对训练 init 的 observation 中的 ring pose 加扰动，看动作是否变化（即 Step 1）。</li>"
      "<li><b>Contact 会移动 target。</b>Ring 很轻，可被拖动；一旦 policy 碰到它，状态就落在 expert 数据之外（expert 从不 contact），恢复变成 out-of-distribution。含 contact 的 demo 或 DAgger 式数据可以检验这点。</li>"
      "<li><b>Side −1 更难且覆盖不足。</b>它只占 demo 的三分之一，且绕过 ring 的路径更容易积累早期误差。成功率 4/42 vs 18/58。需要更多 side −1 demo 才能与一般的数据不足区分开。</li>"
      "<li><b>Temporal ensembling 是次要因素。</b>不用 11/34，用 8/34，在 CI 之内；解释不了 90 % → 22 %。</li>"
      "</ul></div>")

    A("<h2>3. 示例 rollout：同一 start state 下 policy vs expert</h2>")
    A("<p>按 tables.md 的 failure stage 挑选：3 个 policy 成功，4 个 'contact' 失败（61 个蹭 ring 直到 horizon 的那类；刻意覆盖几乎对准、大横向偏差、大 tilt、长时间 rub），"
      "2 个没有 ring contact 的 'not_reached' 失败，以及 3 个训练 init rollout（2 个成功作对照，1 个是 5 个失败之一）。选择是按每个 seed 的 log 手工挑的，不是随机的。"
      "<b>视频</b>：上排 = policy，下排 = expert，同一 start state、同一 step 序号（每 2 步取一帧，10 fps = 实时）；列依次为 wide context、<i>side</i>（hole axis 水平，"
      "tip 从左边进入）、<i>top</i>、<i>head-on</i>（相机在 ring 后面沿 hole axis 往回看，tip 朝相机而来）。红框 = needle–ring contact。"
      "叠加文字：d = tip 到 entry face 的距离（mm；−10 = 远端面，−20 = strict success），u / v = ring frame 中 tip 相对 hole axis 的偏移，tilt = needle 轴与 hole axis 的夹角。</p>")
    A("<table><tr><th>seed</th><th>split</th><th>类别</th><th>policy 结果</th><th>entry（policy）</th><th>entry（expert）</th><th>为什么选它</th><th>文件</th></tr>")
    for e in ex:
        A(f"<tr><td><a href='#s{e['seed']}'>{e['seed']}</a></td><td>{SPLIT_ZH[e['split']]}</td><td>{CAT_ZH[e['cat']]}</td>"
          f"<td>{e['stage']}，{e['steps']} 步，{e['nc']} 步 contact；expert {'在第 ' + str(e['e_steps']) + ' 步成功' if e['e_ok'] else '失败'}</td>"
          f"<td>{html.escape(e['ent'])}</td><td>{html.escape(e['ent_e'])}</td><td>{html.escape(WHY_ZH[e['seed']])}</td>"
          f"<td><a href='{REL_RUNS}/{e['seed']}/{e['seed']}.mp4'>mp4</a> · <a href='{REL_RUNS}/{e['seed']}/{e['seed']}_strip.png'>帧条</a> · <a href='figs/ex_{e['seed']}.png'>曲线图</a></td></tr>")
    A("</table>")
    for e in ex:
        A(f"<div class='ex' id='s{e['seed']}'><h3>{e['seed']} <span class='tag'>{CAT_ZH[e['cat']]}</span> <span class='tag'>{SPLIT_ZH[e['split']]} init</span></h3>")
        A(f"<p>{html.escape(WHY_ZH[e['seed']])}<br><small>Policy：{e['stage']}，{e['steps']} 步，{e['nc']} 步 ring contact，ring 最多移动 {e['disp']:.0f} mm。"
          f"同一 start state 下 expert：{'第 ' + str(e['e_steps']) + ' 步成功' if e['e_ok'] else '失败'}。</small></p>")
        A(f"<video controls preload='none' width='1180' src='{REL_RUNS}/{e['seed']}/{e['seed']}.mp4'></video>")
        A(f"<p><a href='{REL_RUNS}/{e['seed']}/{e['seed']}_strip.png'><img src='{REL_RUNS}/{e['seed']}/{e['seed']}_strip.png' loading='lazy' alt='frame strip {e['seed']}'></a><br>"
          f"<small>帧条：每个 run 取 6 帧，从第一次进入 entry face 6 cm 范围内到结束；行依次为 side / top / head-on，上半部分是 policy，下半部分是 expert。</small></p>")
        A(f"<p><a href='figs/ex_{e['seed']}.png'><img src='figs/ex_{e['seed']}.png' loading='lazy' alt='time series {e['seed']}'></a></p></div>")

    A("<h2>4. 100 个 held-out test init 的总览</h2>")
    for fn, cap in (("ov_entry", "ε = 0 处的 entry-plane 穿越 (u, v)，policy（成功 / contact 失败，按 approach side 区分）vs expert；方框 = ±3 mm clearance。偏离孔轴超过 30 mm 的不算穿越（E09 window）。"),
                    ("ov_funnel", "入口面前各平面处（approach side 上的第一次向内穿越，200 mm window）的 offset 与 tilt：看 policy 和 expert 在哪里分开。"),
                    ("ov_init", "成败 vs start-state 随机化。灰色刻度：100 条训练 demo；黑色方块：test init 每个 tercile 的成功率（Wilson 95 %）；圆点：每个 test init。"),
                    ("ov_nn", "成败 vs 到最近训练 start state 的标准化距离（相同 approach side）：全部特征（同 tables.md）；仅 ring pose；仅 in-hand。"),
                    ("ov_bias", "Entry-plane bias：按 side 的直方图、vs ring yaw、world frame、放大图、expert。"),
                    ("ov_ring", "Ring 位移与 contact 统计：policy 会推动 tripod，expert（几乎）不会。")):
        A(f"<h3>{fn}</h3><p><a href='figs/{fn}.png'><img src='figs/{fn}.png' loading='lazy' alt='{fn}'></a><br><small>{cap}</small></p>")
    A("<h2>5. 训练统计</h2>")
    A(f"<div class='box'>demo_c3：254 个 epoch × 约 137 个 batch（batch 64，约 34.8 k steps，100 条 demo 共 8750 帧），AdamW lr 1e-4（cosine，1000 warmup），EMA 0.9999（eval 用 EMA），chunk 16 / action horizon 8，使用 temporal ensembling，"
      f"DDIM 训练 100 步 / 推理 10 步，seed 10000，wall time 4142 s。日志里只记录了每个 epoch 的平均 train loss 和 epoch 耗时（没有 validation loss、EMA 或 LR 轨迹、gradient norm；训练期间的 rollout 已关闭）。"
      f"Epoch 0 / 10 / 50 / 100 / 200 / 253 的 loss："
      f"{tr['loss_c3']['0']:.3f} / {tr['loss_c3']['10']:.3f} / {tr['loss_c3']['50']:.4f} / {tr['loss_c3']['100']:.4f} / {tr['loss_c3']['200']:.4f} / {tr['loss_c3']['253']:.4f}。"
      f"1 mm 的 run（demo_c1）目前记录了 {tr['c1_epochs_so_far']} 个 epoch（epoch {tr['c1_last'][0]} 时 loss {tr['c1_last'][1]:.4f}，demo_c3 在 epoch 30 为 {tr['c3_loss_at_30']:.4f}；只读，归 Step 0 session 所有）。</div>")
    for fn, cap in (("tr_loss", "Train loss、epoch 耗时、config 推出的 schedule（示意）、GPU 监控。"),
                    ("tr_gap", "训练 vs held-out 成功率（左），以及训练 / held-out init 上 entry-plane error 的 CDF（右）。")):
        A(f"<h3>{fn}</h3><p><a href='figs/{fn}.png'><img src='figs/{fn}.png' loading='lazy' alt='{fn}'></a><br><small>{cap}</small></p>")
    A("<h2>6. 方法与注意事项</h2><div class='box'><ul>"
      "<li><b>重放。</b>每个 rollout 用 <code>postgrasp.reset_to</code> 从 <code>states/{test,demo}.npz</code> 和记录的 actions 重建；重放的 tip 与记录的 tip 一致到 0.0 mm（在 200003 上检查了 60 步），"
      "所以渲染出的就是被记录的原轨迹。渲染为 CPU（MUJOCO_GL=glx，llvmpipe），3 个 worker，未用 GPU。</li>"
      "<li><b>Ring frame。</b>Offset 使用记录的 ring frame R = [a, u, v]（a = hole axis，v = 竖直方向的面内轴）；距离 d 沿 approach side 从 entry face 量起，approach side 取自保存的 start state，所以 side −1 的 rollout 起始 d 约为 +100…400 或 −100…−300 mm（取决于 needle 起点）；−10 是远端面。</li>"
      "<li><b>统计。</b>所有计数都基于 100 个 test init（seed 200000–200099）；区间为 Wilson 95 %；tercile 按 test init 划分；最近 demo 距离使用 100 条训练 demo 的 start state。n = 100，只有 22 个成功，所以 tercile 间的比较较弱（CI 约 ±0.15）。</li>"
      "<li><b>没做的事。</b>没有新的训练或评估，没有 1 mm 的结果（仍在训练），没有写入 <code>REPORT.md</code>、<code>PLAN.md</code> 或 <code>tables.md</code>。</li>"
      "<li>大文件：<code>runs/E14_relpose_sensitivity/viz/&lt;seed&gt;/</code>（gitignored）。图：<code>experiments/E14_relpose_sensitivity/viz/figs/</code>。数值：<code>overview_stats.json</code>、<code>training_stats.json</code>、<code>test_rows.json</code>（逐个 test init 的表）。</li>"
      "</ul></div></main></body></html>")
    open(os.path.join(HERE, "index_zh.html"), "w", encoding="utf-8").write("\n".join(h))
    print("index_zh written", len("\n".join(h)))


if __name__ == "__main__":
    main()
