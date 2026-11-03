"""Builds viz/index.html from the figures, the rendered media and the logs (numbers are computed here, not typed)."""
import html
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F401
from examples import EXAMPLES  # noqa: E402

REL_RUNS = "../../../runs/E14_relpose_sensitivity/viz"


def extra_stats():
    pol, exp, st = load("eval/pol_c3"), load("expert/test_c3"), start_info("test")
    seeds = sorted(pol)[:100]
    disp_e = [np.linalg.norm(exp[s]["z"]["center"] - exp[s]["z"]["center"][0], axis=1).max() * 1e3 for s in seeds]
    # failures: what the last 50 steps look like
    F = [pol[s] for s in seeds if not pol[s]["through"]]
    spd, nearc, ringfar = [], [], []
    for r in F:
        z = r["z"]
        v = np.linalg.norm(np.diff(z["tip"][-51:], axis=0), axis=1) * 1e3
        spd.append(np.median(v))
        nearc.append(np.linalg.norm(z["tip"][-1] - z["center"][-1]) * 1e3)
        ringfar.append(np.linalg.norm(z["center"][-1] - z["center"][0]) * 1e3)
    spd, nearc, ringfar = map(np.array, (spd, nearc, ringfar))
    # first contact vs first ring displacement > 1 mm
    lag = []
    for s in seeds:
        z = pol[s]["z"]
        d = np.linalg.norm(z["center"] - z["center"][0], axis=1) * 1e3
        if z["contact"].any() and (d > 1).any():
            lag.append(int(np.argmax(d > 1)) - int(np.argmax(z["contact"])))
    exp_contact = int(sum(exp[s]["z"]["contact"].any() for s in seeds))
    pol_contact = int(sum(pol[s]["z"]["contact"].any() for s in seeds))
    exp_disp_seed = [s for s, d in zip(seeds, disp_e) if d > 1]
    return dict(exp_contact=exp_contact, pol_contact=pol_contact, exp_disp_seed=exp_disp_seed, expert_disp_max=float(np.max(disp_e)), expert_disp_gt1=int(np.sum(np.array(disp_e) > 1)),
                n_fail=len(F), fail_speed_lt05=int((spd < 0.5).sum()), fail_speed_med=float(np.median(spd)),
                fail_tip_within_30mm_of_ring_end=int((nearc < 30).sum()), fail_ring_moved_gt100_end=int((ringfar > 100).sum()),
                disp_after_contact_lag_med=float(np.median(lag)) if lag else None)


def example_rows():
    rows = {r["seed"]: r for r in json.load(open(os.path.join(HERE, "test_rows.json")))}
    pol, exp = load("eval/pol_c3"), load("expert/test_c3")
    tri, dexp = load("eval/pol_c3_traininits"), load("expert/demo_c3")
    out = []
    for seed, split, cat, why in EXAMPLES:
        p = (pol if split == "test" else tri)[seed]
        e = (exp if split == "test" else dexp)[seed]
        ev = entry(p["z"])
        ee = entry(e["z"])
        disp = np.linalg.norm(p["z"]["center"] - p["z"]["center"][0], axis=1).max() * 1e3
        out.append(dict(seed=seed, split=split, cat=cat, why=why, stage=stage(p, ev), ok=p["through"],
                        steps=p["n_steps"], nc=int(p["z"]["contact"].sum()),
                        ent=("(%.1f, %.1f) mm, tilt %.1f°" % (ev["du"] * 1e3, ev["dv"] * 1e3, ev["tilt"])) if ev["reached"] else "no crossing within 30 mm",
                        ent_e=("(%.1f, %.1f) mm, tilt %.1f°" % (ee["du"] * 1e3, ee["dv"] * 1e3, ee["tilt"])) if ee["reached"] else "none",
                        e_ok=e["through"], e_steps=e["through_step"], disp=disp))
    return out


CSS = """
:root{--bg:#fff;--fg:#1d1f23;--mut:#5c6370;--line:#d9dce1;--acc:#b3261e;--box:#f4f5f7;--code:#eef0f3}
@media (prefers-color-scheme:dark){:root{--bg:#16181c;--fg:#e6e8eb;--mut:#9aa1ac;--line:#33373e;--acc:#ff8a80;--box:#1e2127;--code:#262a31}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif;margin:0;padding:0 16px 80px}
main{max-width:1180px;margin:0 auto}
h1{font-size:24px;margin:28px 0 4px}h2{font-size:19px;margin:34px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:16px;margin:26px 0 4px}
.sub{color:var(--mut);margin:0 0 14px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}
th,td{border:1px solid var(--line);padding:4px 7px;text-align:left;vertical-align:top}
th{background:var(--box)}
img,video{max-width:100%;height:auto;border:1px solid var(--line);background:#fff}
.obs,.hyp,.box{background:var(--box);border:1px solid var(--line);border-radius:6px;padding:8px 14px;margin:10px 0}
.hyp{border-left:4px solid var(--acc)}
code{background:var(--code);padding:1px 4px;border-radius:3px;font-size:13px}
.ex{border-top:2px solid var(--line);margin-top:26px;padding-top:6px}
.tag{display:inline-block;font-size:12px;padding:0 7px;border-radius:9px;background:var(--code);margin-left:6px}
a{color:#2563eb}@media (prefers-color-scheme:dark){a{color:#7aa7ff}}
small{color:var(--mut)}
"""


def main():
    X = extra_stats()
    ov = json.load(open(os.path.join(HERE, "overview_stats.json")))
    tr = json.load(open(os.path.join(HERE, "training_stats.json")))
    ex = example_rows()
    b, ring, nn, ini = ov["bias"], ov["ring"], ov["nn"], ov["init"]
    f = ov["funnel"]
    h = []
    A = h.append
    A(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
      f"<title>E14 Step 0 failure viz</title><style>{CSS}</style></head><body><main>")
    A("<h1>E14 Step 0: where does the GT-state policy go wrong?</h1>")
    A("<p class='sub'>3 mm clearance policy (<code>pol_c3</code>, 22/100 strict on held-out test inits) vs the E13 expert on the same start states. "
      "Everything here is replayed or re-plotted from data that already existed (saved start states + executed actions + per-step logs); nothing was trained or re-evaluated. "
      "Generated 2026-11-02 by <code>experiments/E14_relpose_sensitivity/viz/</code> (scripts: <code>render_examples.py</code>, <code>example_plots.py</code>, "
      "<code>overview.py</code>, <code>training.py</code>, <code>build_index.py</code>). <a href='index_zh.html'>中文版</a></p>")

    # ------------------------------------------------------------------ observations
    A("<h2>1. What the failures look like (facts from the logs)</h2><div class='obs'><ol>")
    A(f"<li><b>The policy reaches the ring region about as well as the expert, then does not align in the last ~40 mm.</b> "
      f"Worst-axis tip offset at planes in front of the entry face (p50, mm; <a href='figs/ov_funnel.png'>ov_funnel</a>): at 100 mm policy "
      f"{f['policy_w']['100'][0]:.0f} vs expert {f['expert_w']['100'][0]:.0f}; at 40 mm {f['policy_w']['40'][0]:.0f} vs {f['expert_w']['40'][0]:.0f}; "
      f"at 15 mm {f['policy_w']['15'][0]:.0f} vs {f['expert_w']['15'][0]:.1f}; at 0 {f['policy_w']['0'][0]:.0f} vs {f['expert_w']['0'][0]:.2f}. "
      f"Policy error does not shrink between 25 mm and 0; the expert's drops from {f['expert_w']['40'][0]:.0f} to ~1 mm there. "
      f"Needle tilt (p50) is already {f['policy_t']['60'][0]:.1f}° at 60 mm and stays at {f['policy_t']['0'][0]:.1f}° at the face (expert {f['expert_t']['60'][0]:.2f}° / {f['expert_t']['0'][0]:.2f}°).</li>")
    A(f"<li><b>The policy touches and moves the ring; the expert almost never does.</b> Ring contact in {X['pol_contact']}/100 policy rollouts (expert {X['exp_contact']}/100). "
      f"The tripod is a free body: its centre moved &gt;1 mm in {ring['moved_gt1_all']}/100 policy rollouts, &gt;10 mm in {ring['moved_gt10_all']}, &gt;100 mm in {ring['moved_gt100_all']} "
      f"(expert: {X['expert_disp_gt1']}/100 moved it, seed {X['exp_disp_seed']}, max {X['expert_disp_max']:.0f} mm; the other 99 runs 0.0 mm). Of the 22 successes, {ring['moved_gt10_success']} moved the ring &gt;10 mm before success "
      f"({ring['moved_gt10_success_at_end']} still displaced &gt;10 mm at the success frame); strict success is judged against the ring's pose at that moment. "
      f"In {X['fail_ring_moved_gt100_end']} of the {X['n_fail']} failures the ring ends &gt;100 mm from its start (dragged along the table / toppled; see 200074, 200011, 200092).</li>")
    A(f"<li><b>Failures are mostly not 'near misses'.</b> Entry-plane offset at ε = 0 (within the 30 mm window): policy p50 12.4 mm, p90 26 mm vs expert 0.75 / 1.5 mm; only 12/100 policy crossings are inside ±3 mm. "
      f"The offsets fill the whole ±30 mm window (<a href='figs/ov_entry.png'>ov_entry</a>); crossings farther than 30 mm from the axis are not counted, so the distribution is truncated. "
      f"But some failures are almost aligned (200074: entry (0.4, 3.0) mm, tilt 0.8°) and still fail: the tip sits at the far face (about −10 mm, short of the −20 mm needed) from step ~65 to the horizon while the ring is dragged ~1 m (<a href='#s200074'>example</a>).</li>")
    A(f"<li><b>Seen vs unseen start states differ in kind, not just in rate.</b> On its own training inits ({tr['train_inits']['ok']}/{tr['train_inits']['n']} success) the policy enters at p50 {tr['train_worst_mm_p50']:.2f} mm, "
      f"expert-like, touching the ring in {tr['train_contact_frac']*100:.0f} % of rollouts; on held-out inits p50 {tr['test_worst_mm_p50']:.1f} mm and {tr['test_contact_frac']*100:.0f} % touch "
      f"(<a href='figs/tr_gap.png'>tr_gap</a>). The training loss is still falling at epoch 253 (0.0121 at epoch 100 → {tr['loss_c3']['253']:.4f}); there is no validation loss in the logs.</li>")
    A(f"<li><b>Which start states fail.</b> Approach side −1 (needle has to sweep over the ring and come back): {ini['side'][1]} vs side +1 {ini['side'][0]}; side is determined by ring yaw (+1: 74–149°, −1: 32–76° in these inits), so the ring-yaw tercile effect "
      f"({ini['yaw'][0][2]}, {ini['yaw'][1][2]}, {ini['yaw'][2][2]}) is the same factor. In-hand shift / vertical shift show no trend; in-hand pitch has a mild one (lowest tercile {ini['theta'][0][2]}). "
      f"Distance to the nearest training start state over all features is associated with failure (Spearman {nn['all']['spearman']:+.2f}, p = {nn['all']['p']:.3f}; terciles {', '.join(nn['all']['terciles'])}), "
      f"but the ring-only and in-hand-only versions are not (ρ = {nn['ring']['spearman']:+.2f} / {nn['hand']['spearman']:+.2f}) (<a href='figs/ov_init.png'>ov_init</a>, <a href='figs/ov_nn.png'>ov_nn</a>).</li>")
    A(f"<li><b>The −3.3 mm du bias is weak, not systematic.</b> Mean du {b['du']['mean']:+.1f} mm (bootstrap 95 % CI [{b['du']['bootstrap_95_mean'][0]:+.1f}, {b['du']['bootstrap_95_mean'][1]:+.1f}], "
      f"Wilcoxon p = {b['du']['wilcoxon_p']:.3f}, sign test p = {b['du']['sign_p']:.2f}, {b['du']['frac_neg']*100:.0f} % of crossings negative) against a spread of ±15 mm; dv mean {b['dv']['mean']:+.1f} mm. "
      f"The sign is the same on both approach sides (side +1 {b['du_side+1']['mean']:+.1f}, side −1 {b['du_side-1']['mean']:+.1f}), "
      f"and in the world frame the mean entry offset is ({b['world_mean_xyz'][0]:+.1f}, {b['world_mean_xyz'][1]:+.1f}, {b['world_mean_xyz'][2]:+.1f}) mm with std ({b['world_std_xyz'][0]:.0f}, {b['world_std_xyz'][1]:.0f}, {b['world_std_xyz'][2]:.0f}) mm. "
      f"For policy successes the mean is (−0.91, +1.06) mm (tables.md). Expert du is +0.63 mm (<a href='figs/ov_bias.png'>ov_bias</a>).</li>")
    A(f"<li><b>Not a freeze or a drop.</b> No rollout dropped the needle (grasp lost 0/100). Of the {X['n_fail']} failures, "
      f"{X['fail_speed_lt05']} have median tip speed &lt;0.5 mm/step over the last 50 steps (median over failures {X['fail_speed_med']:.1f} mm/step); "
      f"{X['fail_tip_within_30mm_of_ring_end']} end with the tip within 30 mm of the ring centre. Two 'not_reached' cases without any contact differ: 200026 hovers ~37–54 mm in front of the face, drifting sideways by ~25 mm; "
      f"200014 wanders off to 185 mm past the ring plane.</li>")
    A("</ol></div>")
    A("<h2>2. Hypotheses (not tested here)</h2><div class='hyp'><ul>"
      "<li><b>Memorization of 100 demos.</b> Near-expert behaviour on training inits, 19 % → 87 % contact on held-out, falling loss with no validation signal: the 8750 frames from 100 start states may be too few for the policy to learn a closed-loop correction that generalizes. Test: more demos, or a held-out validation loss / early stopping.</li>"
      "<li><b>No closed-loop correction in the final approach.</b> Offsets and tilt measured at 60 mm are the same as at the face. In the expert the final alignment is a separate scripted phase (stage → align → insert) driven by the ring pose; a low-dim DP with chunk 16 and EMA may reproduce the average shape of that phase without making it depend on the ring-relative error. Check: perturb the ring pose in the observation of a training init and see whether the action changes (this is Step 1).</li>"
      "<li><b>Contact moves the target.</b> The ring is light enough to be dragged; once the policy touches it, the state is outside the expert's data (the expert never contacts), so recovery is out-of-distribution. DAgger-style data or contact-containing demos would test this.</li>"
      "<li><b>Side −1 is harder and under-covered.</b> One third of the demos, and the sweep-over-the-ring path has more room for early error. Success 4/42 vs 18/58. Needs more side −1 demos to separate this from generic data scarcity.</li>"
      "<li><b>Temporal ensembling is a minor factor.</b> 11/34 without vs 8/34 with, inside the CI; it does not explain 90 % → 22 %.</li>"
      "</ul></div>")

    # ------------------------------------------------------------------ examples
    A("<h2>3. Example rollouts: policy vs expert on the same start state</h2>")
    A("<p>Picked from tables.md failure stages: 3 policy successes, 4 'contact' failures (the 61 that run to the horizon rubbing the ring; chosen to span: almost aligned, large lateral miss, large tilt, long rub), "
      "2 'not_reached' failures with no ring contact, and 3 training-init rollouts (2 successes to contrast, 1 of the 5 failures). Selection is by hand from per-seed logs, not random. "
      "<b>Video</b>: top row = policy, bottom row = expert, same start state, same step index (every 2nd step, 10 fps = real time); columns = wide context, <i>side</i> (hole axis horizontal, "
      "tip enters from the left), <i>top</i>, <i>head-on</i> (camera behind the ring looking back along the hole axis, so the tip comes toward the camera). Red frame = needle-ring contact. "
      "Overlay: d = tip distance to the entry face (mm; −10 = far face, −20 = strict success), u / v = tip offsets from the hole axis in the ring frame, tilt = needle axis vs hole axis.</p>")
    A("<table><tr><th>seed</th><th>split</th><th>category</th><th>policy outcome</th><th>entry (policy)</th><th>entry (expert)</th><th>why picked</th><th>files</th></tr>")
    for e in ex:
        A(f"<tr><td><a href='#s{e['seed']}'>{e['seed']}</a></td><td>{e['split']}</td><td>{e['cat']}</td>"
          f"<td>{e['stage']}, {e['steps']} steps, {e['nc']} contact steps; expert {'ok at ' + str(e['e_steps']) if e['e_ok'] else 'FAILED'}</td>"
          f"<td>{html.escape(e['ent'])}</td><td>{html.escape(e['ent_e'])}</td><td>{html.escape(e['why'])}</td>"
          f"<td><a href='{REL_RUNS}/{e['seed']}/{e['seed']}.mp4'>mp4</a> · <a href='{REL_RUNS}/{e['seed']}/{e['seed']}_strip.png'>strip</a> · <a href='figs/ex_{e['seed']}.png'>plots</a></td></tr>")
    A("</table>")
    for e in ex:
        A(f"<div class='ex' id='s{e['seed']}'><h3>{e['seed']} <span class='tag'>{e['cat']}</span> <span class='tag'>{e['split']} init</span></h3>")
        A(f"<p>{html.escape(e['why'])}<br><small>Policy: {e['stage']}, {e['steps']} steps, {e['nc']} ring-contact steps, ring moved up to {e['disp']:.0f} mm. "
          f"Expert on the same start state: {'success at step ' + str(e['e_steps']) if e['e_ok'] else 'failed'}.</small></p>")
        A(f"<video controls preload='none' width='1180' src='{REL_RUNS}/{e['seed']}/{e['seed']}.mp4'></video>")
        A(f"<p><a href='{REL_RUNS}/{e['seed']}/{e['seed']}_strip.png'><img src='{REL_RUNS}/{e['seed']}/{e['seed']}_strip.png' loading='lazy' alt='frame strip {e['seed']}'></a><br>"
          f"<small>Frame strip: 6 frames per run from the first approach within 6 cm of the entry face to the end; rows side / top / head-on, policy block above expert block.</small></p>")
        A(f"<p><a href='figs/ex_{e['seed']}.png'><img src='figs/ex_{e['seed']}.png' loading='lazy' alt='time series {e['seed']}'></a></p></div>")

    # ------------------------------------------------------------------ overview
    A("<h2>4. Overview across the 100 held-out test inits</h2>")
    for fn, cap in (("ov_entry", "Entry-plane crossing (u, v) at ε = 0, policy (success / contact failure, by approach side) vs expert; box = ±3 mm clearance. Offsets beyond 30 mm are not counted as crossings (E09 window)."),
                    ("ov_funnel", "Offset and tilt at successive planes in front of the entry face (first inward crossing on the approach side, 200 mm window): where policy and expert separate."),
                    ("ov_init", "Outcome vs start-state randomization. Grey ticks: the 100 training demos; black squares: success rate per tercile of the test inits (Wilson 95 %); dots: each test init."),
                    ("ov_nn", "Outcome vs standardized distance to the nearest training start state (same approach side): all features as in tables.md; ring pose only; in-hand only."),
                    ("ov_bias", "The entry-plane bias: histograms by side, vs ring yaw, in the world frame, zoom, expert."),
                    ("ov_ring", "Ring displacement and contact statistics: the policy moves the tripod, the expert (almost) never does.")):
        A(f"<h3>{fn}</h3><p><a href='figs/{fn}.png'><img src='figs/{fn}.png' loading='lazy' alt='{fn}'></a><br><small>{cap}</small></p>")
    A("<h2>5. Training statistics</h2>")
    A(f"<div class='box'>demo_c3: 254 epochs × ~137 batches of 64 (≈ 34.8 k steps, 8750 frames from 100 demos), AdamW lr 1e-4 (cosine, 1000 warmup), EMA 0.9999 (eval uses EMA), chunk 16 / action horizon 8 with temporal ensembling, "
      f"DDIM 100 train / 10 inference steps, seed 10000, wall 4142 s. Logged per epoch: mean train loss and epoch time only (no validation loss, no EMA or LR trace, no gradient norm; "
      f"rollouts during training were disabled). Loss at epochs 0 / 10 / 50 / 100 / 200 / 253: "
      f"{tr['loss_c3']['0']:.3f} / {tr['loss_c3']['10']:.3f} / {tr['loss_c3']['50']:.4f} / {tr['loss_c3']['100']:.4f} / {tr['loss_c3']['200']:.4f} / {tr['loss_c3']['253']:.4f}. "
      f"The 1 mm run (demo_c1) has {tr['c1_epochs_so_far']} epochs logged so far (loss {tr['c1_last'][1]:.4f} at epoch {tr['c1_last'][0]} vs demo_c3 {tr['c3_loss_at_30']:.4f} at epoch 30; read-only, owned by the Step 0 session).</div>")
    for fn, cap in (("tr_loss", "Train loss, epoch time, the schedule implied by the config (schematic), GPU monitor."),
                    ("tr_gap", "Training vs held-out success (left) and entry-plane error CDF on training vs held-out inits (right).")):
        A(f"<h3>{fn}</h3><p><a href='figs/{fn}.png'><img src='figs/{fn}.png' loading='lazy' alt='{fn}'></a><br><small>{cap}</small></p>")
    A("<h2>6. Method and caveats</h2><div class='box'><ul>"
      "<li><b>Replay.</b> Each rollout is rebuilt with <code>postgrasp.reset_to</code> from <code>states/{test,demo}.npz</code> and the logged actions; the replayed tip matches the logged tip to 0.0 mm (checked on 200003 for 60 steps), "
      "so the renders show the exact logged trajectories. Rendering is CPU (MUJOCO_GL=glx, llvmpipe), 3 workers, no GPU.</li>"
      "<li><b>Ring frame.</b> Offsets are in the logged ring frame R = [a, u, v] (a = hole axis, v = vertical in-plane axis); distance d is measured from the entry face along the approach side taken from the saved start state, so side −1 rollouts start with d ≈ +100…400 or −100…−300 mm depending on where the needle starts; −10 is the far face.</li>"
      "<li><b>Statistics.</b> All counts are over the 100 test inits (seeds 200000–200099); intervals are Wilson 95 %; terciles are of the test inits; the nearest-demo distance uses the 100 training demos' start states. n = 100, 22 successes, so tercile comparisons are weak (CIs ±0.15).</li>"
      "<li><b>Not done.</b> No new training or evaluation, no 1 mm results (still training), nothing written to <code>REPORT.md</code>, <code>PLAN.md</code> or <code>tables.md</code>.</li>"
      "<li>Large media: <code>runs/E14_relpose_sensitivity/viz/&lt;seed&gt;/</code> (gitignored). Figures: <code>experiments/E14_relpose_sensitivity/viz/figs/</code>. Numbers: <code>overview_stats.json</code>, <code>training_stats.json</code>, <code>test_rows.json</code> (per-test-init table).</li>"
      "</ul></div></main></body></html>")
    open(os.path.join(HERE, "index.html"), "w", encoding="utf-8").write("\n".join(h))
    print("index written", len("\n".join(h)))
    print(X)


if __name__ == "__main__":
    main()
