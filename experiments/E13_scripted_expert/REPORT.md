# E13 · Scripted expert + precision sweep, Threading D1 (no learning, CPU)

2026-10-22 · code `experiments/E13_scripted_expert/` (`expert.py`, `run.py`, `run.sh`, `sweep.sh`, `analyze.py`, `probe.py`) · tables [tables.md](tables.md) · figures `figs/offset_sweep.png`, `figs/clearance_sweep.png` · rollouts in `runs/E13_scripted_expert/<setting>/` (98 MB)

**Type: frozen.**

## 0. Verdict

1. **A privileged-state scripted expert solves Threading D1 in 291/300 init states (0.970, Wilson 95 % [0.944, 0.984]).** The lax MimicGen check and the strict threaded-through check agree on every rollout. Median 164 steps, all within E11's 300-step horizon.
   - Its pre-contact alignment is sub-millimetre: at the ring face (ε = 0), worst-axis offset p50 0.71 mm, p90 1.20 mm. 99 % land inside the 3 mm box, 82 % inside 1 mm.
   - Needle slip in its grasp is small: p50 1.9 mm, against 8.8 mm in the demos (E09).
2. **Straight insertion tolerates a lateral error up to about the 3 mm clearance, and almost nothing beyond it.** The offset is injected at the pre-contact pose and held during insertion. Counted over the inits the unperturbed expert solves:
   - Horizontal (u): success ≥ 0.97 up to 2.5 mm; 0.44–0.96 at 3 mm; ≤ 0.06 from 5 mm. ±u differ by the expert's own +0.55 mm u bias. In realized offset the cliff sits at ≈ 3–3.5 mm for both signs.
   - Downward (−v): 0.99 at 2.5 mm, 0.87 at 3 mm, 0.20 at 3.5 mm, 0.03 at 4 mm.
   - **Upward (+v) is forgiven up to 12 mm (0.99).** The tip lands on the top bar, the needle pitches down about the pinch axis of the grasp (tilt 3 → 20°), and the shaft slides into the opening. Lax success drops (43/100 at 12 mm) because the tilted needle's centre stays > 12 mm from the ring centre; strict success does not.
3. **With the hole shrunk, the expert keeps working down to about its own alignment error.** Clearance per side vs strict success on the solved inits:
   - 3 / 2 / 1.5 / 1 mm → 1.00 / 0.99 / 0.99 / 0.98;
   - 0.5 mm → 0.92; 0.25 mm → 0.76; 0.1 mm → 0.49.

   Below 1 mm, ring contact before success rises from 2–4 % to 36–98 %.
4. **Threading at default geometry is a ~3 mm task for a policy that inserts straight.** It becomes a sub-millimetre task only with a shrunk hole.
   - The MimicGen demos are mostly outside that envelope before contact: 31 % inside 3 mm at the face (E09). They succeed by landing on the face and sliding in. In this sweep, straight insertion holding a ≥ 5 mm horizontal or downward error essentially never succeeds.
   - So the demos teach a contact-sliding correction, not pre-contact precision.
   - **The task is precision-sensitive, but the 100-demo dataset does not demonstrate the precision.**

## 1. Setup

- **Env:** `Threading_D1` (mimicgen) built directly, Panda + PandaGripper, OSC_POSE delta controller (repo default; ±5 cm / ±0.5 rad per step), 20 Hz, `has_offscreen_renderer=False`, `use_camera_obs=False`, `hard_reset=False`.
- **Episode:** `reset()`, then `set_state_from_flattened(threading_d1.init[i])`, then 5 zero-action steps, as in `MimicGenWrapper.reset`. Seed `10000+i` before reset, as in E11.
  - The seed matters: robosuite's reset adds joint-init noise that `set_state` does not overwrite. It sets the OSC null-space posture and the wrist joint at the start. The expert had to be made robust to it (§2).
  - Horizon 400. The episode does not stop at the first lax success, so both criteria are measured on the same run; `*_300` repeats the counts within 300 steps (identical everywhere).
- **Geometry** (`ring_tripod.py`, `needle.py`):
  - opening 16 × 16 mm (4 × 4 missing 4 mm blocks), 10 mm deep, outer 24 mm;
  - needle 10 × 10 mm section, 120 mm long; handle a 40 mm cube;
  - clearance 3 mm per side. A 45° roll still fits (half-diagonal 7.07 < 8 mm).
- **Criteria:**
  - **lax:** `_check_success`, needle-geom centre within `ring_size[1]` = 12 mm of the ring centre (`threading.py:456-474`).
  - **strict (threaded through):** at some step the needle axis crosses the ring mid-plane between the tip and the handle end of the shaft, inside the current opening (|du|, |dv| < hole half-width), and the tip is ≥ 10 mm beyond the far face (`run.py:through_now`).
- **Entry plane:** `lodsampling.entry_plane.entry_crossing`, E09 settings (window 30 mm, dt 0.05, ε = 0 and −2 mm). One change:
  - E09 searches only the side the tip starts on (`sides=None`). The expert approaches from the robot-facing side, which is often not that side.
  - So the expert's approach side is passed explicitly. With `sides=None`, only 180/300 crossings are found.

## 2. The expert (`expert.py`)

Each step it reads the true needle pose (geom `needle_obj_needle`) and the ring frame (`threading_state`). It maps a desired needle pose to a desired grip-site pose through the *current* gripper→needle transform, so any slip is corrected. Gains: position step ×3, rotation ×2 of the error (the OSC tracks about ¼ of a commanded delta per step), clipped to 15 mm / 0.15 rad per step.

Phases:
1. **pre:** above the handle centre, fingers closing across the needle axis.
2. **descend:** to the handle centre.
3. **close:** 12 steps.
4. **lift:** to ring height + 6 cm.
5. **stage:** needle axis along the ring axis, tip 10 cm out and 6 cm up.
6. **align:** tip 20 mm outside the opening face, on axis (+ injected offset). Converges to 0.5 mm / 0.5°, max 80 steps.
7. **insert:** 4 mm/step along the axis to 70 mm past the ring centre, lateral target held.

Design choices that mattered (found on init states 0–99):
- **Approach side:** the side facing the robot base. Approaching from the needle's side fails when the ring axis points away from the robot: reach limit, 3/16 stuck without contact.
- **Grasp yaw:** of the two finger directions, take the one that keeps wrist joint q7 closest to the middle of its range, both at the grasp and after the needle has turned onto the ring axis. Without this, q7 hits its 2.9 rad limit in some seeded starts.
- **Grasp frame:** fixed at the first step, so it cannot flip between two near-equal options.

Remaining failures (9/300):
- 6 reach/carry: the tip never reaches the opening, no ring contact;
- 2 missed grasps (pre-grasp pose not reached in time);
- 1 contact without threading.

Inits 62 and 76 fail in every setting, so the sweeps also report rates over the 98 solved inits of 0–99.

## 3. Results

### Unperturbed expert, 300 init states

| criterion | success | Wilson 95 % CI | first success step p10/p50/p90 |
|---|---|---|---|
| lax | 291/300 = 0.970 | [0.944, 0.984] | 141 / 164 / 193 |
| strict | 291/300 = 0.970 | [0.944, 0.984] | 133 / 156 / 185 |

Entry plane (all 300 in the denominator):

| plane | reach | inside 3 / 1 / 0.5 mm | worst-axis mm p10/p50/p90 | bias (du, dv) mm | tilt ° p50/p90 |
|---|---|---|---|---|---|
| ε = 0 | 293/300 | 0.99 / 0.82 / 0.25 | 0.36 / 0.71 / 1.20 | (+0.55, −0.06) | 0.12 / 0.28 |
| ε = −2 mm | 291/300 | 1.00 / 0.84 / 0.30 | 0.32 / 0.68 / 1.12 | (+0.51, −0.04) | 0.12 / 0.25 |
| demos (E09, 1000), ε = 0 / −2 mm | 1.00 | 0.31 / 0.01 · 0.73 / 0.02 | p50 3.8 · 2.4 (p90 20.9 · 19.5) | – | 6.1 / 5.6 |

- Slip after lift (E09 definition, lift → ε = +1 mm crossing, n = 298): drift p50 1.86 mm, p90 3.91 mm; axis rotation p50 0.6°; 2 % > 10 mm. Demos: 8.8 / 26 mm, 42 % > 10 mm.
- Only 1 % of expert successes touch the ring before success.
- The +0.55 mm u bias is a tracking lag along the horizontal in-plane axis; align converges to 0.5 mm, and the tip keeps some of that lag into insertion.

### Lateral offset sweep (init states 0–99, strict; full table with lax in [tables.md](tables.md))

Success over the 98 solved inits:

| offset mm | +u | −u | +v (up) | −v (down) |
|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1 | 0.99 | 0.99 | 1.00 | 1.00 |
| 2 | 0.98 | 0.98 | 1.00 | 1.00 |
| 2.5 | 0.98 | 0.97 | 1.00 | 0.99 |
| 3 | 0.44 | 0.96 | 1.00 | 0.87 |
| 3.5 | 0.14 | 0.95 | 1.00 | 0.20 |
| 4 | 0.06 | 0.80 | 1.00 | 0.03 |
| 5 | 0.03 | 0.05 | 1.00 (lax 0.90) | 0.01 |
| 6 / 8 | 0.00 | 0.00 | 1.00 (lax 0.86 / 0.83) | 0.00 |
| 12 | 0.01 | 0.00 (lax 0.07) | 0.99 (lax 0.43) | 0.01 |

Notes on the sweep:
- Each cell has n = 98. With all 100 inits (raw), the rates are 2 points lower; both are in tables.md.
- The realized offset at the ε = 0 crossing matches the injected one: p50 within 0.1 mm; spread from the bias and the ±0.5 mm align tolerance.
- Ring contact before success/end rises from 2–4 % (≤ 2 mm) to 55–57 % (3 mm) and ~100 % (≥ 3.5 mm).
- The u asymmetry is the expert bias: +u adds 0.55 mm, −u subtracts it.
- **+v mechanism** (rollout `off_v+12/rollout_000`): no contact until the tip meets the top bar. Contact pushes the tip down; the needle pitches about the finger axis (the pinch grasp is a hinge in pitch), dv goes 12 → 6 → 3 mm in 20 steps, and the shaft goes through tilted. Pushing down from below (−v) would need the needle to pitch up against gravity, and that fails.
- This compliance is specific to the handle pinch grasp and the vertical axis. It is not a general tolerance of the task.

### Hole-clearance sweep (zero offset, init states 0–99)

| clearance per side mm (opening) | strict, raw | strict, 98 solved inits | ring contact before success / end |
|---|---|---|---|
| 3 (16) | 0.98 | 1.00 | 0.01 |
| 2 (14) | 0.97 | 0.99 | 0.02 |
| 1.5 (13) | 0.97 | 0.99 | 0.02 |
| 1 (12) | 0.96 | 0.98 | 0.04 |
| 0.5 (11) | 0.90 | 0.92 | 0.36 |
| 0.25 (10.5) | 0.74 | 0.76 | 0.79 |
| 0.1 (10.2) | 0.48 | 0.49 | 0.98 |

- Lax = strict in every clearance row.
- The shrink moves every ring block (collision and visual geoms) towards the hole axis. The ring centre, depth and the 12 mm lax radius are unchanged (`RingShrink`).
- The success drop starts where the clearance reaches the expert's p50–p90 alignment error (0.7–1.2 mm).

## 4. What this means for the research question

- **RQ2 (does detail-preserving allocation improve pre-contact alignment and success at a fixed budget):** Threading D1 can carry the question. Success depends steeply on pre-contact lateral error near 3 mm, horizontally and downwards. A policy that perceives the tip–ring offset to ≲ 2.5 mm should succeed without contact skill; one that is off by ≥ 5 mm needs the demos' slide-in behaviour. That gives a measurable link: entry-plane error → success.
- **The demos are the weak link, not the task.**
  - 69 % of the demos are outside 3 mm at the face (E09), yet all succeed. In the demos, success comes from contact-guided sliding.
  - A policy trained on them is rewarded for imitating the slide, not for precise pre-contact alignment. So a better representation may show up as a better slide, not as a smaller entry-plane offset.
  - The expert's demos would be precise (99 % inside 3 mm, 82 % inside 1 mm) and slip-free. To test RQ2 cleanly, generate expert demos (side output, not generated here).
- **RQ3 (at what precision the bottleneck moves to contact/control):** this is now directly tunable. At default clearance, alignment is the bottleneck above ~3 mm error. With the hole shrunk to 0.5 mm the privileged expert still gets 0.92, so control is not the bottleneck down to ~1 mm clearance. Below ~0.5 mm clearance contact becomes necessary (36–98 % of rollouts touch) and success falls even with perfect state.
  - The tolerance knob in the candidate list works: geometry-only, no demo filtering needed when expert demos are used.
- **Caveat on "fine-geometry":** at default clearance, 3 mm is coarse next to E04/E06's sub-mm sensing limits. Threading becomes a sub-millimetre task only with a shrunk hole (1 mm clearance keeps the expert at 0.98).
  - The +v forgiveness means vertical errors matter only downward; offset metrics should be read per axis and sign.
- **For E12/E11:** the expert reaches the ring in 97 % of inits with privileged state, so the 87 % no-grasp rate of the E11 policies (and E12's numbers) is not a property of the task.

**Suggested changes to documents I did not edit:**
- `docs/idea_exploration/GAPS.md` / `IDEAS.md`: record that Threading's straight-insertion tolerance is ≈ clearance (3 mm), and that the MimicGen demos do not demonstrate pre-contact precision. RQ2 should use expert-generated demos, or report entry-plane error as the primary outcome.
- The "Tolerance knob" and "GT-state reference" candidates in `docs/experiments/README.md` should point here and to E12.
- Research plan §7 RQ3: replace "at what precision the bottleneck moves" with the measured curve (expert ≥ 0.98 down to 1 mm clearance, 0.49 at 0.1 mm) as the operating range, and add the +v grasp-compliance caveat.

## 5. Cost and caveats

- **Cost:** CPU only, 10–12 worker processes, ≈ 4.4 s per rollout per worker. Totals: 5300 rollouts in the sweep plus 300 for the re-run base. Wall 84 min for all settings (base 3 min, each 100-rollout setting 90–115 s), plus ~25 min of development runs. 98 MB on disk. No GPU, no installs.
- The base was re-run once to add `grip_mat` / `open` to the log (for E09's slip). Outcomes were identical on all 300 inits, which also confirms the runs are deterministic. The 1–2 mm offset runs lack these fields; offset runs from 2.5 mm on and all shrink runs have them. No reported number uses them outside the base.
- **What the offset sweep holds fixed:** the offset is held rigidly during insertion while feedback still corrects slip. This measures the tolerance of *straight* insertion, not of a policy that corrects after contact. The demos do correct after contact, which is why they succeed from 12 mm.
- **Tilt was not swept.** The expert's tilt is ≤ 0.3°; the demos have p50 6° (E09). Tilt × offset interaction is open.
- One expert design and one controller. The grasp (handle pinch) causes the +v asymmetry, and a different grasp would change it.
- The strict criterion uses the needle axis line, not the full box. A needle sliding along the inside of the opening at the boundary is counted as through.
- Library: no change to `src/lodsampling` (only `entry_crossing`'s existing `sides` argument is used).
