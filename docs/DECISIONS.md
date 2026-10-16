# Decisions log

| Date | Decision | Why | Consequence |
|---|---|---|---|
| 2026-10-15 | Route A (allocating the representation budget, algorithm only) will be **simulation-only**; a real robot is needed only if we take Route B (sensor / active measurement). | RW: without a sensor component, sim results are enough for the paper. | Must pre-empt the "sim depth is perfect" critique: realistic depth simulation or noise/dropout models, more than one benchmark, claims framed as budget allocation rather than "solving real thin wires". |
| 2026-10-15 | Hybrid FPS (ICIRA 2025) treated as a weak precedent, cited only. | Full text read: hand-set curvature/density-weighted FPS mix, 9 MetaWorld tasks, sampler not ablated. | No change to the plan. |
