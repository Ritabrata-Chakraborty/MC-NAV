# Handoff

- **Branch and plan.** `agile` runs three seed-0 pilots with the terminal 20 s deadline,
  clearance-sensitive reward and bounded jerk cost. The [Agile Flight Plan](docs/AGILE_FLIGHT_PLAN.md)
  and [runbook](docs/RUN_PROMPT.md) specify the screening decision. GitHub `main` contains
  the [iteration 1 result records](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/main/results)
  and manuscript. The [release archive](https://github.com/Ritabrata-Chakraborty/MC-NAV/releases/tag/iteration-1-results)
  contains the checkpoints, GIFs, plots and tracks.
- **Running on the lab.** The standard `mc_sum` control restarted at 19:15 EST on
  2026-12-26. Two additional arms launched at 19:37 EST. All stop at 1,000 updates
  on the same 5,000-update curriculum. Select the strongest viable arm after the
  matched development screen.
  - Control: `STOP=1000 scripts/run_group.sh mc_sum 0`, under `results/agile/mc_sum_s0/`.
  - Scalar critic: `STOP=1000 RESULTS=results/agile/single scripts/run_group.sh single 0`.
  - Short-route curriculum: `STOP=1000 SHORT_ROUTE_SHARE=0.25 scripts/run_group.sh mc_sum 0`,
    under `results/agile/short_routes/`. The logs separate short and full training routes.
- **First screen.** At update 1,000 the standard `mc_sum` and `single` pilots had 0/160
  development arrivals. The short-route arm had 18/160 arrivals and 139 collisions.
- **Hindsight pilots.** Run seed 0 for both critics with `HINDSIGHT=1 STOP=1000`.
  They use an auxiliary imitation step on achieved future goals and preserve the
  original PPO objectives. Results are under `results/agile/hindsight/`.
- **Comparison.** The evaluator replays the matched legacy checkpoint when available,
  saves per-route metrics under `baseline/dev/` and `eval/dev/`, and writes paired
  figures under `comparisons/`. `tracks/` contains traces for representative agile
  outcomes. A short continuation measures recovery on powered descents while the scored
  result ends at first arrival. Qualification of the full 180° sequence requires
  trace inspection and clear room for recovery.
- **Sync.** The laptop's active results live under `results/agile/`. The full iteration 1
  archive is restored to `results/iteration1/`, with all 17 run folders and their
  checkpoints, evaluations and media. The lab retains its baseline checkpoints for
  replay. The laptop's `mcnav-agile-sync.service` runs from the user's local state
  directory and pulls version 2 results and models.
- **Validation.** 148 tests passed in lab Docker. At the parallel launch the lab had
  62 GB free. Evaluation uses only the development split.
