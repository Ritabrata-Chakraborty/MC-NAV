# Handoff

- **Branch and plan.** `agile` runs one `mc_sum` pilot with the terminal 20 s deadline,
  clearance-sensitive reward and bounded jerk cost. The [Agile Flight Plan](docs/AGILE_FLIGHT_PLAN.md)
  and [runbook](docs/RUN_PROMPT.md) specify the screening decision. GitHub `main` contains
  the [iteration 1 result records](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/main/results)
  and manuscript. The [release archive](https://github.com/Ritabrata-Chakraborty/MC-NAV/releases/tag/iteration-1-results)
  contains the checkpoints, GIFs, plots and tracks.
- **Running on the lab.** Seed 0 launched on 2026-12-26 at 18:44 EST with
  `STOP=1000 scripts/run_group.sh mc_sum 0`. This preserves the planned 5,000-update
  curriculum. Containers `mcnav-agile-mc_sum_s0` and `mcnav-agile-eval_mc_sum` use
  `results/agile/`. Continue the same run only after the screening review.
- **Comparison.** The evaluator replays the matched legacy checkpoint when available,
  saves per-route metrics under `baseline/dev/` and `eval/dev/`, and writes paired
  figures under `comparisons/`. `tracks/` contains traces for representative agile
  outcomes. A short continuation measures recovery on powered descents while the scored
  result ends at first arrival. Qualification of the full 180° sequence requires
  trace inspection and clear room for recovery.
- **Sync.** The laptop's active results live under `results/agile/`. The only local
  iteration 1 data live in `results/iteration1/` for the `mc_sum` comparison. The lab
  retains its baseline checkpoints for replay. The laptop's `mcnav-agile-sync.service`
  runs from the user's local state directory and pulls version 2 results and models.
- **Validation.** 146 tests passed in lab Docker. At launch the lab had 63 GB free.
  The pilot will determine whether the reward improves arrivals, jerk and clearance.
  Teacher demonstrations, alternative resets and other changes are conditional on
  the result. Evaluation uses only the development split.
