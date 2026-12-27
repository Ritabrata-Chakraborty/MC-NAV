# Handoff

- **Warm-started hindsight fine-tuning.** Two short runs under
  `results/agile/warm_start/` start from historical development peaks
  (`mc_sum` at update 4,500 with 99/160 arrivals and `single` at update
  1,750 with 80/160). They run 500 additional mixed-density PPO updates
  with a fresh optimizer at 0.0002 and the existing hindsight update.
  Compare each arm to its own initialized checkpoint on development routes.
  The lab sync service continues pulling artifacts.

- **Sparse-to-dense hindsight pair.** The two seed-0 arms under
  `results/agile/curriculum_30k/` run in parallel. The density increases
  every 1,500 completed episodes through episode 15,000, then resets
  sample all ten densities equally through episode 30,000. The evaluator
  watches the saved phase-boundary and final checkpoints as well as the
  regular series. The same laptop sync service pulls the new artifacts.

- **Mixed-density hindsight pair.** Fresh seed-0 `mc_sum` and `single` runs
  under `results/agile/mixed_30k/` target 30,000 completed simulator episodes
  each, with all ten densities sampled equally at every reset. Both finished
  training with 30,004 and 30,006 episodes, respectively. The laptop sync service
  pulls logs, checkpoints, plots, and GIFs every minute. Use the commands in
  [the runbook](docs/RUN_PROMPT.md#mixed-density-hindsight-runs) to resume.

- **Full budget requested.** The matched cohort is `mc_sum`, `single`, and each
  with the existing hindsight imitation flag. Use seed 0 and 5,000 updates per run
  (40,960,000 transitions), matching iteration 1. Resume checkpoints with the
  original settings and omit `STOP`. The laptop user service
  `mcnav-agile-full-budget.service` waits for the current screen, then runs the
  hindsight pair and the plain pair sequentially. Follow its journal for status.
  The short-route pilot is outside this four-arm cohort.
- **Powered-descent pilot.** All four full-budget evaluations are synced.
  `src.learn.powered_descent` compares an upright controller and a 180° flip
  teacher in Isaac, then warm-starts `mc_sum` + hindsight from its update-5,000
  checkpoint. It trains on clear corridors in the training maps and evaluates
  on separate development corridors. The flip teacher recovered on 33 of 128
  training corridors and won zero paired arrival-time comparisons against the
  upright controller. The initial, focused, and teacher-correction passes all
  had zero powered recoveries on 128 development corridors. The final
  teacher-correction policy inverted on 82 flights, applied downward thrust on
  34, and collided on 43, up from 6 before training. Treat these checkpoints as
  pilot artifacts. The results and checkpoints are synced under
  `results/agile/powered_descent{,_focused,_aggregate}/`.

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
