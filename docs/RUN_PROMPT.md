# Running the Agile Flight Pilot

Run the single seed-0 `mc_sum` pilot on the lab PC inside Docker. Before launching,
pull archived results and check that the previous experiment is stopped. Use the
same maps and 5,000-update curriculum as the legacy run, with the test split reserved.

    STOP=1000 scripts/run_group.sh mc_sum 0

The trainer and evaluator write under `results/agile/`. Where the matching legacy
checkpoint exists in `results/mc_sum_s0/`, the evaluator replays it on the same
development routes. The active run contains the matched legacy data in
`baseline/dev/` and figure pairs in `comparisons/` and `tracks/`. `STOP` caps both
the trainer and evaluator for screening while retaining the original curriculum.

On the laptop, supply the workspace's `LAB_HOST` and `LAB_DIR` to the sync script.
Use `scripts/lab_sync.sh agile` to copy plots, GIFs, logs, evaluation results and
checkpoint models. The sync skips raw render frames and unfinished checkpoint files.
Check training logs, development evaluations and disk when reporting progress.
Report held-out success, collisions by surface, timeouts, progress on timeouts,
RMS and upper-tail jerk, clearance and powered recoveries. Compare the same
routes and checkpoints. Early training plots are screening evidence.

## First Decision at Update 1,000

Review the development checkpoints at 500, 750 and 1,000. Pause if the last two
show no meaningful progress and a repeated collapse into early collisions or
stagnant timeouts. Describe the specific failure and verify it against traces.
If learning is viable, continue the same run and checkpoint history.

    scripts/run_group.sh mc_sum 0

Use the final five evaluations from 4,000 through 5,000 for the primary
comparison. Choose at most one follow-up based on the bottleneck described in
the [Agile Flight Plan](AGILE_FLIGHT_PLAN.md).

## Disk and Recovery

The launcher refuses to run below 25 GB free. Keep the legacy checkpoints and
agile artifacts in separate result directories. Before any cleanup within
MC-NAV, verify the required results and models are backed up on the laptop.
Other lab projects and system settings stay outside this runbook.
