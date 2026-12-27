# Running the Agile Flight Pilot

Run the seed-0 comparison on the lab PC inside Docker. The arms use the same maps,
agile reward and 5,000-update density curriculum. Reserve the test split.

    STOP=1000 scripts/run_group.sh mc_sum 0
    STOP=1000 RESULTS=results/agile/single scripts/run_group.sh single 0
    STOP=1000 SHORT_ROUTE_SHARE=0.25 scripts/run_group.sh mc_sum 0
    STOP=1000 HINDSIGHT=1 RESULTS=results/agile/hindsight/single scripts/run_group.sh single 0
    STOP=1000 HINDSIGHT=1 RESULTS=results/agile/hindsight/mc_sum scripts/run_group.sh mc_sum 0

The hindsight pilots write to `results/agile/hindsight/`. They replay actions
toward goals reached later in the same safe rollout segment using a bounded
actor-only imitation step. PPO advantages and probability ratios still use the
original rollout. The relabeled observations retain the recorded lidar frame.
This tests hindsight imitation within PPO. A SAC/HER comparison would use a
separate off-policy learner and replay buffer.

The trainer and evaluator write under `results/agile/`, with `single/` and
`short_routes/` subdirectories for the additional arms. Where a checkpoint for
the same legacy method and update exists, the evaluator replays it on the same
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

Review the development checkpoints at 500, 750 and 1,000 at equal transition
counts. Pause an arm if the last two show no meaningful progress and repeated
early collisions or stagnant timeouts. Check the traces and the split between
training arrivals on short and full routes. Continue the strongest viable arm
with its original command and settings, omitting `STOP=1000`.

Use the final five evaluations from 4,000 through 5,000 for the primary
comparison. The [Agile Flight Plan](AGILE_FLIGHT_PLAN.md) describes the criteria
for further experiments.

## Disk and Recovery

The launcher refuses to run below 25 GB free. Keep the legacy checkpoints and
agile artifacts in separate result directories. Before any cleanup within
MC-NAV, verify the required results and models are backed up on the laptop.
Other lab projects and system settings stay outside this runbook.

## Powered-Descent Training

Run a separate maneuver pilot in lab Docker from the final `mc_sum` + hindsight
weights. The teacher first rotates toward 180°, adds thrust while inverted, then
brakes and recovers. Train only on clear training corridors and score on distinct
development corridors. Standard development routes are a separate benchmark.

    scripts/docker_run.sh python -m src.learn.powered_descent --aggregate --steps 3000 \
        --checkpoint results/agile/hindsight/mc_sum/mc_sum_s0/iter_05000.pt \
        --out results/agile/powered_descent_aggregate

The output includes a policy checkpoint and before/after outcome counts. The
upright control gives the speed comparison. A powered recovery requires arrival,
no contact, and a settled upright vehicle at the end of the five-second check.
Keep the benchmark checkpoint as the reference while assessing transfer.

## Mixed-Density Hindsight Runs

On the lab, launch each seed-0 arm in Docker. New runs start from scratch.
Rerunning the same command resumes its checkpoint. All ten training densities
have equal probability at every reset. The budget counts completed simulations
including arrivals, collisions, and timeouts, with up to one rollout of
overshoot. Evaluation uses development maps and includes the final checkpoint.

    HINDSIGHT=1 MIXED_DENSITIES=1 EPISODES=30000 \
      BASELINE=results/agile/mixed_30k/reference \
      RESULTS=results/agile/mixed_30k/mc_sum_her scripts/run_group.sh mc_sum 0
    HINDSIGHT=1 MIXED_DENSITIES=1 EPISODES=30000 \
      BASELINE=results/agile/mixed_30k/reference \
      RESULTS=results/agile/mixed_30k/single_her scripts/run_group.sh single 0

`mc_sum` keeps one critic each for goal and deadline, contact and clearance,
and command slew and jerk. All three use the same discount, and their raw
advantages are summed before joint normalization. The hindsight step only
updates the actor, so it introduces no additional critic target.

## Sparse-to-Dense Hindsight Runs

Use the same paired seed-0 runs and a 30,000-episode budget. During the first
15,000 completed episodes, advance one density every 1,500 episodes. Keep
the usual 20% probability of revisiting sparser maps after the first stage.
After the rollout that crosses 15,000, new resets sample all ten densities
equally. Flights already in progress finish on their current maps. The
trainer saves a checkpoint at the phase boundary and logs its reset odds.

    HINDSIGHT=1 DENSITY_RAMP_EPISODES=15000 EPISODES=30000 \
      BASELINE=results/agile/curriculum_30k/reference \
      RESULTS=results/agile/curriculum_30k/mc_sum_her scripts/run_group.sh mc_sum 0
    HINDSIGHT=1 DENSITY_RAMP_EPISODES=15000 EPISODES=30000 \
      BASELINE=results/agile/curriculum_30k/reference \
      RESULTS=results/agile/curriculum_30k/single_her scripts/run_group.sh single 0

## Warm-Started Mixed-Density Fine-Tuning

Start each arm from its best historical development checkpoint. Load the actor,
critics, and value normalization, and start a fresh optimizer at a learning
rate of 0.0002. Run 500 additional PPO updates with hindsight enabled and
uniform density sampling. Use update zero in each new run as its reference.
These starts were selected separately, so compare each arm to its own reference.

    HINDSIGHT=1 MIXED_DENSITIES=1 UPDATES=500 LR=0.0002 \
      INIT_CHECKPOINT=results/agile/hindsight/mc_sum/mc_sum_s0/iter_04500.pt \
      BASELINE=results/agile/warm_start/reference \
      RESULTS=results/agile/warm_start/mc_sum_warm_her scripts/run_group.sh mc_sum 0
    HINDSIGHT=1 MIXED_DENSITIES=1 UPDATES=500 LR=0.0002 \
      INIT_CHECKPOINT=results/agile/hindsight/single/single_s0/iter_01750.pt \
      BASELINE=results/agile/warm_start/reference \
      RESULTS=results/agile/warm_start/single_warm_her scripts/run_group.sh single 0
